"""Exact FP8 packing and guarded dO scaling for grouped sparse MLA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scale_bits(magnitude):
    exponent = magnitude.to(tl.int32) >> 7
    # 448 = 1.75 * 2**8, with BF16 mantissa bits 96 for 1.75.
    exponent = tl.maximum(1, exponent - 8 + ((magnitude & 127) > 96).to(tl.int32))
    exponent = tl.where((magnitude == 0) | (magnitude > 0x7f80), 127, exponent)
    exponent = tl.where(magnitude == 0x7f80, 255, exponent)
    return (exponent << 23).to(tl.float32, bitcast=True)


@triton.jit
def _sample(source, guess, count, sample_runs: tl.constexpr, run_len: tl.constexpr):
    sample = tl.arange(0, sample_runs * run_len)
    step = tl.maximum(1, count // sample_runs)
    index = (sample // run_len).to(tl.int64) * step + sample % run_len
    bits = tl.load(source.to(tl.pointer_type(tl.uint16)) + index, index < count, other=0)
    tl.store(guess, _scale_bits(tl.max((bits & 0x7fff).to(tl.int32), 0)))


@triton.jit
def _encode(bits, scale):
    values = bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
    exponent = (scale.to(tl.int32, bitcast=True) >> 23) & 255
    # The reciprocal of a finite scale from BF16 is exact in FP32.
    reciprocal = (tl.maximum(254 - exponent, 0) << 23).to(tl.float32, bitcast=True)
    vals = values * reciprocal
    return tl.clamp(vals, -448., 448., propagate_nan=tl.PropagateNan.ALL).to(tl.float8e4nv)


@triton.jit
def _pack_reduce(source, guess, codes, partial, count, block: tl.constexpr):
    tile = tl.program_id(0)
    index = tile.to(tl.int64) * block + tl.arange(0, block)
    valid = index < count
    bits = tl.load(source.to(tl.pointer_type(tl.uint16)) + index, valid, other=0)
    scale = tl.load(guess)
    tl.store(codes + index, _encode(bits, scale), valid)
    tl.store(partial + tile, tl.max((bits & 0x7fff).to(tl.int32), 0))


@triton.jit
def _finish(partial, scale, tiles, width: tl.constexpr):
    tile = tl.arange(0, width)
    block_max = tl.load(partial + tile, tile < tiles, other=0)
    tl.store(scale, _scale_bits(tl.max(block_max, 0)))


@triton.jit
def _repair(source, guess, scale, codes, count, tiles, workers: tl.constexpr, block: tl.constexpr):
    actual = tl.load(scale)
    if actual != tl.load(guess):
        for tile in range(tl.program_id(0), tiles, workers):
            index = tile.to(tl.int64) * block + tl.arange(0, block)
            valid = index < count
            bits = tl.load(source.to(tl.pointer_type(tl.uint16)) + index, valid, other=0)
            tl.store(codes + index, _encode(bits, actual), valid)


def quantize_forward(source):
    """Encode contiguous BF16 with its exact tensor-global E4M3 scale."""
    count = source.numel()
    block = 32768
    tiles = triton.cdiv(count, block)
    workers = min(tiles, 608)
    codes = torch.empty_like(source, dtype=torch.float8_e4m3fn)
    maxima = torch.empty(tiles, device=source.device, dtype=torch.int32)
    guess, scale = (torch.empty((1, 1), device=source.device, dtype=torch.float32) for _ in range(2))
    _sample[(1,)](source, guess, count, 32, 128, num_warps=8)
    _pack_reduce[(tiles,)](source, guess, codes, maxima, count, block, num_warps=16)
    _finish[(1,)](maxima, scale, tiles, triton.next_power_of_2(tiles), num_warps=16)
    _repair[(workers,)](source, guess, scale, codes, count, tiles, workers, block, num_warps=16)
    return codes, scale


@triton.jit
def _scales(maximum):
    scale = _scale_bits(maximum)
    replay = tl.where(maximum == 0, scale, tl.clamp(scale, 1 / 256, 1 / 64))
    return scale, replay, tl.div_rn(scale, replay)


@triton.jit
def _sample_gradient(upstream, gs, replay_scale, gain, count, runs: tl.constexpr, run: tl.constexpr):
    sample = tl.arange(0, runs * run)
    stride = tl.maximum(count // runs, 1)
    group = (sample // run).to(tl.int64)
    index = group * stride + sample % run
    index += (group * 977) % tl.maximum(stride - run, 1)
    bits = tl.load(upstream.to(tl.pointer_type(tl.uint16)) + index, index < count, other=0)
    maximum = tl.max((bits & 0x7fff).to(tl.int32), 0)
    g, replay, gscale = _scales(maximum)
    tl.store(gs, g)
    tl.store(replay_scale, replay)
    tl.store(gain, gscale)


@triton.jit
def _verify_gradient(maxima, gs, replay_scale, gain, overflow, status, rows, width: tl.constexpr):
    row = tl.arange(0, width)
    maximum = tl.max(tl.load(maxima + row, row < rows, other=0), 0)
    actual, replay, gscale = _scales(maximum)
    mismatch = (actual != tl.load(gs)) | (replay != tl.load(replay_scale))
    flags = mismatch.to(tl.int32) | ((tl.load(overflow) != 0).to(tl.int32) << 1)
    # The verifier follows all uses of the guessed scale on the same stream.
    tl.store(gs, actual)
    tl.store(replay_scale, replay)
    tl.store(gain, gscale)
    tl.store(status, flags.to(tl.float32))
    tl.store(status + 1, gscale)


@triton.jit
def _pack_and_max(q, upstream, scale, packet, selected, physical, lse, lse2, row_max,
                  logical: tl.constexpr, padded: tl.constexpr, metadata_block: tl.constexpr,
                  size: tl.constexpr, check_max: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, size)
    index = row * size + lane
    bits = tl.load(upstream.to(tl.pointer_type(tl.uint16)) + index)
    if check_max:
        tl.store(row_max + row, tl.max((bits & 0x7fff).to(tl.int32), 0))
    grad = _encode(bits, tl.load(scale))
    out = packet.to(tl.pointer_type(tl.uint8))
    packet_index = row * (2 * size) + lane + (lane // (size // 2)) * (size // 2)
    tl.store(out + packet_index, grad.to(tl.uint8, bitcast=True))
    q_bytes = tl.load(q.to(tl.pointer_type(tl.uint8)) + index)
    tl.store(out + packet_index + size // 2, q_bytes)
    slot = tl.arange(0, metadata_block)
    keys = tl.load(selected + row * logical + slot, slot < logical, other=-1)
    tl.store(physical + row * padded + slot, keys, slot < padded)
    head = tl.arange(0, 64)
    stat = tl.load(lse + row * 64 + head)
    tl.store(lse2 + row * 64 + head, tl.where(stat == -float("inf"), 0., stat * 1.4426950408889634))


def pack_gradient(q8, dout, gs, selected, lse, lse2, maxima):
    """Pack interleaved FP8 G/Q and prepare the aligned selector and LSE."""
    width = selected.size(-1)
    size = q8.size(2) * q8.size(3)
    packet = q8.new_empty((1, q8.size(1), 128, 512))
    physical = selected.new_empty((*selected.shape[:-1], 2176))
    _pack_and_max[(q8.size(1),)](
        q8, dout, gs, packet, selected, physical, lse, lse2, maxima,
        width, 2176, 4096, size, maxima is not None, num_warps=16,
    )
    return packet, physical


def propose_gradient_scales(dout):
    gs, replay, gain = (dout.new_empty((1, 1), dtype=torch.float32) for _ in range(3))
    maxima = dout.new_empty((dout.size(1),), dtype=torch.int32)
    status = dout.new_empty((2,), dtype=torch.float32)
    _sample_gradient[(1,)](dout, gs, replay, gain, dout.numel(), 512, 128, num_warps=16)
    return gs, replay, gain, maxima, status


def verify_gradient_scales(maxima, gs, replay, gain, overflow, status):
    """Replace the provisional scales and return scale-mismatch and overflow flags."""
    _verify_gradient[(1,)](
        maxima, gs, replay, gain, overflow, status, maxima.numel(),
        triton.next_power_of_2(maxima.numel()), num_warps=16,
    )
    flags, multiplier = status.tolist()
    return int(flags), multiplier
