"""Pair GB200 sparse MLA training steps on synthetic grouped selections.

Use --lengths 32768 65536 131072 262144 524288 for the long sweep. The
512K run may need expandable CUDA allocator segments to avoid fragmentation.
In torchrun mode lengths are global. Peak deltas compare FP8 and BF16 on
the same rank and repetition before taking the largest signed difference.
"""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch.distributed as dist

import delta_matching
from delta_matching.mla import GLM53_FLASH_HEADS, GLM53_FLASH_LATENT_DIM, GLM53_FLASH_SCALE, sparse_mla, sparse_mla_cp


POOL = 4
TOPK = 2048
WIDTH = TOPK + POOL - 1
FA4_WIDTH = ((WIDTH + 127) // 128) * 128
CHUNK = 4096
# FlashAttention-4 is carried in-tree as delta_matching._fa4: report the commit its manifest records
FA4_COMMIT = json.loads((Path(delta_matching.__file__).parent / "_fa4" / "MANIFEST.json").read_text())["commit"]


def selected_tokens(length, device, seed, *, positions=None):
    """Select complete four-token groups across each prefix and its live tail."""
    indices = torch.full((1, length, WIDTH), -1, dtype=torch.int32, device=device)
    if positions is None:
        positions = torch.arange(length, device=device)
    group_slots = torch.arange(TOPK // POOL, device=device)[None, :]
    token_slots = torch.arange(POOL, device=device)
    for start in range(0, length, CHUNK):
        stop = min(start + CHUNK, length)
        end = positions[start:stop, None] + 1
        groups = end // POOL
        retained = groups.clamp(max=TOPK // POOL)
        # Rotate the strata across queries to exercise noncontiguous reads.
        order = (group_slots * 173 + end * 107 + seed) % (TOPK // POOL)
        stratum = torch.where(groups >= TOPK // POOL, order, group_slots)
        first = stratum * groups // retained.clamp_min(1)
        last = (stratum + 1) * groups // retained.clamp_min(1)
        offset = (end * 1289 + stratum * 1499 + seed) % (last - first).clamp_min(1)
        keys = (first + offset)[:, :, None] * POOL + token_slots
        keys = torch.where((group_slots < retained)[:, :, None], keys, -1)
        indices[0, start:stop, :TOPK] = keys.flatten(1)
        tail = groups * POOL + token_slots[:-1]
        indices[0, start:stop, TOPK:] = torch.where(tail < end, tail, -1)
    return indices


def benchmark(length, iterations, warmup, seed, *, grouped=False):
    from delta_matching._fa4.interface import flash_attn_func

    rng = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((1, length, GLM53_FLASH_HEADS, GLM53_FLASH_LATENT_DIM),
                    dtype=torch.bfloat16, device="cuda", generator=rng, requires_grad=True)
    latent = torch.randn((1, length, GLM53_FLASH_LATENT_DIM), dtype=q.dtype, device=q.device,
                        generator=rng, requires_grad=True)
    dout = torch.randn(q.shape, dtype=q.dtype, device=q.device, generator=rng)
    indices = selected_tokens(length, q.device, seed)
    fa4_indices = torch.nn.functional.pad(indices, (0, FA4_WIDTH - WIDTH), value=-1)

    def bf16():
        # Passing the same latent view in both slots selects absorbed sparse MLA.
        shared = latent.unsqueeze(2)
        return flash_attn_func(q, shared, shared, gather_kv_indices=fa4_indices,
                               softmax_scale=GLM53_FLASH_SCALE, causal=True,
                               gather_bwd_recompute_p=True, gather_bwd_token_chunk=CHUNK)[0]

    def fp8():
        # The public path pads the same selected token IDs inside the timed call.
        return sparse_mla(q, latent, indices, query_chunk=None if grouped else CHUNK, grouped=grouped)

    arms = (bf16, fp8)
    for forward in arms:
        for _ in range(warmup):
            torch.autograd.grad(forward(), (q, latent), dout)
    torch.cuda.synchronize()

    times = [[], []]
    peaks = [[], []]
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for iteration in range(iterations):
        order = (0, 1) if iteration % 2 == 0 else (1, 0)
        for arm in order:
            resident = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start.record()
            out = arms[arm]()
            gradients = torch.autograd.grad(out, (q, latent), dout)
            stop.record()
            stop.synchronize()
            times[arm].append(start.elapsed_time(stop))
            peaks[arm].append(torch.cuda.max_memory_allocated() - resident)
            del out, gradients

    speedup = median(base / trial for base, trial in zip(*times, strict=True))
    return median(times[0]), median(times[1]), speedup, int(median(peaks[0])), int(median(peaks[1]))


def zigzag_inputs(length, rank, size, device, seed):
    """Generate each absolute token block identically across CP meshes."""
    local = length // size
    if size == 1:
        spans = ((0, length),)
    else:
        half = local // 2
        front, back = rank * half, (2 * size - 1 - rank) * half
        spans = ((front, front + half), (back, back + half))
    head_shape = (GLM53_FLASH_HEADS, GLM53_FLASH_LATENT_DIM)
    tensors = tuple(torch.empty((1, local, *shape), dtype=torch.bfloat16, device=device)
                    for shape in (head_shape, (GLM53_FLASH_LATENT_DIM,), head_shape))
    offset = 0
    for start, stop in spans:
        for base in range(start - start % CHUNK, stop, CHUNK):
            left, right = max(start, base), min(stop, base + CHUNK)
            count = right - left
            for stream, tensor in enumerate(tensors):
                rng = torch.Generator(device=device).manual_seed(seed + 3 * (base // CHUNK) + stream)
                block = torch.randn((1, min(CHUNK, length - base), *tensor.shape[2:]),
                                    dtype=tensor.dtype, device=device, generator=rng)
                tensor[:, offset:offset + count].copy_(block[:, left - base:right - base])
            offset += count
    positions = torch.cat([torch.arange(start, stop, device=device) for start, stop in spans])
    q, latent, dout = tensors
    return q.requires_grad_(), latent.requires_grad_(), dout, selected_tokens(local, device, seed, positions=positions)


class _StockBF16CP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, latent, selected, group, rank, size):
        from delta_matching._fa4.interface import _flash_attn_fwd
        from delta_matching._mla_cp import _remap_ids

        if size > 1:
            gathered = latent.new_empty((1, size * latent.size(1), latent.size(2)))
            work = dist.all_gather_into_tensor(gathered[0], latent[0], group=group, async_op=True)
        indices = _remap_ids(selected, rank, size)
        if size > 1:
            work.wait()
            latent = gathered.requires_grad_(latent.requires_grad)
        shared = latent.unsqueeze(2)
        out, lse, _, _, out_lo = _flash_attn_fwd(
            None, None, shared, qv=q, gather_kv_indices=indices, softmax_scale=GLM53_FLASH_SCALE,
            causal=size == 1, return_lse=True, gather_bwd_recompute_p=True,
        )
        ctx.save_for_backward(q, shared, indices, out, lse, out_lo)
        ctx.group, ctx.size = group, size
        return out

    @staticmethod
    def backward(ctx, dout):
        from delta_matching._fa4.interface import _flash_attn_bwd_sparse_mla

        q, shared, indices, out, lse, out_lo = ctx.saved_tensors
        size = ctx.size
        _, _, dc, dq, _ = _flash_attn_bwd_sparse_mla(
            None, None, shared, q, out, dout.contiguous(), lse, None, None, indices,
            softmax_scale=GLM53_FLASH_SCALE, causal=size == 1, recompute_p=True, token_chunk=CHUNK, o_lo=out_lo,
        )
        dc = dc.squeeze(2)
        if size > 1:
            local = dc.new_empty((q.size(1), dc.size(2)))
            dist.reduce_scatter_tensor(local, dc[0].contiguous(), op=dist.ReduceOp.SUM, group=ctx.group)
            dc = local.unsqueeze(0)
        return dq, dc.to(q.dtype), None, None, None, None


def benchmark_cp(length, iterations, warmup, seed, group, device):
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    q, latent, dout, indices = zigzag_inputs(length, rank, size, device, seed)

    def step(forward):
        out = forward()
        return out, *torch.autograd.grad(out, (q, latent), dout)

    arms = (lambda: _StockBF16CP.apply(q, latent, indices, group, rank, size),
            lambda: sparse_mla_cp(q, latent, indices, group=group, query_chunk=CHUNK))
    for forward in arms:
        for _ in range(warmup):
            step(forward)
    torch.cuda.synchronize(device)

    samples = []
    for iteration in range(iterations):
        times, peaks = [0., 0.], [0, 0]
        order = (0, 1) if iteration % 2 == 0 else (1, 0)
        for arm in order:
            dist.barrier(group=group)
            torch.cuda.synchronize(device)
            resident = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter_ns()
            values = step(arms[arm])
            torch.cuda.synchronize(device)
            times[arm] = (perf_counter_ns() - start) / 1e6
            peaks[arm] = torch.cuda.max_memory_allocated(device) - resident
            del values
        # Form the signed delta locally before taking the maximum across ranks.
        pair = torch.tensor((*times, *peaks, peaks[1] - peaks[0]), device=device, dtype=torch.float64)
        dist.all_reduce(pair, op=dist.ReduceOp.MAX, group=group)
        samples.append(pair.tolist())

    bf16_ms, fp8_ms, bf16_peaks, fp8_peaks, matched_deltas = zip(*samples, strict=True)
    speedup = median(base / trial for base, trial in zip(bf16_ms, fp8_ms, strict=True))
    return (median(bf16_ms), median(fp8_ms), speedup, int(median(bf16_peaks)), int(median(fp8_peaks)),
            int(max(matched_deltas)))


def run_cp(args, device):
    dist.init_process_group("nccl", device_id=device)
    try:
        group = dist.group.WORLD
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        if rank == 0:
            print(f"{torch.cuda.get_device_name()}, PyTorch {torch.__version__}, FA4 {FA4_COMMIT[:9]} (in-tree), CP{size}")
            print("| Global tokens | BF16 step (ms) | FP8 step (ms) | Paired speedup | BF16 peak (bytes) | "
                  "FP8 peak (bytes) | Largest matched peak delta (bytes) |")
            print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
        for length in args.lengths:
            bf16_ms, fp8_ms, speedup, bf16_peak, fp8_peak, delta = benchmark_cp(
                length, args.iters, args.warmup, args.seed, group, device,
            )
            if rank == 0:
                print(f"| {length:,} | {bf16_ms:.3f} | {fp8_ms:.3f} | {speedup:.3f}× | "
                      f"{bf16_peak:,} | {fp8_peak:,} | {delta:+,} |", flush=True)
            torch.cuda.empty_cache()
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[32768, 65536], help="Full-prefill token counts")
    parser.add_argument("--iters", type=int, default=7, help="Paired forward and backward repetitions")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=903)
    parser.add_argument("--context-parallel", action="store_true", help="Use torchrun ranks for zigzag context parallelism")
    parser.add_argument("--grouped", action="store_true", help="Use the certified grouped single-GPU path")
    args = parser.parse_args()
    if min(*args.lengths, args.iters, args.warmup) <= 0:
        parser.error("lengths, iterations and warmup must be positive")
    if not torch.cuda.is_available():
        parser.error("the benchmark requires an SM100 CUDA GPU")
    if args.context_parallel:
        if args.grouped:
            parser.error("--grouped selects the single-GPU kernel")
        if not dist.is_nccl_available():
            parser.error("--context-parallel requires torch.distributed with NCCL")
        variables = ("LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
        if any(name not in os.environ for name in variables):
            parser.error("--context-parallel requires a torchrun launch")
        size = int(os.environ["WORLD_SIZE"])
        if size > 1 and any(length % (2 * size) for length in args.lengths):
            parser.error("global token counts must be divisible by twice the context-parallel size")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    if torch.cuda.get_device_capability() != (10, 0):
        parser.error("the benchmark requires an SM100 CUDA GPU")
    if args.context_parallel:
        run_cp(args, device)
        return

    print(f"{torch.cuda.get_device_name()}, PyTorch {torch.__version__}, FA4 {FA4_COMMIT[:9]} (in-tree)")
    print("| Tokens | BF16 step (ms) | FP8 step (ms) | Paired speedup | BF16 peak (bytes) | FP8 peak (bytes) |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for length in args.lengths:
        bf16_ms, fp8_ms, speedup, bf16_peak, fp8_peak = benchmark(
            length, args.iters, args.warmup, args.seed, grouped=args.grouped,
        )
        print(f"| {length:,} | {bf16_ms:.3f} | {fp8_ms:.3f} | {speedup:.3f}× | "
              f"{bf16_peak:,} | {fp8_peak:,} |", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
