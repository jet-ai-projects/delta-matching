"""Chunked SM100 gradient replay for the pinned FA4 sparse MLA kernels."""

from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock

import torch
import triton
import triton.language as tl

from .mla_quant import decode_e4m3


_BACKWARD_DIGEST = "7f4e2a278bf0dd8970dcc4f5dbb80e07072577977f5bc934118c4deaab5ffc6a"
_HALF_EXACT_COUNT = 2048
_FP16_ATOMICS = '''
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm


@dsl_user_op
def _delta_matching_add_fp16(a, b, c, d, dst, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [dst.toint(loc=loc, ip=ip).ir_value(), Float32(a).ir_value(loc=loc, ip=ip),
         Float32(b).ir_value(loc=loc, ip=ip), Float32(c).ir_value(loc=loc, ip=ip),
         Float32(d).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 ab, cd; "
        "cvt.rn.f16x2.f32 ab, $2, $1; cvt.rn.f16x2.f32 cd, $4, $3; "
        "red.relaxed.gpu.global.add.noftz.v2.f16x2 [$0], {ab, cd}; }",
        "l,f,f,f,f", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip,
    )


'''


@lru_cache(maxsize=1)
def _packed_kernel_class():
    from flash_attn.cute import flash_bwd_mla_sm100

    source = Path(flash_bwd_mla_sm100.__file__).read_bytes()
    if sha256(source).hexdigest() != _BACKWARD_DIGEST:
        raise RuntimeError("Packed MLA replay requires the pinned FA4 SM100 sparse backward")
    source = source.decode()
    edits = (
        ("class FlashAttentionSparseMLABackwardSm100:",
         _FP16_ATOMICS + "class FlashAttentionSparseMLABackwardSm100:"),
        ("        self.dtype_dV = mdV.element_type\n",
         "        self.dtype_dV = Float32\n"
         "        assert mdV.element_type == cutlass.Float16 and mdK is None\n"),
        ("atomic_add_fp32x4(a, b, c, d, dV_gmem_ptr)", "_delta_matching_add_fp16(a, b, c, d, dV_gmem_ptr)"),
    )
    for old, new in edits:
        if source.count(old) != 1:
            raise RuntimeError("Unexpected FA4 sparse backward source layout")
        source = source.replace(old, new, 1)

    # CuTe reads the Python source during compilation. Retain it with the class.
    directory = TemporaryDirectory(prefix="dm-mla-replay-")
    path = Path(directory.name) / "kernel.py"
    path.write_text(source)
    spec = spec_from_file_location("_delta_matching_mla_fp16_kernel", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.FlashAttentionSparseMLABackwardSm100, directory


_kernels = {}
_compile_lock = Lock()


def _gradient_kernel(args, width, causal, packed, device):
    from flash_attn.cute import flash_bwd_mla_sm100, interface as fa4

    key = (device, width, causal, packed)
    kernel = _kernels.get(key)
    if kernel is not None:
        return kernel
    with _compile_lock:
        if key in _kernels:
            return _kernels[key]
        cls = _packed_kernel_class()[0] if packed else flash_bwd_mla_sm100.FlashAttentionSparseMLABackwardSm100
        native = cls(is_causal=causal, topk_length=width, qhead_per_kvhead=64, nheads_kv=1,
                     has_seqused_q=False, disable_bitmask=False, recompute_P=True)
        typed = [fa4.to_cute_tensor(value) if isinstance(value, torch.Tensor) else value for value in args]
        kernel = fa4.cute.compile(
            native, *typed, fa4.cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=fa4._compile_options(cls.ptxas_options),
        )
        _kernels[key] = kernel
    return kernel


@triton.jit
def _convert_lse(source, result, count, block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    value = tl.load(source + offset, offset < count, other=0)
    tl.store(result + offset, tl.where(value == -float("inf"), 0.0, value * 1.4426950408889634), offset < count)


@triton.jit
def _merge_half(accum, slab, overflow, count, block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < count
    part = tl.load(slab + offset, valid, other=0).to(tl.float32)
    value = tl.load(accum + offset, valid, other=0) + part
    tl.store(accum + offset, value, valid)
    if tl.sum((valid & ~(tl.abs(part) <= 65504)).to(tl.int32), axis=0) > 0:
        tl.atomic_or(overflow, 1, sem="relaxed")


@triton.jit
def _count_selected_groups(indices, counts, queries, context, width: tl.constexpr, chunk: tl.constexpr,
                           buckets: tl.constexpr, causal: tl.constexpr, block: tl.constexpr):
    group = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    row = group // (width // 4)
    slot = tl.arange(0, 4)
    keys = tl.load(indices + group[:, None] * 4 + slot[None, :], row[:, None] < queries, other=-1)
    valid = (keys >= 0) & (keys < context)
    if causal:
        valid = valid & (keys <= (row + context - queries)[:, None])

    # Aligned selector groups contribute one count to each of their four keys.
    # Mixed groups count individually, so the bucket count bounds every key.
    first = tl.sum(tl.where(slot[None, :] == 0, keys, 0), axis=1)
    complete = ((first & 3) == 0) & (
        tl.sum((valid & (keys == first[:, None] + slot[None, :])).to(tl.int32), axis=1) == 4
    )
    count_slot = valid & ((slot[None, :] == 0) | ~complete[:, None])
    destination = (row // chunk)[:, None] * buckets + (keys >> 2)
    tl.atomic_add(counts + destination, 1, count_slot, sem="relaxed")


@triton.jit
def _mark_hot_chunks(counts, hot, buckets: tl.constexpr, limit: tl.constexpr, block: tl.constexpr):
    chunk = tl.program_id(0)
    key = tl.program_id(1) * block + tl.arange(0, block)
    n = tl.load(counts + chunk * buckets + key, key < buckets, other=0)
    if tl.max(n, axis=0) > limit:
        tl.atomic_or(hot + chunk, 1, sem="relaxed")


def _hot_chunks(indices, context, chunk, causal):
    queries, width = indices.shape[1:]
    n_chunks = triton.cdiv(queries, chunk)
    if min(chunk, queries) * width <= _HALF_EXACT_COUNT:
        return [False] * n_chunks
    buckets = triton.cdiv(context, 4)
    counts = torch.zeros((n_chunks, buckets), device=indices.device, dtype=torch.int32)
    flags = torch.zeros(n_chunks, device=indices.device, dtype=torch.int32)
    _count_selected_groups[(triton.cdiv(indices.numel() // 4, 256),)](
        indices, counts, queries, context, width, chunk, buckets, causal, 256,
    )
    _mark_hot_chunks[(n_chunks, triton.cdiv(buckets, 2048))](counts, flags, buckets, _HALF_EXACT_COUNT, 2048)
    return flags.tolist()


def _replay_slabs(q8, c, do8, scales, indices, lse_log2, delta, softmax_scale, causal, ds, dq, dc,
                   half, overflow, hot):
    from flash_attn.cute import interface as fa4

    qs, gs = scales
    queries, context, width = q8.size(1), c.size(1), indices.size(-1)
    chunk = ds.size(1)
    for start in range(0, queries, chunk):
        end = min(start + chunk, queries)
        extent = min(context, context - queries + end) if causal else context
        rows = slice(start, end)
        if extent <= 0:
            if dq is not None:
                dq[:, rows].zero_()
            continue

        q = decode_e4m3(q8[:, rows], qs)
        dout = decode_e4m3(do8[:, rows], gs)
        scores = ds[:, :end - start]
        packed = half is not None and not hot[start // chunk]
        acc = half[:, :extent].zero_() if packed else dc[:, :extent]
        selected = indices[:, rows]
        args = (dout, c[:, :extent], q, None, acc, scores, selected, softmax_scale, None, delta[:, rows],
                None, None, lse_log2[:, rows], None, None, None, None, None)
        _gradient_kernel(args, width, causal, packed, q8.device)(*args)
        if packed:
            count = acc.numel()
            _merge_half[(triton.cdiv(count, 2048),)](dc, acc, overflow, count, 2048)
        if dq is not None:
            fa4._sparse_mla_dq_dqv(scores, None, c.squeeze(2), None, dq[:, rows], selected, None, None)
        del args, q, dout


def replay(q8, c8, do8, scales, indices, lse, delta, softmax_scale, causal, chunk, packed):
    """Return BF16 query and FP32 latent gradients in the replay scale."""
    qs, cs, gs = scales
    c = decode_e4m3(c8, cs).unsqueeze(2)
    dq = torch.empty_like(q8, dtype=torch.bfloat16)
    dc = torch.zeros_like(c, dtype=torch.float32)
    ds = torch.empty((1, min(chunk, q8.size(1)), 64, indices.size(-1)), dtype=torch.bfloat16, device=q8.device)
    hot = _hot_chunks(indices, c.size(1), ds.size(1), causal) if packed else None
    use_half = packed and not all(hot)
    half = torch.empty_like(c, dtype=torch.float16) if use_half else None
    overflow = torch.zeros((), device=q8.device, dtype=torch.int32) if use_half else None
    lse_log2 = torch.empty_like(lse)
    _convert_lse[(triton.cdiv(lse.numel(), 256),)](lse, lse_log2, lse.numel(), 256)
    _replay_slabs(q8, c, do8, (qs, gs), indices, lse_log2, delta, softmax_scale, causal, ds, dq, dc,
                  half, overflow, hot)
    if use_half and overflow.item():
        # The query gradient is independent of the latent reduction.
        _replay_slabs(q8, c, do8, (qs, gs), indices, lse_log2, delta, softmax_scale, causal, ds,
                      None, dc.zero_(), None, None, None)
    return dq, dc.squeeze(2)
