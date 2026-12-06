"""Tensorwise E4M3 packing without full-sized FP32 temporary tensors."""

import torch
import triton
import triton.language as tl


_FP8 = torch.float8_e4m3fn
_MAX = torch.finfo(_FP8).max
_BLOCK = 16384


@triton.jit
def _absmax_blocks(x, partial, count, block: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    values = tl.load(x + index, index < count, other=0).to(tl.float32)
    maximum = tl.max(tl.abs(values), axis=0)
    has_nan = tl.max((values != values).to(tl.int32), axis=0)
    maximum = tl.where(has_nan != 0, float("nan"), maximum)
    tl.store(partial + tl.program_id(0), maximum)


@triton.jit
def _pack_blocks(x, scale_ptr, codes, count, block: tl.constexpr, limit: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    values = tl.load(x + index, index < count, other=0).to(tl.float32)
    scale = tl.load(scale_ptr)
    normalized = tl.div_rn(values, scale)
    normalized = tl.clamp(normalized, -limit, limit, propagate_nan=tl.PropagateNan.ALL)
    tl.store(codes + index, normalized.to(tl.float8e4nv), index < count)


def _e4m3_scale(x, *, power_of_two):
    if not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous() or not x.numel():
        raise ValueError("expected a nonempty contiguous CUDA BF16 tensor")
    grid = (triton.cdiv(x.numel(), _BLOCK),)
    partial = torch.empty(grid, device=x.device, dtype=torch.float32)
    _absmax_blocks[grid](x, partial, x.numel(), _BLOCK, num_warps=8)
    maximum = partial.amax()
    return _scale_from_max(maximum, power_of_two=power_of_two).reshape(1, 1), maximum


def _scale_from_max(maximum, *, power_of_two):
    scale = torch.where(maximum > 0, maximum / _MAX, 1.0)
    if power_of_two:
        scale = torch.exp2(torch.ceil(torch.log2(scale.clamp_min(torch.finfo(torch.float32).tiny))))
    return scale


def _pack_e4m3(x, scale):
    codes = torch.empty_like(x, dtype=_FP8)
    _pack_blocks[(triton.cdiv(x.numel(), _BLOCK),)](x, scale, codes, x.numel(), _BLOCK, _MAX, num_warps=8)
    return codes


def quantize_e4m3(x, *, power_of_two=False):
    """Return tensorwise E4M3 codes and the FP32 scale expected by native MLA."""
    scale, _ = _e4m3_scale(x, power_of_two=power_of_two)
    return _pack_e4m3(x, scale), scale
