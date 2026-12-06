"""Matched FP8 attention for an ordered zigzag context-parallel group."""

import torch
import torch.distributed as dist
from torch import Tensor
from torch.autograd.function import once_differentiable
from torch.distributed.distributed_c10d import _resolve_process_group

from ._cp_ring import (
    _Ring, _backward, _forward, _matched_delta, _rotate_kv, _row_slices, _steps,
    zigzag_indices, zigzag_spans,
)

__all__ = ["matched_attention", "zigzag_indices", "zigzag_spans"]


def _capability(q):
    if not q.is_cuda:
        raise ValueError("Context-parallel Delta-Matching requires CUDA tensors")
    capability = torch.cuda.get_device_capability(q.device)
    if capability not in ((9, 0), (10, 0)):
        raise ValueError(f"Context-parallel Delta-Matching requires SM90 or SM100, got {capability}")
    return capability


def _backend(q):
    if _capability(q) == (10, 0):
        from . import _cp_sm100

        options = {"rectangular": True, "rectangular_backward": True, "recompute": q.shape[-1] == 256}
        return _cp_sm100, options
    from . import _cp_sm90

    return _cp_sm90, {"recompute": True}


def _run_forward(q, k, v, ring, backend, options):
    query, kv = backend.prepare(q, k, v, q.shape[-1] ** -0.5, group=ring.group, **options)
    if hasattr(backend, "ring_forward"):
        out, lse, query, kv = backend.ring_forward(query, kv, ring)
    else:
        out, lse, _ = _forward(backend, query, kv, ring, q.shape[1] // 2, ())
    return out.bfloat16(), (lse, query.codes, query.scales, *kv)


def _run_backward(grad_out, saved, ring, backend, options):
    lse, codes, scales, *kv = saved
    query = backend.Query(codes, scales, **options)
    kv = tuple(kv)
    if hasattr(backend, "ring_backward"):
        grads = backend.ring_backward(query, grad_out, lse, kv, ring)
        return tuple(grad.bfloat16() for grad in grads)
    block = codes.shape[1] // 2
    state = backend.prepare_backward(query, grad_out.contiguous())
    lse_rows = _row_slices(lse, ring, block)
    delta, _ = _matched_delta(backend, state, _steps(ring, _rotate_kv(ring, kv), block),
                              lse_rows, False, None, None)
    grads = _backward(backend, state, _steps(ring, _rotate_kv(ring, kv), block), ring,
                      lse_rows, _row_slices(delta, ring, block), None)
    return tuple(grad.bfloat16() for grad in grads)


class _MatchedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, group):
        ctx.ring = _Ring.create(group)
        ctx.backend, ctx.options = _backend(q)
        out, state = _run_forward(q, k, v, ctx.ring, ctx.backend, ctx.options)
        ctx.save_for_backward(*state)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        return *_run_backward(grad_out, ctx.saved_tensors, ctx.ring, ctx.backend, ctx.options), None


def _ring_from_name(group_name):
    # The group handle stays in the runtime. Fake kernels only see tensor
    # metadata and neither resolve a process group nor run collectives.
    if group_name:
        return _Ring.create(_resolve_process_group(group_name))
    if dist.is_initialized():
        raise RuntimeError("The compiled CP1 call requires an uninitialized process group")
    return _Ring.create(None)


@torch.library.custom_op("delta_matching::_cp_matched_forward", mutates_args=(), tags=(torch.Tag.cudagraph_unsafe,))
def _compiled_forward(q: Tensor, k: Tensor, v: Tensor, group_name: str) -> tuple[
    Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
]:
    backend, options = _backend(q)
    out, state = _run_forward(q, k, v, _ring_from_name(group_name), backend, options)
    return out.contiguous(), *state


@_compiled_forward.register_fake
def _fake_forward(q, k, v, group_name):
    batch, tokens, heads, width = q.shape
    kv_heads = k.shape[2]
    if _capability(q) == (9, 0):
        from .core import blocks

        q_block, k_block = blocks(width)
        codes = q.new_empty((batch, heads, tokens, width), dtype=torch.float8_e4m3fn).transpose(1, 2)
        kv_shape = (batch, kv_heads, tokens, width)
    else:
        q_block = k_block = 32
        codes = q.new_empty(q.shape, dtype=torch.float8_e4m3fn)
        kv_shape = k.shape
    kv_scales = (batch, kv_heads, tokens // k_block * 4)
    return (
        q.new_empty(q.shape), q.new_empty((batch, heads, tokens), dtype=torch.float32),
        codes, q.new_empty((batch, heads, tokens // q_block), dtype=torch.float32),
        k.new_empty(kv_shape, dtype=torch.uint8), k.new_empty(kv_scales, dtype=torch.uint8),
        v.new_empty(kv_shape, dtype=torch.uint8), v.new_empty(kv_scales, dtype=torch.uint8),
    )


@torch.library.custom_op("delta_matching::_cp_matched_backward", mutates_args=(), tags=(torch.Tag.cudagraph_unsafe,))
def _compiled_backward(dout: Tensor, lse: Tensor, codes: Tensor, scales: Tensor,
                       wire: list[Tensor], group_name: str) -> tuple[Tensor, Tensor, Tensor]:
    backend, options = _backend(codes)
    grads = _run_backward(dout, (lse, codes, scales, *wire), _ring_from_name(group_name), backend, options)
    return tuple(grad.contiguous() for grad in grads)


@_compiled_backward.register_fake
def _fake_backward(dout, lse, codes, scales, wire, group_name):
    kv_shape = wire[0].shape
    if _capability(codes) == (9, 0):
        batch, heads, tokens, width = kv_shape
        kv_shape = (batch, tokens, heads, width)
    return dout.new_empty(codes.shape), dout.new_empty(kv_shape), dout.new_empty(kv_shape)


def _setup_compiled_context(ctx, inputs, output):
    ctx.group_name = inputs[3]
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*output[1:])


def _compiled_autograd_backward(ctx, dout, *_state_grads):
    if dout is None:
        return None, None, None, None
    lse, codes, scales, *wire = ctx.saved_tensors
    return *_compiled_backward(dout, lse, codes, scales, wire, ctx.group_name), None


_compiled_forward.register_autograd(_compiled_autograd_backward, setup_context=_setup_compiled_context)
# Preserve the order and execution of collectives across graph optimizations.
_compiled_forward.register_effect(torch.library.EffectType.ORDERED)
_compiled_backward.register_effect(torch.library.EffectType.ORDERED)


def matched_attention(q, k, v, *, group=None):
    """Run causal Delta-Matching on BF16 local shards in BSHD layout.

    Use ``zigzag_indices`` with the rank and size within the ordered process
    group. All group members must call forward and backward in the same order.
    A missing group uses WORLD when distributed is initialized and CP1 otherwise.

    Head width must be 128 or 256 and the number of KV heads must divide the
    number of query heads. On SM100 local sequence length must be divisible by
    256. On SM90 the divisor is 256 at D128 and 128 at D256, doubled for CP > 1.
    The caller owns sharding and parameter-gradient reductions. The same API
    supports ``torch.compile(fullgraph=True)`` and first-order gradients. Keep
    the process group alive through backward.
    """
    if any(t.ndim != 4 or t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v)):
        raise ValueError("Q, K and V must be BF16 BSHD tensors on the same device")
    if not all(t.numel() for t in (q, k, v)):
        raise ValueError("Q, K and V must be nonempty")
    if torch.compiler.is_compiling():
        group = dist.group.WORLD if group is None else group
        group_name = group.group_name if group is not None else ""
        return _compiled_forward(q, k, v, group_name)[0]
    return _MatchedAttention.apply(q, k, v, group)
