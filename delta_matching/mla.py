"""Sparse absorbed multihead latent attention with matched backward."""

from __future__ import annotations

import math

import torch
from torch.autograd.function import once_differentiable


GLM53_FLASH_HEADS = 64
GLM53_FLASH_LATENT_DIM = 512
GLM53_FLASH_HEAD_DIM = 256
GLM53_FLASH_SCALE = GLM53_FLASH_HEAD_DIM ** -0.5
_FA4_COMMIT = "b2edfab9f8fa81205884cdc9c0b8859cd32934d3"   # the FlashAttention-4 commit carried as delta_matching._fa4


def sparse_mla(q, latent, indices, *, softmax_scale=GLM53_FLASH_SCALE, causal=True,
               query_chunk=None, accumulation="fp16", grouped=False):
    """Run sparse absorbed MLA on SM100 with first-order eager autograd.

    Q is BF16 [1,Q,64,512], the shared latent is BF16 [1,K,512], and
    indices are int32 [1,Q,T]. Sparse slots outside [0,K) are masked.
    Causal mode aligns the ends of Q and K. Each duplicate slot contributes.

    Forward encodes Q and the latent as FP8 and returns BF16 [1,Q,64,512].
    Backward uses straight-through gradients on the encoded operands and
    returns BF16 gradients. FP16 latent accumulation merges each chunk in
    FP32 and retries the latent reduction in FP32 if a chunk overflows.
    Select accumulation="fp32" to reduce rounding in the latent sum.
    Latent-gradient atomics in both modes are nondeterministic.

    Set grouped=True to enable the verified GLM-5.3-Flash selector fast path
    for causal equal-length inputs. Slots 0–2047 hold aligned four-token
    groups and slots 2048–2050 hold the live causal tail. Other layouts use
    the general sparse kernel. If query_chunk is omitted, the grouped path
    selects a chunk for the context length and the general path uses 4096.
    """
    general_chunk = 4096 if query_chunk is None else query_chunk
    _validate_sm100(q, latent, indices, softmax_scale, general_chunk, accumulation)
    from ._mla_sm100 import SparseMLA

    selected = _prepare_indices(indices)
    packed = accumulation == "fp16"
    scale = float(softmax_scale)
    if grouped and causal and q.size(1) == latent.size(1) and indices.size(-1) in (2051, 2176):
        from ._mla_grouped_indices import certify_grouped_indices

        if certify_grouped_indices(selected):
            from ._mla_grouped import GroupedSparseMLA, default_chunk

            chunk = default_chunk(q.size(1)) if query_chunk is None else query_chunk
            return GroupedSparseMLA.apply(q, latent, indices.contiguous(), selected, scale, chunk, packed)
    return SparseMLA.apply(q, latent, selected, scale, bool(causal), general_chunk, packed)


def sparse_mla_cp(q, latent, selected_global, *, group, softmax_scale=GLM53_FLASH_SCALE,
                  query_chunk=4096, accumulation="fp16"):
    """Run causal sparse MLA across a caller-owned NCCL process group.

    Each rank owns equal front and back zigzag chunks in group rank order
    [rank, 2 * group_size - 1 - rank]. The local query and latent lengths
    agree across the group. Selected IDs refer to the global logical
    sequence. In training, each rank includes the output in its backward
    pass and at least one local operand requires grad. All ranks call
    forward and backward in the same order with the same kernel options.
    Returns the local BF16 output. Backward reduces the shared-latent
    gradient in FP32 before returning the owner's BF16 shard.
    """
    _validate_sm100(q, latent, selected_global, softmax_scale, query_chunk, accumulation)
    from ._mla_cp import sparse_mla_cp as _sparse_mla_cp

    return _sparse_mla_cp(q, latent, selected_global, group=group, softmax_scale=float(softmax_scale),
                          query_chunk=query_chunk, accumulation=accumulation)


def _prepare_indices(indices):
    padding = -indices.size(-1) % 128
    if padding:
        return torch.nn.functional.pad(indices, (0, padding), value=-1)
    selected = indices.contiguous()
    # A contiguous storage-offset view can still violate CuTe's alignment.
    return selected.clone() if selected.data_ptr() % 16 else selected


def _validate_sm100(q, latent, indices, softmax_scale, query_chunk, accumulation):
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[2:] != (GLM53_FLASH_HEADS, GLM53_FLASH_LATENT_DIM):
        raise ValueError("expected q [1,Q,64,512]")
    if latent.ndim != 3 or latent.shape[0] != 1 or latent.size(2) != GLM53_FLASH_LATENT_DIM:
        raise ValueError("expected shared latent [1,K,512]")
    if indices.ndim != 3 or indices.shape[:2] != q.shape[:2]:
        raise ValueError("expected sparse indices [1,Q,T]")
    if not q.size(1) or not latent.size(1) or not 0 < indices.size(-1) <= 2176:
        raise ValueError("queries and keys must be nonempty and each query needs 1 to 2176 slots")
    if q.dtype != torch.bfloat16 or latent.dtype != torch.bfloat16 or indices.dtype != torch.int32:
        raise TypeError("expected BF16 q and latent and int32 indices")
    if q.device != latent.device or q.device != indices.device or not q.is_cuda:
        raise ValueError("q, latent, and indices must be on the same CUDA device")
    if torch.cuda.get_device_capability(q.device) != (10, 0):
        raise ValueError("sparse MLA requires an SM100 CUDA device")
    if type(query_chunk) is not int or query_chunk < 1 or not math.isfinite(softmax_scale) or softmax_scale <= 0:
        raise ValueError("query_chunk and softmax_scale must be positive")
    if accumulation not in ("fp16", "fp32"):
        raise ValueError('accumulation must be "fp16" or "fp32"')


def _selected_latents(latent, indices, start, stop, query_length, causal):
    keys = latent.size(1)
    selected = indices[:, start:stop]
    valid = (selected >= 0) & (selected < keys)
    if causal:
        positions = torch.arange(start, stop, device=latent.device) + keys - query_length
        valid = valid & (selected <= positions[None, :, None])
    safe = selected.clamp(0, keys - 1).long()
    batch = torch.arange(latent.size(0), device=latent.device)[:, None, None]
    values = latent[batch, safe].masked_fill(~valid[..., None], 0)
    return values, safe, valid


def _probabilities(queries, values, valid, scale):
    scores = (queries @ values.transpose(-1, -2)) * scale
    scores = scores.masked_fill(~valid[..., None, :], -torch.inf)
    live = valid.any(dim=-1)[..., None, None]
    probabilities = torch.softmax(torch.where(live, scores, 0.0), dim=-1)
    return probabilities.masked_fill(~valid[..., None, :], 0)


class _SparseMLAReference(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, latent, indices, scale, causal, query_chunk):
        ctx.save_for_backward(q, latent, indices)
        ctx.scale, ctx.causal, ctx.query_chunk = scale, causal, query_chunk
        work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        context = latent.to(work_dtype)
        output = torch.empty_like(q)
        for start in range(0, q.size(1), query_chunk):
            stop = min(start + query_chunk, q.size(1))
            values, _, valid = _selected_latents(context, indices, start, stop, q.size(1), causal)
            p = _probabilities(q[:, start:stop].to(work_dtype), values, valid, scale)
            output[:, start:stop] = p @ values
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        q, latent, indices = ctx.saved_tensors
        scale, causal, query_chunk = ctx.scale, ctx.causal, ctx.query_chunk
        work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        context = latent.to(work_dtype)
        dq = torch.empty_like(q) if ctx.needs_input_grad[0] else None
        dlatent = torch.zeros_like(context) if ctx.needs_input_grad[1] else None
        for start in range(0, q.size(1), query_chunk):
            stop = min(start + query_chunk, q.size(1))
            values, safe, valid = _selected_latents(context, indices, start, stop, q.size(1), causal)
            queries = q[:, start:stop].to(work_dtype)
            grad = dout[:, start:stop].to(work_dtype)
            p = _probabilities(queries, values, valid, scale)
            dp = grad @ values.transpose(-1, -2)
            mass = p.sum(dim=-1, keepdim=True)
            delta = (p * dp).sum(dim=-1, keepdim=True) / torch.where(mass > 0, mass, 1)
            ds = (p * (dp - delta) * scale).masked_fill(~valid[..., None, :], 0)
            if dq is not None:
                dq[:, start:stop] = ds @ values
            if dlatent is not None:
                # The shared latent supplies both keys and values.
                updates = p.transpose(-1, -2) @ grad + ds.transpose(-1, -2) @ queries
                updates = updates.masked_fill(~valid[..., None], 0)
                for batch in range(q.size(0)):
                    dlatent[batch].index_add_(0, safe[batch].flatten(), updates[batch].flatten(0, 1))
        return dq, dlatent.to(latent.dtype) if dlatent is not None else None, None, None, None, None


def sparse_mla_reference(q, latent, indices, *, softmax_scale=GLM53_FLASH_SCALE, causal=True, query_chunk=32):
    """Attend with absorbed queries [B,Q,H,R] to shared latent keys and values [B,K,R].

    Indices have shape [B,Q,T]. Out-of-range slots, including -1 padding, are
    masked. Causality aligns the ends of Q and K. Empty rows return zero.
    The result is [B,Q,H,R]. The backward uses the probability-weighted
    dP of its own recomputation to center dS.
    """
    if q.ndim != 4 or latent.ndim != 3 or indices.ndim != 3:
        raise ValueError("expected q [B,Q,H,R], latent [B,K,R] and indices [B,Q,T]")
    if q.size(0) != latent.size(0) or q.size(-1) != latent.size(-1) or indices.shape[:2] != q.shape[:2]:
        raise ValueError("batch, latent and query dimensions must agree")
    if q.device != latent.device or q.device != indices.device:
        raise ValueError("all inputs must be on the same device")
    if q.dtype != latent.dtype or q.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("q and latent must share a supported floating-point dtype")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("indices must be int32 or int64")
    if not latent.size(1) or not indices.size(-1) or not q.size(-1):
        raise ValueError("key, selection and latent dimensions must be nonempty")
    if not isinstance(query_chunk, int) or query_chunk < 1 or not math.isfinite(softmax_scale) or softmax_scale <= 0:
        raise ValueError("query_chunk and softmax_scale must be positive")
    return _SparseMLAReference.apply(q, latent, indices, softmax_scale, causal, query_chunk)


def absorb_query(q, key_weight):
    """Map projected queries [B,Q,H,D] to latent space with Wk [H,D,R]."""
    return torch.einsum("bqhd,hdr->bqhr", q, key_weight)


def expand_value(latent_output, value_weight):
    """Apply Wv [H,Dv,R] after attention in shared latent value space."""
    return torch.einsum("bqhr,hdr->bqhd", latent_output, value_weight)
