"""Shared single-GPU and context-parallel SM100 MLA operations."""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import torch
from torch.autograd.function import once_differentiable

from ._mla_replay import replay
from .mla import _FA4_VERSION
from .mla_quant import _e4m3_scale, quantize_e4m3


@lru_cache(maxsize=1)
def _forward_entrypoint():
    try:
        actual = version("flash-attn-4")
    except PackageNotFoundError:
        actual = None
    if actual != _FA4_VERSION:
        raise RuntimeError(f"SM100 sparse MLA requires flash-attn-4=={_FA4_VERSION}, found {actual}")
    from flash_attn.cute.config import MlaFwdConfig
    from flash_attn.cute.interface import _flash_attn_fwd

    return _flash_attn_fwd, MlaFwdConfig


def _forward(q8, c8, indices, qs, cs, scale, causal):
    forward, config_type = _forward_entrypoint()
    # The pinned 2-CTA forward cannot consume FP8. Keep the pinned 1-CTA
    # schedule even when FLASH_ATTENTION_MLA_1CTA changes FA4's default.
    queries = q8.size(1)
    config = config_type(
        kernel="1cta", tile_m=128, tile_n=128, q_stage=2 if queries > 2 else 1,
        num_splits=1, pack_gqa=True, use_clc_scheduler=True, s_ahead=queries >= 8,
    )
    out, lse, *_ = forward(
        None, None, c8.unsqueeze(2), qv=q8, gather_kv_indices=indices,
        softmax_scale=scale, causal=causal, return_lse=True, q_descale=qs, v_descale=cs,
        config=config,
    )
    return out, lse


def _backward(q8, c8, qs, cs, dout, indices, lse, scale, causal, chunk, packed, *, grad_scale=None, max_grad=None):
    """Return the query gradient and the latent gradient with its separate gain."""
    dout = dout.contiguous()
    if grad_scale is None:
        grad_scale, max_grad = _e4m3_scale(dout, power_of_two=True)
    # Bound the replay linear scale before FP16 reduction, then restore the
    # original gradient scale once the independent contractions are complete.
    replay_scale = torch.where(max_grad == 0, grad_scale, grad_scale.clamp(1 / 256, 1 / 64))
    gain = grad_scale / replay_scale
    dq, dc = replay(q8, c8, qs, cs, dout, grad_scale, replay_scale, indices, lse.contiguous(),
                    scale, causal, chunk, packed)
    gain = gain.item()
    if gain != 1:
        dq.mul_(gain)
    return dq, dc, gain


class SparseMLA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, latent, selected, scale, causal, chunk, packed):
        with torch.cuda.device(q.device):
            q8, qs = quantize_e4m3(q.contiguous(), power_of_two=True)
            c8, cs = quantize_e4m3(latent.contiguous(), power_of_two=True)
            out, lse = _forward(q8, c8, selected, qs, cs, scale, causal)
        ctx.save_for_backward(q8, c8, qs, cs, selected, lse)
        ctx.options = (scale, causal, chunk, packed)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        q8, c8, qs, cs, selected, lse = ctx.saved_tensors
        scale, causal, chunk, packed = ctx.options
        with torch.cuda.device(q8.device):
            dq, dc, gain = _backward(q8, c8, qs, cs, dout, selected, lse, scale, causal, chunk, packed)
            if gain != 1:
                dc.mul_(gain)
            return dq, dc.to(torch.bfloat16), None, None, None, None, None
