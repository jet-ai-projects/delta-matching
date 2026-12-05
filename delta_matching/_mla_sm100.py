"""FP8 sparse MLA and matched SM100 backward orchestration."""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import torch
from torch.autograd.function import once_differentiable

from .mla import _FA4_VERSION
from ._mla_replay import replay
from .mla_quant import _quantize_e4m3, quantize_e4m3
from .mla_tma_stats import tma_sparse_delta


@lru_cache(maxsize=1)
def _forward_entrypoint():
    try:
        actual = version("flash-attn-4")
    except PackageNotFoundError:
        actual = None
    if actual != _FA4_VERSION:
        raise RuntimeError(f"SM100 sparse MLA requires flash-attn-4=={_FA4_VERSION}, found {actual}")
    from flash_attn.cute.interface import _flash_attn_fwd

    return _flash_attn_fwd


class SparseMLA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, latent, selected, scale, causal, chunk, packed):
        with torch.cuda.device(q.device):
            forward = _forward_entrypoint()
            q8, qs = quantize_e4m3(q.contiguous(), power_of_two=True)
            c8, cs = quantize_e4m3(latent.contiguous(), power_of_two=True)
            out, lse, *_ = forward(
                None, None, c8.unsqueeze(2), qv=q8, gather_kv_indices=selected,
                softmax_scale=scale, causal=causal, return_lse=True, q_descale=qs, v_descale=cs,
            )
        ctx.save_for_backward(q8, c8, qs, cs, selected, lse)
        ctx.options = (scale, causal, chunk, packed)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        q8, c8, qs, cs, selected, lse = ctx.saved_tensors
        scale, causal, chunk, packed = ctx.options
        with torch.cuda.device(q8.device):
            do8, gs, maximum = _quantize_e4m3(dout.contiguous(), power_of_two=True)
            # Keep decoded dO in range for the FP16 sum. Use the same replay
            # scale for dP, matched delta, and both latent contributions.
            replay_scale = torch.where(maximum == 0, gs, gs.clamp(1 / 256, 1 / 64))
            gain = gs / replay_scale
            scales = (qs, cs, replay_scale)
            lse = lse.contiguous()
            delta = tma_sparse_delta(q8, c8, do8, scales, selected, lse, softmax_scale=scale, causal=causal,
                                     block_n=128, num_warps=8, tmem_lhs=True)
            dq, dc = replay(q8, c8, do8, scales, selected, lse, delta, scale, causal, chunk, packed)
            multiplier = gain.item()
            if multiplier != 1:
                dq.mul_(multiplier)
                dc.mul_(multiplier)
            return dq, dc.to(torch.bfloat16), None, None, None, None, None
