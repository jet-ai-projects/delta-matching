"""Native policies for Hopper D256 context-parallel attention."""

import torch


PANEL_HEADS = 2
_LOCAL_ROWS = 262144
_WIDE_PANELS = {
    (262144, 262144, True): (32768, 16384),
    (262144, 131072, False): (32768, 8192),
    (131072, 262144, False): (32768, 16384),
}


def _cuda_operator(ops, name):
    operator = getattr(ops, name, None)
    if operator is not None and torch._C._dispatch_has_kernel_for_dispatch_key(f"delta_matching::{name}", "CUDA"):
        return operator
    return None


def delta_parts_operator(ops):
    """Keep the slab-based prepass available when using an older library."""
    operator = _cuda_operator(ops, "delta_fp8_parts_cp_d256")
    return ops.delta_fp8_parts if operator is None else operator


def panel_plan(ops, q, k, query_rows, key_rows, q_start, causal, workspace_cap):
    batch, nq, heads, width = q.shape
    _, nk, kv_heads, _ = k.shape
    if (width != 256 or not batch or not heads or not kv_heads or heads % (kv_heads * PANEL_HEADS)
            or not 64 <= nq <= _LOCAL_ROWS or not 64 <= nk <= _LOCAL_ROWS
            or nq % 64 or nk % 64 or q_start % 64):
        return None
    operator = _panel_operator(ops, q)
    if operator is None:
        return None

    panels = min(16384, nq), min(4096 if nk < nq else 8192, nk)
    if (batch, query_rows, key_rows, heads, kv_heads) == (1, _LOCAL_ROWS, _LOCAL_ROWS, 24, 4):
        panels = _WIDE_PANELS.get((nq, nk, causal), panels)

    # One native call processes two query heads sharing one KV head. Account
    # for dS and psi, FP32 dQ and dK/dV carry, and the current panel's K twin.
    qp, kp = panels
    tiles_q, tiles_k = qp // 64, kp // 64
    scores = tiles_q * tiles_k * (64 * 64 + 4)
    dq_carry = (nq // 64) * (64 * width + 1) * 4
    kv_carry = tiles_k * (2 * 64 * width + 4) * 4
    scratch_bytes = PANEL_HEADS * (scores + dq_carry + kv_carry) + kp * width + 20
    try:
        cap = workspace_cap()
    except (ValueError, OverflowError):
        return None
    if scratch_bytes > cap:
        return None
    return operator, panels


def _panel_operator(ops, q):
    if q.is_cuda and torch.cuda.get_device_capability(q.device) == (9, 0):
        return _cuda_operator(ops, "bwd_fp8_panel_cp_d256")
    return None
