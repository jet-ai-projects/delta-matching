"""Measured bounded-workspace Hopper D128 panels for matched zigzag CP."""

import torch


LOCAL_ROWS = 524288
HALF_ROWS = LOCAL_ROWS // 2
_CAUSAL = (LOCAL_ROWS, LOCAL_ROWS, True)
_SHORT_KEY = (LOCAL_ROWS, HALF_ROWS, False)
_SHORT_QUERY = (HALF_ROWS, LOCAL_ROWS, False)
_PANELS = {
    (HALF_ROWS, HALF_ROWS, True): (1, 32768, 50688),
    (HALF_ROWS, HALF_ROWS // 2, False): (1, 65536, 48640),
    (HALF_ROWS // 2, HALF_ROWS, False): (3, 32768, 33792),
    _CAUSAL: (1, 65536, 32256),
    _SHORT_KEY: (1, 65536, 65536),
    _SHORT_QUERY: (3, 49152, 33792),
}


def panel_plan(nq, nk, causal, *, workspace_limit=None):
    """Return cohort size and panel extents for the measured CP4 geometry."""
    plan = _PANELS.get((nq, nk, causal))
    if plan is None or workspace_limit is None:
        return plan
    heads, queries, keys = plan
    # Per-cohort dS/psi, dKV carry and gMax, dQ carry and psiMax, plus the
    # full native query packet for a noncausal cohort. Returned grads are separate.
    qm, kn = queries // 64, keys // 128
    workspace = qm * kn * (64 * 128 + 4)
    if queries < nq:
        workspace += kn * (2 * 128 * 128 * 4 + 2 * 4)
    if keys < nk:
        workspace += nq * 128 * 4 + nq // 64 * 4
    if not causal:
        workspace += nq * 128 * 4
    return plan if heads * workspace + 20 <= workspace_limit else None


def eligible(q, k, *, workspace_limit=None):
    """Check the original 1M or 2M CP4 shard and its three role budgets."""
    if q.ndim != 4 or k.ndim != 4:
        return False
    rows = q.size(1)
    if rows not in (HALF_ROWS, LOCAL_ROWS) or tuple(q.shape) != (1, rows, 24, 128):
        return False
    if tuple(k.shape) != (1, rows, 4, 128):
        return False
    roles = ((rows, rows, True), (rows, rows // 2, False), (rows // 2, rows, False))
    return all(panel_plan(*role, workspace_limit=workspace_limit) is not None for role in roles)


def native_available(ops):
    """The tuned native operators are present in release builds."""
    return hasattr(ops, "_cp_d128_packet") and hasattr(ops, "_cp_d128_panel")


def forward(ops, operands, scale, causal):
    """Build a temporary V twin only for the measured packed forward routes."""
    q, _, v, *_ = operands
    shape = q.shape[1], v.shape[1], causal
    heads = q.size(2), v.size(2)
    packed = (q.size(0) == 1 and q.size(3) == 128 and
              (shape in _PANELS and heads == (24, 4) or
               shape in (_SHORT_KEY, _SHORT_QUERY) and heads == (12, 2)))
    vt = ops.twin_vt(v) if packed else None
    return ops.fwd_fp8(*operands, scale, causal, vt)


def delta_parts(ops, operands, causal):
    """Return matched numerator and mass in the original native operand order."""
    return ops.delta_fp8_parts(*operands, causal)


def backward(do, q, k, v, lse, delta, kt, qt, dot, qs, ks, vs, dos, scale,
             causal, q_panel, k_panel):
    """Run a bounded D128 cohort and return per-query-head BF16 dQ/dK/dV."""
    shape = q.size(1), k.size(1), causal
    panel = _PANELS.get(shape)
    if panel is None or (q.size(0), q.size(2), k.size(2), q.size(3), q_panel, k_panel) != (
            1, panel[0], 1, 128, panel[1], panel[2]):
        raise ValueError("Expected a supported Hopper D128 CP cohort")

    ops = torch.ops.delta_matching
    if not causal:
        return ops._cp_d128_packet(do, q, k, v, lse, delta, kt, qs, ks, vs, dos,
                                   scale, q_panel, k_panel, shape != _SHORT_QUERY)
    if qt is None or dot is None:
        from .twins import twin_pi

        def query_twin(tensor):
            head_major = tensor.transpose(1, 2).flatten(0, 1).contiguous()
            return twin_pi(head_major).unflatten(0, (tensor.size(0), tensor.size(2)))

        qt, dot = query_twin(q), query_twin(do)
    return ops._cp_d128_panel(do, q, k, v, lse, delta, kt, qt, dot, qs, ks, vs, dos,
                              scale, causal, q_panel, k_panel)
