"""Hopper E4M3 blocks for the causal zigzag Delta-Matching ring."""

import os
import sys
from dataclasses import dataclass

import torch
import torch.distributed as dist

from . import _cp_ring, _cp_sm90_d128, _cp_sm90_rotate


@dataclass(frozen=True)
class Query:
    codes: torch.Tensor  # BSHD view of head-major codes
    scales: torch.Tensor  # BHS, one scale per query quantization block
    recompute: bool = False


@dataclass(frozen=True)
class BackwardQuery:
    query: Query
    dout: torch.Tensor
    dout_scales: torch.Tensor
    query_twin: torch.Tensor | None
    dout_twin: torch.Tensor | None


def query_tensors(query):
    return query.codes, query.scales


def restore_query(codes, scales, *, recompute=False):
    return Query(codes, scales, recompute)


def _ops():
    from delta_matching.attn import _ops_gt, _refuse_bf16dp

    ops = _ops_gt()
    _refuse_bf16dp(ops)
    if not hasattr(ops, "delta_fp8_parts"):
        raise RuntimeError("Hopper CP requires the Delta-Matching extension with delta_fp8_parts")
    return ops


def _bhsd(codes, batch, heads):
    return codes.unflatten(0, (batch, heads))


def prepare(q, k, v, scale, group=None, *, recompute=False):
    from delta_matching.core import _check_hd, blocks
    from delta_matching.producers import _quant_strided, kmean_strided, quant_q_m17

    if any(t.ndim != 4 or t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v)):
        raise ValueError("Hopper Delta-Matching requires BF16 BSHD tensors on one device")
    batch, length, heads, width = q.shape
    kv_heads = k.shape[2]
    if (width not in (128, 256) or k.shape != v.shape or k.shape[:2] != q.shape[:2]
            or k.shape[3] != width or not all((batch, length, heads, kv_heads))
            or heads % kv_heads or batch * heads > 65535):
        raise ValueError("Hopper Delta-Matching requires compatible D128 or D256 Q/K/V and valid GQA")
    size = dist.get_world_size(group) if group is not None else 1
    native_alignment = 256 if width == 128 else 128
    alignment = native_alignment * (2 if size > 1 else 1)
    if length % alignment or abs(scale - width ** -0.5) > 1e-12:
        raise ValueError(f"Hopper D{width} CP needs local tokens divisible by {alignment} and scale D**-0.5")
    if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (9, 0):
        raise RuntimeError("The Hopper Delta-Matching backend requires an SM90 GPU")

    with torch.cuda.device(q.device):
        _check_hd(width, _ops())
        q_block, k_block = blocks(width)
        key = k.transpose(1, 2)
        mean = kmean_strided(key)
        if size > 1:
            dist.all_reduce(mean, group=group)
            mean.div_(size)
        q8, qs, _ = quant_q_m17(q.transpose(1, 2), q_block, want_twin=False)
        k8, ks, _ = _quant_strided(key, mean, 1, k_block, False)
        v8, vs, _ = _quant_strided(v.transpose(1, 2), None, 2, k_block, False)
    query = Query(_bhsd(q8, batch, heads).transpose(1, 2), _bhsd(qs, batch, heads), recompute)
    wire = tuple(_bhsd(t, batch, kv_heads).view(torch.uint8) for t in (k8, ks, v8, vs))
    return query, wire


def _query_twin(codes):
    from delta_matching.twins import twin_pi

    batch, _, heads, _ = codes.shape
    return _bhsd(twin_pi(codes.transpose(1, 2).flatten(0, 1).contiguous()), batch, heads)


def prepare_backward(query, dout, *, lazy_twins=False):
    from delta_matching.core import blocks
    from delta_matching.producers import doq_m17

    batch, _, heads, width = query.codes.shape
    with torch.cuda.device(dout.device):
        d8, ds, _, dt = doq_m17(dout.contiguous(), None, heads, blocks(width)[0],
                               want_delta=False, want_twin=not lazy_twins)
        qt = None if lazy_twins else _query_twin(query.codes)
    return BackwardQuery(query, _bhsd(d8, batch, heads).transpose(1, 2), _bhsd(ds, batch, heads),
                         qt, None if lazy_twins else _bhsd(dt, batch, heads))


def _operands(query, wire, q_start, k_end, causal):
    from delta_matching.core import blocks

    q8 = query.codes[:, q_start:]
    k8, ks, v8, vs = wire
    if not 0 <= q_start < query.codes.shape[1] or not 0 < k_end <= k8.shape[2]:
        raise ValueError("Invalid Hopper CP block bounds")
    if causal and q8.shape[1] != k_end:
        raise ValueError("Hopper causal blocks require equal query and key lengths")
    q_block, k_block = blocks(q8.shape[-1])
    return (q8, k8[:, :, :k_end].view(torch.float8_e4m3fn).transpose(1, 2),
            v8[:, :, :k_end].view(torch.float8_e4m3fn).transpose(1, 2),
            query.scales[..., q_start // q_block:].contiguous(),
            ks.view(torch.float32)[..., :k_end // k_block].contiguous(),
            vs.view(torch.float32)[..., :k_end // k_block].contiguous())


def forward_step(query, wire, q_start, k_end, causal):
    operands = _operands(query, wire, q_start, k_end, causal)
    width = query.codes.shape[-1]
    ops = _ops()
    if width == 128 and query.recompute and _cp_sm90_d128.native_available(ops):
        return _cp_sm90_d128.forward(ops, operands, width ** -0.5, causal)
    return ops.fwd_fp8(*operands, width ** -0.5, causal)


def _rotate_d128(query, wire, ring):
    # Every rank and both autograd passes must agree on the wire protocol.
    # Workspace limits only change local kernel selection.
    return (query.recompute and ring.size == 4 and query.codes.shape[1] == _cp_sm90_d128.LOCAL_ROWS
            and _cp_sm90_d128.eligible(query.codes, wire[0].transpose(1, 2))
            and _cp_sm90_d128.native_available(_ops()))


def ring_forward(query, wire, ring):
    if _rotate_d128(query, wire, ring):
        return _cp_sm90_rotate.forward(sys.modules[__name__], query, wire, ring)
    out, lse, _ = _cp_ring._forward(sys.modules[__name__], query, wire, ring, query.codes.shape[1] // 2, ())
    return out, lse, query, wire


def ring_backward(query, grad_out, lse, wire, ring):
    backend = sys.modules[__name__]
    rotate = _rotate_d128(query, wire, ring)
    batch, length, heads, width = query.codes.shape
    direct = rotate
    if (not rotate and ring.size > 1 and query.recompute and (batch, heads, width) == (1, 24, 128)
            and wire[0].shape[1] == 4 and _cp_sm90_d128.native_available(_ops())):
        direct = _d128_panel_plan(length, length, True) is not None
    grad_out = grad_out.contiguous()
    state = prepare_backward(query, grad_out, lazy_twins=True) if direct else prepare_backward(query, grad_out)
    if rotate:
        return _cp_sm90_rotate.backward(backend, state, wire, lse, ring)
    block = query.codes.shape[1] // 2
    rows = _cp_ring._row_slices(lse, ring, block)
    delta, _ = _cp_ring._matched_delta(backend, state, _cp_ring._steps(ring, _cp_ring._rotate_kv(ring, wire), block),
                                       rows, False, None, None)
    return _cp_ring._backward(backend, state, _cp_ring._steps(ring, _cp_ring._rotate_kv(ring, wire), block),
                             ring, rows, _cp_ring._row_slices(delta, ring, block), None, direct_dq=direct)


def _chunks(batch, heads, kv_heads, bytes_per_head, cap):
    """Split independent batches and query heads without changing any native tile geometry."""
    if bytes_per_head == 0:
        yield slice(0, batch), slice(0, heads), slice(0, kv_heads)
        return
    limit = cap // bytes_per_head
    if limit < 1:
        raise RuntimeError(f"One Hopper block head requires {bytes_per_head} workspace bytes, "
                           f"above DM_BWD_WS_LIMIT_GB ({cap} bytes)")
    if limit >= heads:
        batch_step = limit // heads
        for b in range(0, batch, batch_step):
            yield slice(b, min(b + batch_step, batch)), slice(0, heads), slice(0, kv_heads)
        return
    ratio = heads // kv_heads
    groups = max(1, limit // ratio)
    for b in range(batch):
        for start in range(0, kv_heads, groups):
            end = min(start + groups, kv_heads)
            for h in range(start * ratio, end * ratio, limit):
                yield slice(b, b + 1), slice(h, min(h + limit, end * ratio)), slice(start, end)


def _workspace_cap():
    return int(float(os.environ.get("DM_BWD_WS_LIMIT_GB", "8")) * (1 << 30))


def _d128_panel_plan(queries, keys, causal):
    try:
        cap = _workspace_cap()
    except (ValueError, OverflowError):
        # The existing recompute path does not depend on the workspace setting.
        return None
    return _cp_sm90_d128.panel_plan(queries, keys, causal, workspace_limit=cap)


def _backward_operands(state, wire, q_start, k_end, causal, lse):
    from delta_matching.core import blocks

    q8, k8, v8, qs, ks, vs = _operands(state.query, wire, q_start, k_end, causal)
    q_block = blocks(q8.shape[-1])[0]
    return (state.dout[:, q_start:], q8, k8, v8, lse.contiguous(), qs, ks, vs,
            state.dout_scales[..., q_start // q_block:].contiguous())


def delta_step(state, wire, q_start, k_end, causal, lse):
    do, q, k, v, lse, qs, ks, vs, dos = _backward_operands(state, wire, q_start, k_end, causal, lse)
    batch, nq, heads, width = q.shape
    ops = _ops()
    if state.query.recompute:
        if width == 128 and _cp_sm90_d128.native_available(ops):
            return _cp_sm90_d128.delta_parts(ops, (do, q, k, v, lse, qs, ks, vs, dos), causal)
        # The D256 native prepass reuses this scratch for consecutive Q-row
        # slabs while retaining absolute tile masks and reduction order.
        if width == 256:
            from . import _cp_sm90_d256

            delta_parts = _cp_sm90_d256.delta_parts_operator(ops)
            return delta_parts(do, q, k, v, lse, qs, ks, vs, dos, causal, 192 << 20)
        return ops.delta_fp8_parts(do, q, k, v, lse, qs, ks, vs, dos, causal, 64 << 20)
    # D256 stores two FP32 partials per 64-key tile for each of numerator and mass.
    per_head = nq * k_end // 4 if width == 256 else 0
    chunks = tuple(_chunks(batch, heads, k.shape[2], per_head, _workspace_cap()))
    if len(chunks) == 1:
        return ops.delta_fp8_parts(do, q, k, v, lse, qs, ks, vs, dos, causal)
    numerator, mass = torch.empty_like(lse), torch.empty_like(lse)
    for b, h, kv in chunks:
        num_chunk, mass_chunk = ops.delta_fp8_parts(
            do[b, :, h], q[b, :, h], k[b, :, kv], v[b, :, kv], lse[b, h].contiguous(),
            qs[b, h].contiguous(), ks[b, kv].contiguous(), vs[b, kv].contiguous(), dos[b, h].contiguous(), causal,
        )
        numerator[b, h].copy_(num_chunk)
        mass[b, h].copy_(mass_chunk)
    return numerator, mass


def _add_query_gradient(sink, batch, heads, gradient):
    if isinstance(sink, tuple):
        front, back = sink
        block = front.shape[1]
        front[batch, :, heads].add_(gradient[:, :block])
        back[batch, :, heads].add_(gradient[:, block:])
    else:
        sink[batch, :, heads].add_(gradient)


def backward_step(state, wire, q_start, k_end, causal, lse, delta, *, dq_sink=None):
    do, q, k, v, lse, qs, ks, vs, dos = _backward_operands(state, wire, q_start, k_end, causal, lse)
    batch, nq, heads, width = q.shape
    kv_heads = k.shape[2]
    ops = _ops()
    recompute = state.query.recompute
    d128_panel = None
    if width == 128 and recompute and batch == 1 and heads == 6 * kv_heads and _cp_sm90_d128.native_available(ops):
        d128_panel = _d128_panel_plan(nq, k_end, causal)
    d256_panel = None
    if width == 256 and recompute:
        from . import _cp_sm90_d256

        d256_panel = _cp_sm90_d256.panel_plan(ops, q, k, state.query.codes.shape[1], wire[0].shape[2],
                                             q_start, causal, _workspace_cap)
    if d256_panel is not None:
        per_head, cap, kt = 1, _cp_sm90_d256.PANEL_HEADS, None
    elif d128_panel is not None:
        per_head, cap = 1, d128_panel[0]
        kt = k.view(torch.uint8).permute(0, 2, 3, 1).contiguous().view(torch.float8_e4m3fn)
    elif recompute:
        from delta_matching.hopper_recompute import recompute_dq

        if not hasattr(ops, "bwd_fp8_kv_psi"):
            raise RuntimeError("Hopper recompute requires the Delta-Matching extension with bwd_fp8_kv_psi")
        # A scalar per tile preserves the native pass-1 scale realization.
        per_head = (nq // 64) * (k_end // (128 if width == 128 else 64)) * 4
        cap = max(per_head, 64 << 20)
        kt = None
    else:
        per_head = ops.bwd_ws_bytes(1, 1, nq, k_end, width)
        cap = _workspace_cap()
        # The materialized dQ path reads a plain transpose, not pi order.
        kt = k.view(torch.uint8).permute(0, 2, 3, 1).contiguous().view(torch.float8_e4m3fn)
    chunks = tuple(_chunks(batch, heads, kv_heads, per_head, cap))
    qt = None if state.query_twin is None else state.query_twin[..., q_start:]
    dot = None if state.dout_twin is None else state.dout_twin[..., q_start:]
    scale = width ** -0.5

    def launch(do, q, k, v, lse, delta, kt, qt, dot, qs, ks, vs, dos):
        if d128_panel is not None:
            return _cp_sm90_d128.backward(do, q, k, v, lse, delta, kt, qt, dot, qs, ks, vs, dos,
                                         scale, causal, *d128_panel[1:])
        if qt is None:
            qt, dot = _query_twin(q), _query_twin(do)
        if d256_panel is not None:
            operator, panels = d256_panel
            return operator(do, q, k, v, lse, delta, qt, dot, qs, ks, vs, dos, scale, causal, *panels)
        if not recompute:
            return ops.bwd_fp8_t(do, q, k, v, lse, delta, kt, qt, dot, qs, ks, vs, dos, scale, causal)
        dk, dv, psi = ops.bwd_fp8_kv_psi(do, q, k, v, lse, delta, qt, dot, qs, ks, vs, dos, scale, causal)
        dq = recompute_dq(do, q, k, v, lse, delta, qs, ks, vs, dos, psi, causal)
        return dq, dk, dv

    ratio = heads // kv_heads

    def reduce_heads(tensor):
        # Match the Hopper operator's BF16 head-group reduction before the FP32 CP ring.
        if ratio == 1:
            return tensor
        return tensor.transpose(1, 2).unflatten(1, (-1, ratio)).sum(2).transpose(1, 2)

    if len(chunks) == 1:
        dq, dk, dv = launch(do, q, k, v, lse, delta.contiguous(), kt, qt, dot, qs, ks, vs, dos)
        if dq_sink is not None:
            _add_query_gradient(dq_sink, slice(None), slice(None), dq)
            dq = None
        return dq, reduce_heads(dk), reduce_heads(dv)

    dq = q.new_empty(q.shape, dtype=torch.bfloat16) if dq_sink is None else None
    dk = q.new_empty((batch, k_end, kv_heads, width), dtype=torch.bfloat16)
    dv = torch.empty_like(dk)
    for b, h, kv in chunks:
        dq_part, dk_part, dv_part = launch(
            do[b, :, h], q[b, :, h], k[b, :, kv], v[b, :, kv], lse[b, h].contiguous(), delta[b, h].contiguous(),
            kt[b, kv] if kt is not None else None, qt[b, h] if qt is not None else None,
            dot[b, h] if dot is not None else None, qs[b, h].contiguous(),
            ks[b, kv].contiguous(), vs[b, kv].contiguous(), dos[b, h].contiguous(),
        )
        if dq_sink is None:
            dq[b, :, h].copy_(dq_part)
        else:
            _add_query_gradient(dq_sink, b, h, dq_part)
        del dq_part
        if h.start == kv.start * ratio and h.stop == kv.stop * ratio:
            dk[b, :, kv].copy_(reduce_heads(dk_part))
            dv[b, :, kv].copy_(reduce_heads(dv_part))
        else:
            # A workspace slice cuts through one GQA group. Retain that
            # group's leaves until the original head-axis sum can run once.
            first = kv.start * ratio
            if h.start == first:
                partial_dk = q.new_empty((1, k_end, ratio, width), dtype=torch.bfloat16)
                partial_dv = torch.empty_like(partial_dk)
            local = slice(h.start - first, h.stop - first)
            partial_dk[:, :, local].copy_(dk_part)
            partial_dv[:, :, local].copy_(dv_part)
            if h.stop == kv.stop * ratio:
                dk[b, :, kv].copy_(reduce_heads(partial_dk))
                dv[b, :, kv].copy_(reduce_heads(partial_dv))
                del partial_dk, partial_dv
        del dk_part, dv_part
    return dq, dk, dv
