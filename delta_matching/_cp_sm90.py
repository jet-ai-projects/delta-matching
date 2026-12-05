"""Hopper E4M3 blocks for the causal zigzag Delta-Matching ring."""

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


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
    query_twin: torch.Tensor
    dout_twin: torch.Tensor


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


def prepare_backward(query, dout):
    from delta_matching.core import blocks
    from delta_matching.producers import doq_m17
    from delta_matching.twins import twin_pi

    batch, _, heads, width = query.codes.shape
    with torch.cuda.device(dout.device):
        d8, ds, _, dt = doq_m17(dout.contiguous(), None, heads, blocks(width)[0],
                               want_delta=False, want_twin=True)
        qt = twin_pi(query.codes.transpose(1, 2).flatten(0, 1).contiguous())
    return BackwardQuery(query, _bhsd(d8, batch, heads).transpose(1, 2), _bhsd(ds, batch, heads),
                         _bhsd(qt, batch, heads), _bhsd(dt, batch, heads))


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
    return _ops().fwd_fp8(*operands, query.codes.shape[-1] ** -0.5, causal)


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
        # The D256 native prepass reuses this scratch for consecutive Q-row
        # slabs while retaining absolute tile masks and reduction order.
        return ops.delta_fp8_parts(do, q, k, v, lse, qs, ks, vs, dos, causal, (192 if width == 256 else 64) << 20)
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


def backward_step(state, wire, q_start, k_end, causal, lse, delta):
    do, q, k, v, lse, qs, ks, vs, dos = _backward_operands(state, wire, q_start, k_end, causal, lse)
    batch, nq, heads, width = q.shape
    kv_heads = k.shape[2]
    ops = _ops()
    recompute = state.query.recompute
    if recompute:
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
    qt, dot = state.query_twin[..., q_start:], state.dout_twin[..., q_start:]
    scale = width ** -0.5

    def launch(do, q, k, v, lse, delta, kt, qt, dot, qs, ks, vs, dos):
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
        return dq, reduce_heads(dk), reduce_heads(dv)

    dq = q.new_empty(q.shape, dtype=torch.bfloat16)
    dk = q.new_empty((batch, k_end, kv_heads, width), dtype=torch.bfloat16)
    dv = torch.empty_like(dk)
    for b, h, kv in chunks:
        dq_part, dk_part, dv_part = launch(
            do[b, :, h], q[b, :, h], k[b, :, kv], v[b, :, kv], lse[b, h].contiguous(), delta[b, h].contiguous(),
            kt[b, kv] if kt is not None else None, qt[b, h], dot[b, h], qs[b, h].contiguous(),
            ks[b, kv].contiguous(), vs[b, kv].contiguous(), dos[b, h].contiguous(),
        )
        dq[b, :, h].copy_(dq_part)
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
