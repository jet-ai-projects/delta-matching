"""Blackwell MXFP8 attention steps for the Pithtrain zigzag ring."""

from dataclasses import dataclass

import torch
import torch.distributed as dist


TILE = 128
SCALE_BLOCK = 32
HEAD_DIM = 256
SOFTMAX_SCALE = HEAD_DIM ** -0.5
SUPPORTED_HEAD_DIMS = (128, 256)


@dataclass
class Query:
    codes: torch.Tensor
    scales: torch.Tensor
    rectangular: bool = False
    rectangular_backward: bool = False
    recompute: bool = False


@dataclass
class BackwardQuery:
    query: Query
    dout: torch.Tensor
    dout_scales: torch.Tensor


def prepare(q, k, v, scale, group=None, *, rectangular=False, packed=False,
            rectangular_backward=False, recompute=False):
    """Quantize Q/K/V once. Every K shard uses the same global K center."""
    if any(x.ndim != 4 or x.dtype != torch.bfloat16 for x in (q, k, v)):
        raise ValueError("SM100 Delta-Matching requires BF16 BSHD inputs")
    head_dim = q.shape[-1]
    if head_dim not in SUPPORTED_HEAD_DIMS or k.shape[-1] != head_dim or k.shape != v.shape:
        raise ValueError("SM100 ring Delta-Matching requires equal Q/K/V head dimensions of 128 or 256")
    if recompute and head_dim != HEAD_DIM:
        raise ValueError("Explicit workspace selection requires head dimension 256")
    if q.shape[:2] != k.shape[:2] or q.shape[2] % k.shape[2] != 0:
        raise ValueError("SM100 ring Delta-Matching requires equal local Q/K/V lengths and valid GQA")
    if q.shape[1] % (2 * TILE) or scale != head_dim ** -0.5:
        raise ValueError("SM100 ring Delta-Matching requires 128-token alignment per half and scale head_dim**-0.5")
    if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (10, 0):
        raise RuntimeError("This MXFP8 backend requires a Blackwell SM100 GPU")

    from delta_matching.sm100.quant import kmean_fast, quant_qkv

    q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
    mean = kmean_fast(k)
    if group is not None and dist.get_world_size(group) > 1:
        dist.all_reduce(mean, group=group)
        mean.div_(dist.get_world_size(group))
    q8, qs, k8, ks, v8, vs, kv_words, _ = quant_qkv(q, k, v, scale, mean)
    # NCCL sends the exact e4m3 bits and scale bytes as uint8. Packed mode
    # carries the native forward's scale words, one exponent byte per scale.
    payload = (k8, v8, kv_words) if packed else (k8, ks, v8, vs)
    return Query(q8, qs, rectangular, rectangular_backward, recompute), tuple(x.view(torch.uint8) for x in payload)


def prepare_backward(query, dout):
    from delta_matching.sm100.quant import quant_do_delta

    codes, scales, _ = quant_do_delta(dout.contiguous(), None)
    return BackwardQuery(query, codes, scales)


def _square_blocks(q_size, q_start, k_end, causal):
    """Partition the three Pithtrain block shapes into native square launches."""
    q_len = q_size - q_start
    if q_len == k_end:
        yield slice(q_start, q_size), slice(0, k_end)
    elif not causal and q_len == 2 * k_end:
        yield slice(q_start, q_start + k_end), slice(0, k_end)
        yield slice(q_start + k_end, q_size), slice(0, k_end)
    elif not causal and k_end == 2 * q_len:
        yield slice(q_start, q_size), slice(0, q_len)
        yield slice(q_start, q_size), slice(q_len, k_end)
    else:
        raise ValueError(f"Unsupported Delta-Matching ring block ({q_len} query, {k_end} key, {causal=})")


def _operands(query, kv, q_range, k_range):
    q_scales = slice(q_range.start // SCALE_BLOCK, q_range.stop // SCALE_BLOCK)
    if len(kv) == 3:
        k8, v8, words = kv
        scale_words = slice(k_range.start // 64, k_range.stop // 64)
        ks = words.view(torch.int32)[..., scale_words].contiguous()
        vs = None
    else:
        k8, ks, v8, vs = kv
        k_scales = slice(k_range.start // SCALE_BLOCK, k_range.stop // SCALE_BLOCK)
        ks = ks.view(torch.float32)[..., k_scales].contiguous()
        vs = vs.view(torch.float32)[..., k_scales].contiguous()
    return q_scales, (
        query.codes[:, q_range].contiguous(),
        query.scales[..., q_scales].contiguous(),
        k8[:, k_range].view(torch.float8_e4m3fn).contiguous(),
        ks,
        v8[:, k_range].view(torch.float8_e4m3fn).contiguous(),
        vs,
    )


def _blocks(query, kv, q_start, k_end, causal, rectangular=False):
    q_size = query.codes.shape[1]
    spans = (
        ((slice(q_start, q_size), slice(0, k_end)),)
        if rectangular else _square_blocks(q_size, q_start, k_end, causal)
    )
    for q_range, k_range in spans:
        q_scales, qkv = _operands(query, kv, q_range, k_range)
        yield q_range, q_scales, qkv


def forward_step(query, kv, q_start, k_end, causal):
    if query.codes.shape[-1] == HEAD_DIM:
        from delta_matching.sm100.fwd_hd256 import dm_fwd_hd256_mx

        def launch(q8, qs, k8, ks, v8, vs):
            return dm_fwd_hd256_mx(q8, qs, k8, ks, v8, causal, vs=vs)
    else:
        from delta_matching.sm100.fwd import dm_fwd

        def launch(*args):
            return dm_fwd(*args, causal)

    results = [
        launch(*operands)
        for _, _, operands in _blocks(
            query, kv, q_start, k_end, causal, rectangular=query.rectangular,
        )
    ]
    if len(results) == 1:
        return results[0]

    (out0, lse0), (out1, lse1) = results
    if query.codes.shape[1] - q_start > k_end:
        return torch.cat((out0, out1), dim=1), torch.cat((lse0, lse1), dim=2)

    weight1 = (lse1 - lse0).sigmoid().transpose(1, 2).unsqueeze(-1)
    return torch.lerp(out0.float(), out1.float(), weight1), torch.logaddexp(lse0, lse1)


def _backward_blocks(state, kv, q_start, k_end, causal, lse, rectangular=False):
    if len(kv) == 3:
        from ._cp_scales import unpack_kv_scales

        k8, v8, words = kv
        ks, vs = unpack_kv_scales(words.view(torch.int32))
        kv = k8, ks.view(torch.uint8), v8, vs.view(torch.uint8)
    for q_range, q_scales, qkv in _blocks(state.query, kv, q_start, k_end, causal, rectangular):
        local_rows = slice(q_range.start - q_start, q_range.stop - q_start)
        yield local_rows, (
            *qkv,
            state.dout[:, q_range].contiguous(),
            state.dout_scales[..., q_scales].contiguous(),
            lse[..., local_rows].contiguous(),
        )


def _merge_rows(results, split_queries):
    if len(results) == 1:
        return results[0]
    (num0, den0), (num1, den1) = results
    if split_queries:
        return torch.cat((num0, num1), dim=2), torch.cat((den0, den1), dim=2)
    return num0 + num1, den0 + den1


def delta_step(state, kv, q_start, k_end, causal, lse):
    """Use the global forward LSE for every block's raw P/dP sums."""
    if state.query.codes.shape[-1] == HEAD_DIM:
        from delta_matching.sm100.pass0_hd256 import dm_delta_hd256 as launch
    else:
        from delta_matching.sm100.pass0 import dm_delta as launch

    results = [
        launch(*inputs, causal, return_parts=True)
        for _, inputs in _backward_blocks(
            state, kv, q_start, k_end, causal, lse, rectangular=state.query.rectangular,
        )
    ]
    return _merge_rows(results, lse.shape[-1] > k_end)


def backward_step(state, kv, q_start, k_end, causal, lse, delta, *, defer_dq=False):
    rectangular = False
    if state.query.codes.shape[-1] == HEAD_DIM:
        from delta_matching.sm100.attention_bwd_hd256_sm100 import attention_bwd_hd256, workspace_limit_bytes

        rectangular = (
            state.query.rectangular_backward and not causal and lse.shape[-1] != k_end
            and (state.query.recompute or workspace_limit_bytes() == 0)
        )

        def launch(inputs, correction):
            if state.query.recompute:
                return attention_bwd_hd256(*inputs, correction, causal, defer_dq=defer_dq, recompute=True)
            if defer_dq:
                return attention_bwd_hd256(*inputs, correction, causal, defer_dq=True)
            return attention_bwd_hd256(*inputs, correction, causal)
    else:
        if defer_dq:
            raise ValueError("Deferred dQ is only supported for head dimension 256")
        from delta_matching.sm100.bwd import dm_bwd_main

        rectangular = state.query.rectangular_backward and not causal and lse.shape[-1] != k_end

        def launch(inputs, correction):
            return dm_bwd_main(*inputs, correction, causal, 128 ** -0.5, deterministic=True)

    if defer_dq and not (causal or rectangular or lse.shape[-1] == k_end):
        raise ValueError("Deferred dQ requires a single native launch per ring block")
    results = [
        launch(inputs, delta[..., rows].contiguous())
        for rows, inputs in _backward_blocks(
            state, kv, q_start, k_end, causal, lse, rectangular=rectangular,
        )
    ]
    if len(results) == 1:
        return results[0]

    (dq0, dk0, dv0), (dq1, dk1, dv1) = results
    if lse.shape[-1] > k_end:
        return torch.cat((dq0, dq1), dim=1), dk0.float() + dk1, dv0.float() + dv1
    return dq0.float() + dq1, torch.cat((dk0, dk1), dim=1), torch.cat((dv0, dv1), dim=1)
