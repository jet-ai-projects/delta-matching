"""Hopper dQ from regenerated dS tiles and the native KV pass's realized psi."""

import torch
import triton
import triton.language as tl


@triton.jit
def _div(a, b):
    return tl.inline_asm_elementwise(
        "div.approx.ftz.f32 $0, $1, $2;", "=f,f,f", (a, b), dtype=tl.float32,
        is_pure=True, pack=1,
    )


@triton.jit
def _dq_from_psi(Q, K, V, DO, QS, KS, VS, DOS, LSE, DELTA, PSI, DQ,
                 QSB: tl.constexpr, QSS: tl.constexpr, QSH: tl.constexpr,
                 KSB: tl.constexpr, KSS: tl.constexpr, KSH: tl.constexpr,
                 VSB: tl.constexpr, VSS: tl.constexpr, VSH: tl.constexpr,
                 OSB: tl.constexpr, OSS: tl.constexpr, OSH: tl.constexpr,
                 NQ: tl.constexpr, NK: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr,
                 D: tl.constexpr, BN: tl.constexpr, CAUSAL: tl.constexpr):
    BM: tl.constexpr = 64
    Q_SCALE: tl.constexpr = 128 if D == 128 else 64
    KV_SCALE: tl.constexpr = 64 if D == 128 else 32
    LOG2E: tl.constexpr = 1.4426950408889634
    K_TILES: tl.constexpr = NK // BN
    PROMOTE: tl.constexpr = 512 // BN

    block, bh = tl.program_id(0), tl.program_id(1)
    batch, head = (bh // HQ).to(tl.int64), (bh % HQ).to(tl.int64)
    kv_head = head // (HQ // HK)
    m0 = block * BM
    m = m0 + tl.arange(0, BM)
    d = tl.arange(0, D)
    j = tl.arange(0, BN)
    q = tl.load(Q + batch * QSB + head * QSH + m[:, None] * QSS + d[None, :])
    dout = tl.load(DO + batch * OSB + head * OSH + m[:, None] * OSS + d[None, :])
    q_scale = tl.load(QS + bh * (NQ // Q_SCALE) + m0 // Q_SCALE)
    do_scale = tl.load(DOS + bh * (NQ // Q_SCALE) + m0 // Q_SCALE)
    row_lse = tl.load(LSE + bh * NQ + m)
    row_delta = tl.load(DELTA + bh * NQ + m)
    l2 = row_lse * LOG2E
    l2_shifted = tl.fma(row_lse, LOG2E, -8.0)
    psi_base = PSI + (bh.to(tl.int64) * (NQ // BM) + block) * K_TILES
    kv_scale_base = (batch * HK + kv_head) * (NK // KV_SCALE)
    end = tl.minimum(K_TILES, tl.cdiv(m0 + BM, BN)) if CAUSAL else K_TILES

    # Use the existing fixed 512-key promotion boundaries and row-global
    # dominance skip. No E4M3 dS tile is written to global memory.
    window = tl.full((BM, D), 0, tl.float32)
    dq = tl.full((BM, D), 0, tl.float32)
    basis = tl.full((), 0, tl.float32)
    limit = tl.full((), 0, tl.float32)
    for tile in range(end):
        psi = tl.load(psi_base + tile)
        if psi != 0.0 and psi >= limit * 1.0e-8:
            n = tile * BN + j
            k = tl.load(K + batch * KSB + kv_head * KSH + n[:, None] * KSS + d[None, :])
            v = tl.load(V + batch * VSB + kv_head * VSH + n[:, None] * VSS + d[None, :])
            k_scale = tl.load(KS + kv_scale_base + n // KV_SCALE)
            v_scale = tl.load(VS + kv_scale_base + n // KV_SCALE)
            if D == 128:
                scores = tl.dot(k, tl.trans(q), max_num_imprecise_acc=D).T
                dp = tl.dot(v, tl.trans(dout), max_num_imprecise_acc=D).T
            else:
                scores = tl.dot(q, tl.trans(k), max_num_imprecise_acc=D)
                dp = tl.dot(dout, tl.trans(v), max_num_imprecise_acc=D)
            descale = (q_scale * k_scale) * LOG2E
            if D == 128:
                # The native D128 pass uses the shifted FMA on unmasked
                # 64-key halves and the clamped expression at the diagonal.
                masked_half = ((n // 64 + 1) * 64 > m0) if CAUSAL else tl.full((BN,), False, tl.int1)
                lse_term = tl.where(masked_half[None, :], l2[:, None], l2_shifted[:, None])
                floor = tl.full((), 1.1754943508222875e-38, tl.float32)
                descale = tl.where(masked_half, tl.maximum(descale, floor), descale)
                arg = tl.fma(scores, descale[None, :], -lse_term)
                arg = tl.where(masked_half[None, :], tl.minimum(arg + 8.0, 12.0), arg)
            else:
                arg = tl.minimum(tl.fma(scores, descale[None, :], -l2[:, None]) + 8.0, 12.0)
            if CAUSAL:
                arg = tl.where(n[None, :] <= m[:, None], arg, -float("inf"))
            phat = tl.exp2(arg)
            dp_scale = (do_scale * v_scale) * k_scale
            delta_scaled = row_delta[:, None] * k_scale[None, :]
            ds = phat * tl.fma(dp, dp_scale[None, :], -delta_scaled)
            ds8 = tl.clamp(ds * _div(1.0, psi), -448.0, 448.0).to(tl.float8e4nv)
            if basis == 0.0:
                window = tl.dot(ds8, k, max_num_imprecise_acc=BN)
            else:
                ratio = tl.clamp(_div(basis, psi), 1.0e-8, 1.0e8)
                window = tl.dot(ds8, k, window * ratio, max_num_imprecise_acc=BN)
            basis = psi
            limit = tl.maximum(limit, psi)
        if ((tile + 1) % PROMOTE == 0 or tile + 1 == end) and basis != 0.0:
            dq = tl.fma(window, basis, dq)
            basis = 0.0
    result = dq * (D ** -0.5 / 256.0)
    tl.store(DQ + ((batch * NQ + m[:, None]) * HQ + head) * D + d[None, :], result)


def recompute_dq(do, q, k, v, lse, delta, qs, ks, vs, dos, psi, causal):
    batch, tokens, heads, width = q.shape
    k_len, kv_heads = k.shape[1:3]
    block_n = 128 if width == 128 else 64
    if psi.shape != (batch * heads, tokens // 64, k_len // block_n, 1):
        raise ValueError("The native Hopper dQ recompute expects one psi for each dS tile")
    dq = torch.empty(q.shape, device=q.device, dtype=torch.bfloat16)
    _dq_from_psi[(tokens // 64, batch * heads)](
        q, k, v, do, qs, ks, vs, dos, lse, delta, psi, dq,
        *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *do.stride()[:3],
        tokens, k_len, heads, kv_heads, width, block_n, causal,
        num_warps=8 if causal else 4, num_stages=1, enable_fp_fusion=False,
    )
    return dq
