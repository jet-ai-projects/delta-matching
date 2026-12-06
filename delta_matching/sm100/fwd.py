"""Host entry of the sm100-mx forward: reuses FA4's _flash_attn_fwd plumbing with DMForwardSm100 swapped in.

Compile cache: persistent (FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 + FLASH_ATTENTION_CUTE_DSL_CACHE_DIR) under a
fingerprint of FA4's sources AND this package's kernel sources, so AOT compiles (aot.py, fake tensors, no GPU) are
reused by GPU runs.  The compile key does not depend on B / N, only on (causal, GQA ratio, config).
"""
import dataclasses
import os
import threading

import torch
import flash_attn.cute.interface as fi
from flash_attn.cute import cache_utils, config as fa_config

from .dm_fwd_sm100 import DMForwardSm100
from . import launch_cache_sm100
from .compile_cache_sm100 import compile_env, fingerprint
from delta_matching.sm100.attention_math_sm100 import ex2_poly6_2
_env = launch_cache_sm100.env

_LOCK = threading.Lock()
# ex2_emu_freq=0: every forward exp on MUFU ex2.approx (no FA4 deg-3 FMA polynomial). Accuracy rule (no accuracy
# trade-offs): vs FA4's causal fp8 emulation (deg-3 on 25% of exps) all-MUFU has 100-1000x fewer P codes differing from
# RN_e4m3(exact 2^x), ~9x (up to 46x) lower LSE error and no worse O.
# DM_FWD_OPTS=ex2_emu_freq=N re-enables the emulation for experiments only.
FORCE = dict(use_2cta_instrs=False, pack_gqa=False, use_s_ping_pong=False, num_splits=1, ex2_emu_freq=0)


_CACHES = {}


class _DMForwardWithMaxLogit(DMForwardSm100):
    dm_return_max_logit = True


def _cache(return_max_logit=False):
    """Keep the auxiliary-output kernel ABI separate from ordinary forward."""
    opts = _env("DM_FWD_OPTS", "")
    mk = (opts, compile_env(), return_max_logit)
    if mk not in _CACHES:
        if cache_utils.CUTE_DSL_CACHE_ENABLED:
            name = "fwd_max_logit" if return_max_logit else "fwd"
            _CACHES[mk] = cache_utils.JITPersistentCache(
                cache_utils.get_cache_path() / "dm_sm100" / fingerprint(opts) / name
            )
        else:
            _CACHES[mk] = cache_utils.JITCache()
    return _CACHES[mk]


_SEL_MEMO = {}   # host-overhead cut: memoized config selection (pure function of FA4's inputs + our overrides)


def _select(orig_select, over, *, return_max_logit=False):
    ok = tuple(sorted((k, repr(v)) for k, v in over.items()))

    def select(inputs):
        try:
            mk = (inputs, ok, return_max_logit)
            hit = _SEL_MEMO.get(mk)
        except TypeError:
            mk, hit = None, None
        if hit is not None:
            return hit
        cfg = _select_impl(inputs)
        if mk is not None:
            _SEL_MEMO[mk] = cfg
        return cfg

    def _select_impl(inputs):
        cfg = orig_select(inputs)
        cfg = dataclasses.replace(cfg, **{k: v for k, v in over.items() if hasattr(cfg, k) and k != "kv_stage"})
        if return_max_logit and cfg.use_swapab:
            raise ValueError("return_max_logit does not support the SwapAB backend")
        overlap, kv_stage = fa_config.select_sm100_smem_layout(
            inputs, tile_m=cfg.tile_m, tile_n=cfg.tile_n, q_stage=cfg.q_stage, num_splits=cfg.num_splits,
            use_2cta_instrs=cfg.use_2cta_instrs, is_static_persistent=cfg.is_static_persistent,
            use_clc_scheduler=cfg.use_clc_scheduler)
        if "kv_stage" in over:
            kv_stage = min(kv_stage, over["kv_stage"])
        cfg = dataclasses.replace(cfg, overlap_sO_sQ=overlap, kv_stage=kv_stage)
        if "reg_sm" in over:     # setmaxnreg split: 2*softmax + correction + other = 512
            sm_, co_ = over["reg_sm"], over["reg_corr"]
            cfg = dataclasses.replace(cfg, registers=type(cfg.registers)(softmax=sm_, correction=co_, other=512 - 2 * sm_ - co_))
        return cfg
    return select


def _ue8m0_words(s):
    """(B, H, NB) fp32 powers of 2 -> (B, H, NB/4) int32 of 4 packed UE8M0 bytes (block 4j+i in byte i)."""
    b = ((s.contiguous().view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    return b.view(*s.shape[:-1], s.shape[-1] // 4, 4).contiguous().view(torch.int32).squeeze(-1)


def pack_kv_scales(ks, vs):
    """(B, Hk, NB) K and V scales -> (B, Hk, 2 * NB/4) int32: [2t] = K bytes of n_block t, [2t+1] = V bytes (SFB word)."""
    return torch.stack([_ue8m0_words(ks), _ue8m0_words(vs)], dim=-1).flatten(-2).contiguous()


def dm_fwd(q8, qs, k8, ks, v8, vs, causal: bool, config_override: dict | None = None, *,
           return_max_logit: bool = False):
    """q8 (B,N,H,D) e4m3 (sm baked), k8/v8 (B,N,Hk,D) e4m3; qs (B,H,N/32), ks/vs (B,Hk,N/32) fp32 powers of 2.
    Returns O (B,N,H,D) bf16 and LSE (B,H,N) fp32 natural log.

    With return_max_logit, also return the unrounded maximum scaled score per
    query row in natural log units, as fp32 (B,H,N). Fully masked rows have a
    maximum of -inf. This option requires the nonempty dense D128 sliced Q2 path.
    """
    max_logit = None
    if return_max_logit:
        operands = (q8, k8, v8)
        if any(t.ndim != 4 or t.shape[-1] != 128 or t.numel() == 0 for t in operands):
            raise ValueError("return_max_logit requires nonempty dense D128 inputs")
        if (any(not t.is_cuda or t.device != q8.device or t.dtype != torch.float8_e4m3fn for t in operands)
                or fi._get_device_arch() // 10 not in (10, 11)):
            raise ValueError("return_max_logit requires E4M3 inputs on the same SM100/SM110 device")
        batch, rows, heads, _ = q8.shape
        max_logit = torch.empty((batch, heads, rows), device=q8.device, dtype=torch.float32)
    over = dict(FORCE)
    if "2cta=1" in _env("DM_FWD_OPTS", ""):
        over.pop("use_2cta_instrs")          # let FA4's config pick 2-CTA (non-causal hd128)
    for kv in _env("DM_FWD_OPTS", "").split(","):     # config-level knobs, e.g. ex2_emu_freq=0,kv_stage=6
        if "=" in kv and kv.split("=")[0] in ("ex2_emu_freq", "ex2_emu_start_frg", "kv_stage", "q_stage", "reg_sm", "reg_corr"):
            over[kv.split("=")[0]] = int(kv.split("=")[1])
        if kv == "s_pp":        # FA4 S ping-pong (both softmax stages share one S slot, exp of tile t overlaps S MMA of t+1)
            over["use_s_ping_pong"] = True
    if config_override:
        over.update(config_override)
    if "kvpack=0" not in _env("DM_FWD_OPTS", ""):
        # ks may be passed pre-packed (int32, from pack_kv_scales; producer side) with vs=None
        qsc, ksc, vsc = qs.contiguous(), (ks if ks.dtype == torch.int32 else pack_kv_scales(ks, vs)), None
    else:
        qsc, ksc, vsc = qs.contiguous(), ks.contiguous(), vs.contiguous()
    if max_logit is not None:
        out, lse = _dm_fwd_slow(q8, k8, v8, qsc, ksc, vsc, causal, over, max_logit=max_logit)
        return out, lse, max_logit
    fopts = _env("DM_FWD_OPTS", "")
    return launch_cache_sm100.call("fwd", dict(q8=q8, k8=k8, v8=v8, qsc=qsc, ksc=ksc, vsc=vsc),
                         (bool(causal), fopts, repr(sorted(over.items())), compile_env()),
                         lambda: _dm_fwd_slow(q8, k8, v8, qsc, ksc, vsc, causal, over))


def _dm_fwd_slow(q8, k8, v8, qsc, ksc, vsc, causal, over, *, max_logit=None):
    ids = {id(qsc), id(ksc), id(vsc)} - {id(None)}

    def validate(t, name, *a, **k):
        if name.endswith("_descale"):
            return
        return orig[1](t, name, *a, **k)

    def tct(t, *a, **k):
        if id(t) in ids:          # scales are (B, H, NB) with NB unit-stride
            k["leading_dim"] = 2
        return orig[4](t, *a, **k)

    from flash_attn.cute import utils as _fu
    with _LOCK:
        orig = (fi.FlashAttentionForwardSm100, fi._validate_tensor, fi._flash_attn_fwd.compile_cache,
                fi.select_fwd_config, fi.to_cute_tensor)
        _emu0 = _fu.ex2_emulation_2
        return_max_logit = max_logit is not None
        if "poly6" in _env("DM_FWD_OPTS", "").split(","):
            # poly6: the FA4 ex2-emulation slots (ex2_emu_freq / ex2_emu_start_frg) use the degree-6 polynomial
            # (ex2_poly6_2: at least as accurate as ex2.approx.ftz on every element metric) - trace-time only
            _fu.ex2_emulation_2 = lambda x, y, **kw: ex2_poly6_2(x, y)
        fi.FlashAttentionForwardSm100 = _DMForwardWithMaxLogit if return_max_logit else DMForwardSm100
        fi._validate_tensor = validate
        fi._flash_attn_fwd.compile_cache = launch_cache_sm100.RecCache(_cache(return_max_logit))
        fi.select_fwd_config = _select(orig[3], over, return_max_logit=return_max_logit)
        fi.to_cute_tensor = tct
        try:
            out, lse, *_ = fi._flash_attn_fwd(
                q8, k8, v8, softmax_scale=1.0, causal=causal, return_lse=True,
                q_descale=qsc, k_descale=ksc, v_descale=vsc, pack_gqa=False,
                aux_tensors=[max_logit] if return_max_logit else None)
            ret = (out, lse)
        finally:
            _fu.ex2_emulation_2 = _emu0
            (fi.FlashAttentionForwardSm100, fi._validate_tensor, fi._flash_attn_fwd.compile_cache,
             fi.select_fwd_config, fi.to_cute_tensor) = orig
    return ret
