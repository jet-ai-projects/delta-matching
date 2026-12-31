# Delta-Matching on Blackwell (sm100)

CuTe DSL kernels for B200 / GB200 (sm_100a), forked from FlashAttention-4's sm100 kernels, with the sm100-mx numerics
(`delta_matching/reference.py`, presets `sm100-mx` for head_dim 128 and `sm100-mx-d256` for head_dim 256): Q / K / V / dO
as e4m3 codes with a power-of-2 scale per 32 tokens, P and dS as MXFP8 (e4m3 + UE8M0 block scales), block-scaled tcgen05
MMAs. Pure Python + CuTe DSL: nothing to build, kernels are JIT-compiled on first use into the CuTe DSL cache.

```python
from delta_matching.sm100.attention import dm_attn_func
o = dm_attn_func(q, k, v, causal=True, mode="matched")   # q (B, N, H, D) bf16, k / v (B, N, Hk, D); D = 128 or 256
o.backward(do)
```
N must be a multiple of 128 and H a multiple of Hk; the softmax scale is D**-0.5. The backward is deterministic by
default (head_dim 128: `deterministic=False` or `DM_DETERMINISTIC=0` selects the unordered accumulation; it is not the
validated mode). head_dim 256 backward settings: `DM_BWD_WS_LIMIT_GB` (dS workspace limit, default 8), `DM_BWD_HEAD_GROUPS`
(default `auto`).

Requirements (as tested): CUDA 13.0, torch 2.14 (cu130), nvidia-cutlass-dsl 4.8.1, apache-tvm-ffi, torch-c-dlpack-ext,
installed by the `sm100` extra: `DM_BUILD_SM100_ONLY=1 pip install --no-build-isolation ".[sm100]"`.
FlashAttention-4's CuTe DSL package is carried in-tree as `delta_matching._fa4` (Dao-AILab/flash-attention at b2edfab9:
53 files copied with only the module prefixes in their import statements changed, and `testing.py` reduced to the two
functions used; see `delta_matching/_fa4/UPSTREAM.md`), and the eleven modules of quack-kernels 0.6.5 that it and this
package use as `delta_matching._quack` (see `delta_matching/_quack/UPSTREAM.md`), so neither flash-attention nor
quack-kernels is installed. An installed FlashAttention-4 or quack is neither needed nor imported. If the application
imports quack in the same process, the two copies share quack's CuTe DSL patches, each applied once by whichever copy is
imported first: the patch modules of quack 0.6.2 to 0.6.5 are byte-identical to the carried ones, so the order does not
matter for them; with any other quack, import delta-matching's Blackwell modules first. The TVM-FFI argument converter
is wrapped by both copies with the same result, and with `CUTE_DSL_PTXAS_PATH` set both install their loader hook. The
carried copy keeps FA4's logger name `flash_attn`, its `FLASH_ATTENTION_*` and `FA_LOG_LEVEL` variables and its default
cache directory, so those are shared with an installed copy in the same process, while classes, kernels and cache
entries are separate. The kernels use FA4's host plumbing; the carried FA4 is not modified (the backward host code is
source-patched at first use and checked against a pinned digest there, before any kernel is compiled).

Compile cache: set `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1` and `FLASH_ATTENTION_CUTE_DSL_CACHE_DIR`. This package's
own kernels are cached there under `dm_sm100/<fingerprint>/`, keyed on the carried FA4 and quack sources, every file of
this package and the compile-time env knobs. The stock FA4 kernels it launches (the backward postprocess, the
sparse-MLA forward) stay in FA4's own cache, which FA4 keys on the sources in `delta_matching/_fa4` only (as it did
before, with the installed quack): clear the cache directory when only `delta_matching/_quack` changes.

Tests: `pytest tests/test_sm100.py tests/test_sm100_hd256.py` (Blackwell GPU; the pure-torch emulation of the numerics is
`delta_matching/reference.py`).
