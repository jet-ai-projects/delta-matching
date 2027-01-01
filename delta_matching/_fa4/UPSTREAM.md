# delta_matching._fa4: FlashAttention-4's CuTe package, carried in-tree

- Upstream: https://github.com/Dao-AILab/flash-attention, commit `b2edfab9f8fa81205884cdc9c0b8859cd32934d3`, directory `flash_attn/cute/`
  (the `flash-attn-4` distribution, BSD 3-Clause License; see `LICENSE` and `AUTHORS` beside this file).
- Carried: the whole import closure of delta_matching's imports, 54 Python files:
  53 copied and 1 reduced (`testing.py`), plus `LICENSE` and `AUTHORS`. Not carried:
  `autotune.py`, `bench_utils.py`, `benchmark.py`, `benchmark_flash_attention_fp8.py`, `compute_block_sparsity.py`, `sm90_config_search.py`.
- The one transformation: in import statements, the module prefixes `flash_attn.cute` -> `delta_matching._fa4`; `quack` -> `delta_matching._quack`. It changes 285 lines
  (285 import statements) in 37 of the 53 files and adds or removes no line: the line
  numbers of all functions and the text of all DSL-decorated functions are kept. Two undecorated host functions
  change text, in one import line each: `_flash_attn_fwd` (`interface.py:1303`, the function
  `sm100/fa4_dispatch.py` rebinds) and `__getattr__` (`flash_fwd.py:1247`). Comments, strings, the logger name
  `flash_attn`, environment variable names (`FLASH_ATTENTION_*`, `FA_LOG_LEVEL`) and cache directory conventions
  are unchanged.
- One reduction: `testing.py` keeps only `maybe_fake_tensor_mode` and `is_fake_mode`, byte-identical, with the
  imports they need, so that `einops` is not required.
- Derived files: the 5 sparse-MLA kernel sources in `delta_matching/_mla_kernels/` are FA4's
  `flash_bwd_mla_sm100.py` / `flash_bwd_mla_dq_dqv_sm100_h64.py` with the patches in `tools/mla_patches/`
  applied, each result equal to the digest pinned before they were carried, then given the same rewrite. They
  are loaded under the module names `_delta_matching_mla_*`, as before.
- quack, which these files import, is carried in `delta_matching/_quack/` (see `_quack/UPSTREAM.md`).
- `MANIFEST.json` lists, per file, the SHA-256 upstream and in-tree (for the derived files also the patched
  digest), for `_fa4/`, `_mla_kernels/` and `_quack/`.

Re-derive with `python tools/vendor_fa4.py --fa-src <flash-attention checkout at the commit> --quack-src
<unpacked quack-kernels wheel>`; check with `python tools/vendor_fa4.py --check` (no checkout needed) or
`--check --fa-src <checkout> --quack-src <dir>`.
