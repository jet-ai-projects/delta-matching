# delta_matching._quack: the parts of quack that delta_matching uses, carried in-tree

- Upstream: quack-kernels 0.6.5 (PyPI wheel `quack_kernels-0.6.5-py3-none-any.whl`, sha256 `df1ddd31366c82eb9692fe087c671209189dcbde53c909c81a865d4ee66b158d`),
  Apache License 2.0 (`LICENSE` beside this file).
- Carried: the 11 modules that the carried FlashAttention-4 files and delta_matching import, directly
  or through each other: `compile_utils.py`, `copy_utils.py`, `cute_dsl_utils.py`, `dsl/cute_dsl_ptxas.py`, `dsl/cute_tensor.py`, `dsl/cute_tensor_indexing.py`, `dsl/mixed_constexpr_if.py`, `layout_utils.py`, `rounding.py`, `sm90_utils.py`, `utils.py`.
- The transformation: in import statements the module prefix `quack` becomes `delta_matching._quack` (4
  statements, in `copy_utils.py`, `sm90_utils.py`); nothing else in the code changes.
  These changed files carry, appended to the comment on their first line (no line added), the notice:
  "Changed for delta-matching: its import statements name delta_matching._quack instead of quack." (Apache License 2.0, section 4(b)); the other modules are verbatim. Docstrings
  and comments that name `quack.*` modules and the `_quack_*` marker attributes that the three DSL patches set
  on CuTe classes are kept as they are, so in a process that also imports the real quack each of these patches
  is applied once, by the copy imported first; the TVM-FFI argument converter is wrapped by both copies, and
  with `CUTE_DSL_PTXAS_PATH` set both install their loader hook.
- Generated, not copied: `__init__.py` is lines 3 to 13 of `quack/__init__.py` (import `quack.dsl`, then the
  `CUTE_DSL_PTXAS_PATH` branch) and `dsl/__init__.py` is lines 5 to 7 of `quack/dsl/__init__.py` (the three
  DSL patch modules) below that file's line 1, its copyright line, which is kept. Each has a two-line header
  that says so, and the prefix in its import statements is rewritten the same way; nothing else is in them:
  quack's own operators (rmsnorm, softmax, cross-entropy, `torch_library_op`, `cute_op`) are not carried and
  no torch operator is registered.
- Digests: `../_fa4/MANIFEST.json`.
