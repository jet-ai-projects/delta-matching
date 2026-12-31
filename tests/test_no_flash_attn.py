"""delta_matching needs no flash-attention and no quack: FlashAttention-4's CuTe package and the parts of quack it uses
are carried in-tree as delta_matching._fa4 and delta_matching._quack.

  test_no_flash_attn_or_quack_import_statements  static, runs everywhere: no import statement of the package names
      flash_attn or quack (this covers the imports inside functions, which importing a module does not execute).
  test_imports_without_flash_attn       in a fresh interpreter in which every import of flash_attn and every import of
      quack fails (both blocks are installed before any other import, so an import of the real quack fails whether or
      not it is installed), every module of delta_matching that used FlashAttention-4 or quack imports, the stored
      sparse-MLA kernel sources load under their module names, the sparse-MLA forward entry point passes its check of
      the in-tree copy, and an existing CPU-only fake-tensor compile path runs
      (test_sm100_hd128_rectangular.py::test_dq_tail_dispatch_uses_key_length); afterwards no module of flash_attn or
      of quack is loaded.  Skipped without the sm100 runtime.
  test_carried_copy_matches_manifest    tools/vendor_fa4.py --check (no upstream checkout needed) passes for the
      delta_matching package this interpreter imports.
"""
import ast
import importlib.util
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNTIME = ("cutlass", "tvm_ffi")   # import names of the sm100 extra that the carried code needs
OLD = ("flash_attn", "quack")       # the top-level packages that no import statement of the package may name

# every module of delta_matching that imported flash_attn.cute before it was carried in-tree, and the entry points
MODULES = (
    "delta_matching._fa4",
    "delta_matching._quack",
    "delta_matching._mla_fa4",
    "delta_matching._mla_grouped_kernels",
    "delta_matching._mla_sm100",
    "delta_matching.sm100.attention_bwd_dq_convert_hd128_sm100",
    "delta_matching.sm100.attention_bwd_hd256_sm100",
    "delta_matching.sm100.attention_math_sm100",
    "delta_matching.sm100.bwd",
    "delta_matching.sm100.bwd_hd256mx",
    "delta_matching.sm100.compile_cache_sm100",
    "delta_matching.sm100.dm_bwd_sm100",
    "delta_matching.sm100.dm_fwd_hd256_mx_sm100",
    "delta_matching.sm100.dm_fwd_sm100",
    "delta_matching.sm100.dm_pass0_hd256_sm100",
    "delta_matching.sm100.dm_pass0_sm100",
    "delta_matching.sm100.fa4_dispatch",
    "delta_matching.sm100.fwd",
    "delta_matching.sm100.fwd_hd256",
    "delta_matching.sm100.mma_sm100",
    "delta_matching.sm100.pass0",
    "delta_matching.sm100.pass0_hd256",
    "delta_matching.sm100.quant",
    "delta_matching.sm100.tcgen05_fence_sm100",
    "delta_matching.sm100.attention_hd128_sm100",
    "delta_matching.sm100.attention",
)

CHILD = """
import sys
sys.modules["flash_attn"] = None   # from here on, any import of flash_attn or flash_attn.cute raises,
sys.modules["quack"] = None        # and any import of quack or quack.* (quack-kernels), installed or not
import importlib
import os

package = {package!r}              # the package directory the outer interpreter imports
if os.path.dirname(package) not in [os.path.realpath(p or os.getcwd()) for p in sys.path]:
    sys.path.insert(0, os.path.dirname(package))   # the outer run found it through its own sys.path (python -m pytest)
import delta_matching
here = os.path.dirname(os.path.realpath(delta_matching.__file__))
assert here == package, (here, package)
for name in {modules!r}:
    importlib.import_module(name)
from delta_matching import _mla_fa4, _mla_grouped_kernels, _mla_sm100

loaded = [_mla_fa4._source_class(k)[0] for k in ("replay", "dq")]
loaded += [_mla_grouped_kernels._source_class(k)[0] for k in ("replay", "packed", "dq")]
names = [c.__module__ + "." + c.__qualname__ for c in loaded]
assert names == [
    "_delta_matching_mla_replay.FlashAttentionSparseMLABackwardSm100",
    "_delta_matching_mla_dq.dQdQvGemmKernelH64",
    "_delta_matching_mla_grouped_replay.FlashAttentionSparseMLABackwardSm100",
    "_delta_matching_mla_grouped_packed.FlashAttentionSparseMLABackwardSm100",
    "_delta_matching_mla_grouped_dq.dQdQvGemmKernelH64",
], names
_mla_sm100._forward_entrypoint()

import pytest


class Outcomes:                     # counted here, not read from the summary text (which options can change)
    passed, other = 0, []

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            self.passed += 1
        elif not report.passed:
            self.other.append((report.nodeid, report.when, report.outcome))


seen = Outcomes()
rc = pytest.main(["-q", "-p", "no:cacheprovider",
                  {test!r} + "::test_dq_tail_dispatch_uses_key_length"], plugins=[seen])
left = sorted(m for m, v in sys.modules.items() if v is not None and (m == "flash_attn" or m.startswith("flash_attn.")))
assert not left, left
left = sorted(m for m, v in sys.modules.items() if v is not None and (m == "quack" or m.startswith("quack.")))
assert not left, left
assert int(rc) == 0 and seen.passed >= 1 and not seen.other, (int(rc), seen.passed, seen.other)
"""


def _package():
    return os.path.realpath(importlib.util.find_spec("delta_matching").submodule_search_locations[0])


def test_no_flash_attn_or_quack_import_statements():
    bad = []
    for dp, _, fn in os.walk(_package()):
        for f in fn:
            if f.endswith(".py"):
                path = os.path.join(dp, f)
                with open(path, encoding="utf-8") as fh:
                    tree = ast.parse(fh.read(), path)
                for node in ast.walk(tree):
                    names = [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else \
                        [a.name for a in node.names] if isinstance(node, ast.Import) else []
                    bad += [f"{path}:{node.lineno}: {n}" for n in names if n.split(".")[0] in OLD]
    assert not bad, bad


def test_imports_without_flash_attn(tmp_path):
    missing = [m for m in RUNTIME if importlib.util.find_spec(m) is None]
    if missing:
        pytest.skip("needs the sm100 runtime (the `sm100` extra); not installed: " + ", ".join(missing))
    code = CHILD.format(modules=MODULES, package=_package(),
                        test=os.path.join(ROOT, "tests", "test_sm100_hd128_rectangular.py"))
    # a new interpreter in an empty directory, so that the block precedes every import; it must import the same
    # package directory as this interpreter, and the inner pytest run must not inherit options that change it
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=1200)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]


def test_carried_copy_matches_manifest():
    tool = os.path.join(ROOT, "tools", "vendor_fa4.py")
    if not os.path.isfile(tool):
        pytest.skip("tools/vendor_fa4.py not found (not a source checkout)")
    r = subprocess.run([sys.executable, tool, "--check", "--package", _package()], capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert ", 0 problems (without upstream)" in r.stdout, r.stdout
