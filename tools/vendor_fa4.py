#!/usr/bin/env python3
"""Carry FlashAttention-4's CuTe package in-tree as delta_matching._fa4, or check the in-tree copy.

delta_matching's Blackwell kernels are built on FlashAttention-4 (FA4), the CuTe DSL package flash_attn/cute of
Dao-AILab/flash-attention.  This tool copies the files of that package which delta_matching's imports reach (the whole
import closure, 54 of its 60 files) from an upstream checkout at the pinned commit into delta_matching/_fa4/, with
exactly one mechanical change: in import statements the module prefix `flash_attn.cute` becomes `delta_matching._fa4`.
No line is added or removed, so every function keeps its line numbers and every DSL-decorated function its text (the
CuTe DSL reads the source of the functions it compiles); two undecorated host functions change in one import line each,
_flash_attn_fwd (interface.py, the function sm100/fa4_dispatch.py rebinds) and __getattr__ (flash_fwd.py).  One file is reduced instead of copied: testing.py keeps only is_fake_mode and
maybe_fake_tensor_mode (byte-identical), so that einops is not needed.  LICENSE and AUTHORS of the package are copied
unmodified.

It also derives the five sparse-MLA kernel sources in delta_matching/_mla_kernels/: FA4's flash_bwd_mla_sm100.py and
flash_bwd_mla_dq_dqv_sm100_h64.py with the patches in tools/mla_patches/ applied (by _apply_patch, the function
delta_matching/_mla_fa4.py used to apply them at run time), each result checked against the digest pinned in
delta_matching before this change, then given the same import rewrite.

delta_matching/_fa4/MANIFEST.json records, per file, the SHA-256 upstream and in-tree; UPSTREAM.md says the same in
prose.  Both are written by this tool.  The tool itself pins the upstream: UPSTREAM_SHA256 (the listing of the carried
upstream files' digests), the commit, and the digests of the two FA4 files and five patch results the MLA sources come
from; a manifest that disagrees with these pins is reported, and an upstream checkout that does not match them is
refused.  --check also recomputes the static import closure of _fa4 from delta_matching's own imports (it must be
exactly the carried set), resolves every import statement under the package directory that names the carried
package (the module must be a carried file, each imported name a carried submodule or a name bound at the top
level of that module), and checks the digests pinned in delta_matching's own code (the MLA loaders, the patched
texts of sites A and B, mla.py's commit) against the carried files.

Usage:
    python tools/vendor_fa4.py --fa-src <flash-attention checkout>      derive the files, then write the manifest
    python tools/vendor_fa4.py --check                                  verify the tree against the manifest
    python tools/vendor_fa4.py --check --fa-src <checkout>              also re-derive from upstream and compare bytes
    python tools/vendor_fa4.py --check --package <dir>                  check an installed delta_matching package dir

--check needs no upstream checkout: every in-tree file must have the manifest's digest and the kind this tool gives
it (the kind selects the test: only testing.py is reduced, and the reduced file's digest is pinned here), and the
inverse rewrite of every copied file must hash to its upstream digest (for the sparse-MLA sources: to the patched
digest pinned before this change), with the rewrite of that inverse giving the in-tree bytes back; no import
statement of a carried file may still name the old top-level package.  With --fa-src it also derives every file again
from upstream and compares bytes, and checks the patches' results against the pinned digests.  Nothing is downloaded.
Exit status 0 means no problem was found.
"""
import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys

REPOSITORY = "https://github.com/Dao-AILab/flash-attention"
FA4_COMMIT = "b2edfab9f8fa81205884cdc9c0b8859cd32934d3"
SUBDIR = "flash_attn/cute"
# (old, new) module prefixes, replaced in import statements only (token-exact, never across a dot boundary).
REWRITES = (("flash_attn.cute", "delta_matching._fa4"),)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATCH_DIR = os.path.join(ROOT, "tools", "mla_patches")

# The import closure of what delta_matching uses: every module of flash_attn/cute reached by delta_matching's imports,
# module-level or inside functions, through FA4's own imports (importing any submodule runs __init__.py, which imports
# interface.py, which imports most of the package).  Not carried: autotune.py, bench_utils.py, benchmark.py,
# benchmark_flash_attention_fp8.py, compute_block_sparsity.py, sm90_config_search.py.
CLOSURE = (
    "__init__.py", "ampere_helpers.py", "barrier.py", "blackwell_helpers.py", "block_info.py", "block_sparse_utils.py",
    "block_sparsity.py", "bwd_accum_tile.py", "cache_utils.py", "compat.py", "config.py", "copy_utils.py",
    "cu_blocks_kernel.py", "cute_dsl_ptxas.py", "cute_dsl_utils.py", "fa_logging.py", "fast_math.py", "flash_bwd.py",
    "flash_bwd_mla_dk_sm100.py", "flash_bwd_mla_dq_dqv_sm100.py", "flash_bwd_mla_dq_dqv_sm100_h64.py",
    "flash_bwd_mla_sm100.py", "flash_bwd_postprocess.py", "flash_bwd_preprocess.py", "flash_bwd_sm100.py",
    "flash_bwd_sm120.py", "flash_bwd_sm90.py", "flash_fwd.py", "flash_fwd_combine.py", "flash_fwd_decode_sm100.py",
    "flash_fwd_mla_1cta_kb64_sm100.py", "flash_fwd_mla_1cta_sm100.py", "flash_fwd_mla_sm100.py", "flash_fwd_sm100.py",
    "flash_fwd_sm120.py", "flash_fwd_sm90.py", "interface.py", "mask.py", "mma_sm100_desc.py", "named_barrier.py",
    "pack_gqa.py", "paged_kv.py", "pipeline.py", "prepare_scheduler.py", "seqlen_info.py",
    "sm100_hd256_2cta_fmha_backward.py", "sm100_hd256_2cta_fmha_backward_dkdvkernel.py",
    "sm100_hd256_2cta_fmha_backward_dqkernel.py", "softmax.py", "tensormap_utils.py", "testing.py",
    "tile_scheduler.py", "topk_gather_kv.py", "utils.py",
)
NOT_CARRIED = ("autotune.py", "bench_utils.py", "benchmark.py", "benchmark_flash_attention_fp8.py",
               "compute_block_sparsity.py", "sm90_config_search.py")
LEGAL = ("LICENSE", "AUTHORS")
# SHA-256 of the listing "<sha256>  <name>\n" of the carried upstream files (CLOSURE + LEGAL, sorted by name) at
# FA4_COMMIT: the anchor that ties --fa-src (a git checkout or not) and the manifest's upstream digests to the commit.
UPSTREAM_SHA256 = "06338fe1e8821316d1f44bcf1e659fddcf2f3bb7eaaca8d4cd37a8c6954333a6"
# testing.py: only these functions are used (interface.py and delta_matching import is_fake_mode); the rest of the
# file needs einops.
REDUCED = {"testing.py": ("maybe_fake_tensor_mode", "is_fake_mode")}
# the digest of the reduced file this tool writes from the pinned upstream: --check ties it to upstream without a
# checkout, as the inverse rewrite does for the copied files
REDUCED_SHA256 = {"testing.py": "1eb2ddd1b88580ecf58daf7bb1f53c06820d0c22437e23c95be9888470fffc57"}
REDUCED_HEADER = (
    "# Reduced copy of flash_attn/cute/testing.py (FlashAttention-4, Dao-AILab/flash-attention {commit}): only\n"
    "# maybe_fake_tensor_mode and is_fake_mode, byte-identical, with the imports they need, so that einops is not\n"
    "# required.  Written by tools/vendor_fa4.py; see UPSTREAM.md.\n"
)
REDUCED_IMPORTS = (
    "from contextlib import nullcontext\n"
    "from functools import wraps\n"
    "\n"
    "from torch._guards import active_fake_mode\n"
    "from torch._subclasses.fake_tensor import FakeTensorMode\n"
)

# The sparse-MLA kernels: (stored file under delta_matching/_mla_kernels, module name it is loaded under, upstream file,
# its SHA-256, [(patch, SHA-256 of the result after that patch, as pinned in delta_matching before this change)]).
_REPLAY = "7f4e2a278bf0dd8970dcc4f5dbb80e07072577977f5bc934118c4deaab5ffc6a"   # flash_bwd_mla_sm100.py
_DQ = "1ad17d9e74e5e2761029c891b61824906830a11b9106f72bd2b9bc9f97717e89"       # flash_bwd_mla_dq_dqv_sm100_h64.py
_GROUPED_REPLAY = ("_mla_grouped_replay_sm100.patch", "2b7475022b61643a4b833387942857f4053b80a5533b0e36d99ea13e72be361d")
MLA = (
    ("_delta_matching_mla_replay", "flash_bwd_mla_sm100.py", _REPLAY,
     (("_mla_replay_sm100.patch", "638131eac835e38e5c1c1d159eef82c32d9dbc8e85ece334dd4f3520b2ce0318"),)),
    ("_delta_matching_mla_dq", "flash_bwd_mla_dq_dqv_sm100_h64.py", _DQ,
     (("_mla_dq_sm100.patch", "4b9aa86d8a622c92acffeb3876226be3572c5079eed01c4437ca9495afedcd60"),)),
    ("_delta_matching_mla_grouped_replay", "flash_bwd_mla_sm100.py", _REPLAY, (_GROUPED_REPLAY,)),
    ("_delta_matching_mla_grouped_packed", "flash_bwd_mla_sm100.py", _REPLAY,
     (_GROUPED_REPLAY,
      ("_mla_grouped_packed_sm100.patch", "848ffae48a8f393e802b93ebd45d01d35f8081bf5a1b5809f35724a70e5b894e"))),
    ("_delta_matching_mla_grouped_dq", "flash_bwd_mla_dq_dqv_sm100_h64.py", _DQ,
     (("_mla_grouped_dq_sm100.patch", "f81a96df9c1a46e67d98ce3456cecba5760de9b55d6a082a59cc294e32b3123e"),)),
)
IMPORT_CALLS = ("import_module", "find_spec", "__import__")
# site A (delta_matching/sm100/bwd.py): the digest of the patched FA4 backward host text, unchanged by carrying FA4
SITE_A = "1c2bf8312ba7874300f9e257bab50abe93161d3200d083c451d0d3bdb17ffda5"


def old_packages(rules=REWRITES):
    """The top-level packages the rewrite rules move away from (flash_attn): no carried file may import them."""
    return sorted({old.split(".")[0] for old, _ in rules})


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def read(path):
    with open(path, "rb") as f:
        return f.read()


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode("utf-8"))


# ---------------------------------------------------------------------------------------------------------- rewrite
def _match(name, old):
    return name == old or name.startswith(old + ".")


def rewrite(text, rules=REWRITES):
    """Replace the module prefix in import statements only: `from <old>[.x] import ...` and `import <old>[.x] as y`.
    Returns (text, sorted changed line numbers, number of statements).  Token-exact: the module name is located from
    the syntax tree and must stand in the source exactly as parsed; nothing else on the line changes, no line is added
    or removed.  A bare `import <old>.x` (it would bind another top-level name) or an import_module / find_spec /
    __import__ call naming <old> is refused, so that no case is handled silently."""
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    edits = []          # (line index, byte start, byte end, replacement)
    statements = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for old, new in rules:
                if _match(node.module, old):
                    raw = lines[node.lineno - 1].encode("utf-8")
                    m = re.compile(rb"from[ \t]+").match(raw, node.col_offset)
                    start = m.end() if m else -1
                    if raw[start:start + len(node.module)] != node.module.encode() or \
                            re.match(rb"[\w.]", raw[start + len(node.module):start + len(node.module) + 1] or b" "):
                        raise ValueError(f"line {node.lineno}: cannot locate module name {node.module!r} in {raw!r}")
                    edits.append((node.lineno - 1, start, start + len(old), new))
                    statements += 1
                    break
        elif isinstance(node, ast.Import):
            hit = False
            for alias in node.names:
                for old, new in rules:
                    if _match(alias.name, old):
                        if alias.asname is None:
                            raise ValueError(f"line {alias.lineno}: `import {alias.name}` without `as` binds a "
                                             "different top-level name after the rewrite; rewrite it by hand")
                        raw = lines[alias.lineno - 1].encode("utf-8")
                        start = alias.col_offset
                        if raw[start:start + len(alias.name)] != alias.name.encode():
                            raise ValueError(f"line {alias.lineno}: cannot locate {alias.name!r} in {raw!r}")
                        edits.append((alias.lineno - 1, start, start + len(old), new))
                        hit = True
                        break
            statements += hit
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name in IMPORT_CALLS and node.args:
                a = node.args[0]
                s = a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else \
                    a.values[0].value if isinstance(a, ast.JoinedStr) and a.values and \
                    isinstance(a.values[0], ast.Constant) else None
                if s is not None and any(_match(s.rstrip("."), old) or s.startswith(old + ".") for old, _ in rules):
                    raise ValueError(f"line {node.lineno}: {name}({s!r}...) names a rewritten package; handle it "
                                     "explicitly")
    by_line = {}
    for i, s, e, rep in edits:
        by_line.setdefault(i, []).append((s, e, rep))
    for i, spans in by_line.items():
        raw = lines[i].encode("utf-8")
        for s, e, rep in sorted(spans, reverse=True):
            raw = raw[:s] + rep.encode() + raw[e:]
        lines[i] = raw.decode("utf-8")
    out = "".join(lines)
    if out.count("\n") != text.count("\n"):
        raise AssertionError("the rewrite changed the number of lines")
    return out, sorted(i + 1 for i in by_line), statements


def inverse_rules(rules=REWRITES):
    return tuple((new, old) for old, new in rules)


def imports_of(text, prefixes):
    """Every module named by an import statement of the text that starts with one of the prefixes."""
    out = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if any(_match(node.module, p) for p in prefixes):
                out.append(node.module)
                out.extend(f"{node.module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Import):
            out.extend(a.name for a in node.names if any(_match(a.name, p) for p in prefixes))
    return out


# ------------------------------------------------------------------------------------- sparse-MLA patch application
# _HUNK and _apply_patch are delta_matching/_mla_fa4.py's own (a579dd4), unchanged: it applied these patches at run
# time before the sources were carried in-tree.
_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@")


def _apply_patch(source, patch):
    """Apply the checked-in unified diff at its exact source line numbers."""
    original = source.splitlines(keepends=True)
    result = []
    cursor = 0
    for line in patch.splitlines(keepends=True)[2:]:
        kind, payload = line[0], line[1:]
        if kind == "@":
            hunk = _HUNK.match(line)
            if hunk is None:
                raise RuntimeError("Invalid sparse MLA patch hunk")
            start = int(hunk[1]) - 1
            result.extend(original[cursor:start])
            cursor = start
        elif kind == "+":
            result.append(payload)
        elif kind in (" ", "-"):
            if cursor >= len(original) or original[cursor] != payload:
                raise RuntimeError("Pinned FA4 source does not match the sparse MLA patch")
            if kind == " ":
                result.append(payload)
            cursor += 1
        else:
            raise RuntimeError("Invalid sparse MLA patch line")
    return "".join(result + original[cursor:])


# ------------------------------------------------------------------------------------------------------ reduction
def reduce_testing(text, keep):
    tree = ast.parse(text)
    segs = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in keep:
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            segs[node.name] = "".join(text.splitlines(keepends=True)[first - 1:node.end_lineno])
    missing = [k for k in keep if k not in segs]
    if missing:
        raise ValueError(f"reduced file: functions not found upstream: {missing}")
    body = "\n\n".join(segs[k] for k in keep)
    return REDUCED_HEADER.format(commit=FA4_COMMIT) + "\n" + REDUCED_IMPORTS + "\n\n" + body


def check_reduced(text, keep):
    """The reduced file defines exactly the kept functions, and they use no name it does not import."""
    tree = ast.parse(text)
    defined = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    imported = {a.asname or a.name.split(".")[0] for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in n.names}
    problems = []
    if defined != list(keep):
        problems.append(f"defines {defined}, expected {list(keep)}")
    other = [type(n).__name__ for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))]
    if other:
        problems.append(f"unexpected top-level statements {other}")
    import builtins
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
        local = {a.arg for a in ast.walk(fn) if isinstance(a, ast.arg)}
        local |= {n.name for n in ast.walk(fn) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        local |= {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        free = sorted(used - local - imported - set(defined) - set(dir(builtins)))
        if free:
            problems.append(f"{fn.name} uses names the reduced file does not define: {free}")
    return problems


# ------------------------------------------------------------------------------------------------- import closure
CARRIED = ("_fa4",)


def _module_file(pkg, mod):
    parts = mod.split(".")[1:]
    base = os.path.join(pkg, *parts)
    if os.path.isfile(base + ".py"):
        return base + ".py"
    if os.path.isfile(os.path.join(base, "__init__.py")):
        return os.path.join(base, "__init__.py")
    return None


def _imported(path, mod):
    """Absolute names of everything an import statement of the file names, at module level or inside functions;
    `from x import y` names x and x.y (y may be a module); relative imports resolved."""
    is_pkg = path.endswith("__init__.py")
    out = set()
    for n in ast.walk(ast.parse(read(path))):
        if isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                base = mod.split(".") if is_pkg else mod.split(".")[:-1]
                base = base[:len(base) - (n.level - 1)]
                m = ".".join(base + ([n.module] if n.module else []))
            else:
                m = n.module
            out.add(m)
            out.update(f"{m}.{a.name}" for a in n.names)
    return out


def closure(pkg, carried=CARRIED):
    """Files of the carried packages that delta_matching's own modules (everything else under the package dir, the
    stored MLA sources included) reach through imports, transitively; importing a module imports its parents."""
    prefixes = [f"delta_matching.{c}" for c in carried]

    def wanted(name):
        return any(name == p or name.startswith(p + ".") for p in prefixes)

    roots = set()
    for dp, dn, fn in os.walk(pkg):
        dn[:] = [d for d in dn if d != "__pycache__" and os.path.relpath(os.path.join(dp, d), pkg) not in carried]
        for f in fn:
            if f.endswith(".py"):
                p = os.path.join(dp, f)
                rel = os.path.relpath(p, pkg)[:-3].replace(os.sep, ".")
                mod = "delta_matching." + (rel[:-9] if rel.endswith(".__init__") else rel)
                roots.update(x for x in _imported(p, mod) if wanted(x))
    seen, stack = set(), list(roots)
    while stack:
        m = stack.pop()
        parts = m.split(".")
        for i in range(2, len(parts) + 1):        # parents first: importing a.b.c runs a.b's __init__
            sub = ".".join(parts[:i])
            if sub in seen or not wanted(sub):
                continue
            f = _module_file(pkg, sub)
            if f is None:
                continue
            seen.add(sub)
            stack.extend(x for x in _imported(f, sub) if wanted(x))
    return sorted(os.path.relpath(_module_file(pkg, m), pkg).replace(os.sep, "/") for m in seen)


# ------------------------------------------------------------------------------------ imports of the carried packages
_TRY = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())


def top_level_names(tree):
    """Names bound by module-level statements (also under if / try / with / for / while at module level), and whether
    the module can supply other names dynamically (a module __getattr__ or a star import)."""
    names, dynamic = set(), False

    def targets(t):
        if isinstance(t, ast.Name):
            names.add(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for x in t.elts:
                targets(x)
        elif isinstance(t, ast.Starred):
            targets(t.value)

    def visit(body):
        nonlocal dynamic
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(n.name)
                if n.name == "__getattr__":
                    dynamic = True
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    targets(t)
            elif isinstance(n, (ast.AnnAssign, ast.AugAssign)):
                targets(n.target)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    names.add(a.asname or a.name.split(".")[0])
            elif isinstance(n, ast.ImportFrom):
                for a in n.names:
                    if a.name == "*":
                        dynamic = True
                    else:
                        names.add(a.asname or a.name)
            elif isinstance(n, (ast.If, ast.For, ast.While, ast.With) + _TRY):
                if isinstance(n, ast.For):
                    targets(n.target)
                if isinstance(n, ast.With):
                    for it in n.items:
                        if it.optional_vars is not None:
                            targets(it.optional_vars)
                visit(getattr(n, "body", []))
                visit(getattr(n, "orelse", []))
                visit(getattr(n, "finalbody", []))
                for h in getattr(n, "handlers", []):
                    if h.name:
                        names.add(h.name)
                    visit(h.body)
    visit(tree.body)
    return names, dynamic


def unresolved_imports(pkg, carried=CARRIED):
    """Every import statement under the package directory that names a carried package, at module level or inside a
    function, must name a carried module file, and each name it imports must be a carried submodule or a name bound at
    the top level of that module (closure() follows only modules that exist, so it cannot see a missing one).
    Returns (problems, statements naming a carried package, those inside functions)."""
    prefixes = [f"delta_matching.{c}" for c in carried]

    def wanted(name):
        return any(name == p or name.startswith(p + ".") for p in prefixes)

    cache = {}

    def info(mod):
        if mod not in cache:
            f = _module_file(pkg, mod)
            cache[mod] = None if f is None else (f,) + top_level_names(ast.parse(read(f), f))
        return cache[mod]

    problems, total, inside = [], 0, 0
    for dp, dn, fn in os.walk(pkg):
        dn[:] = sorted(d for d in dn if d != "__pycache__")
        for f in sorted(fn):
            if not f.endswith(".py"):
                continue
            path = os.path.join(dp, f)
            rel = os.path.relpath(path, pkg).replace(os.sep, "/")
            parts = rel[:-3].split("/")
            is_pkg = parts[-1] == "__init__"
            mod = ".".join(["delta_matching"] + (parts[:-1] if is_pkg else parts))
            tree = ast.parse(read(path), path)
            funcs = set()
            for fn_node in ast.walk(tree):
                if isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    for s in ast.walk(fn_node):
                        if isinstance(s, (ast.Import, ast.ImportFrom)):
                            funcs.add(id(s))
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    hit = False
                    for a in n.names:
                        if wanted(a.name):
                            hit = True
                            if info(a.name) is None:
                                problems.append(f"{rel}:{n.lineno}: import {a.name}: no such carried module")
                    total += hit
                    inside += hit and id(n) in funcs
                elif isinstance(n, ast.ImportFrom):
                    if n.level:
                        base = mod.split(".") if is_pkg else mod.split(".")[:-1]
                        base = base[:len(base) - (n.level - 1)]
                        m = ".".join(base + ([n.module] if n.module else []))
                    else:
                        m = n.module
                    if not wanted(m):
                        continue
                    total += 1
                    inside += id(n) in funcs
                    i = info(m)
                    if i is None:
                        problems.append(f"{rel}:{n.lineno}: from {m} import ...: no such carried module")
                        continue
                    _, bound, dynamic = i
                    for a in n.names:
                        if a.name == "*" or a.name in bound or dynamic:
                            continue
                        if i[0].endswith("__init__.py") and _module_file(pkg, f"{m}.{a.name}") is not None:
                            continue
                        problems.append(f"{rel}:{n.lineno}: from {m} import {a.name}: neither a carried submodule "
                                        "nor a name bound at the top level of that module")
    return problems, total, inside


# ------------------------------------------------------------------------------------------------------- derivation
def upstream_listing_sha256(digest_of):
    """digest_of(name) -> the upstream SHA-256 of flash_attn/cute/<name>."""
    return sha256("".join(f"{digest_of(n)}  {n}\n" for n in sorted(CLOSURE + LEGAL)))


def git_head(path):
    try:
        top = subprocess.run(["git", "-C", path, "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                             check=True).stdout.strip()
        if os.path.realpath(top) != os.path.realpath(path):
            return None
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def derive(fa_src):
    """{path relative to the package dir: (bytes, manifest entry)} for every carried and derived file."""
    src = os.path.join(fa_src, *SUBDIR.split("/"))
    if not os.path.isdir(src):
        sys.exit(f"{src}: not a flash-attention checkout (no {SUBDIR}/)")
    head = git_head(fa_src)
    if head is not None and head != FA4_COMMIT:
        sys.exit(f"{fa_src} is at {head}, not at the pinned commit {FA4_COMMIT}")
    present = sorted(f for f in os.listdir(src) if f.endswith(".py"))
    if sorted(CLOSURE + NOT_CARRIED) != present:
        sys.exit(f"upstream {SUBDIR} has {len(present)} .py files, expected the {len(CLOSURE) + len(NOT_CARRIED)} "
                 f"listed: unexpected {sorted(set(present) - set(CLOSURE + NOT_CARRIED))}, "
                 f"missing {sorted(set(CLOSURE + NOT_CARRIED) - set(present))}")
    got = upstream_listing_sha256(lambda n: sha256(read(os.path.join(src, n))))
    if got != UPSTREAM_SHA256:
        sys.exit(f"{src}: the carried files hash to {got}, not to the pinned {UPSTREAM_SHA256} (not {FA4_COMMIT}, "
                 "or edited)")
    out = {}
    for name in CLOSURE:
        raw = read(os.path.join(src, name))
        text = raw.decode("utf-8")
        if name in REDUCED:
            new = reduce_testing(text, REDUCED[name])
            if sha256(new) != REDUCED_SHA256[name]:
                sys.exit(f"{name}: the reduced file hashes to {sha256(new)}, not the pinned {REDUCED_SHA256[name]}")
            entry = dict(kind="reduced", kept=list(REDUCED[name]))
        else:
            new, changed, nst = rewrite(text)
            entry = dict(kind="rewritten" if changed else "verbatim", import_statements=nst, lines_changed=changed)
        left = imports_of(new, old_packages())
        if left:
            sys.exit(f"{name}: after the rewrite it still imports {sorted(set(left))}; handle it explicitly")
        entry.update(upstream=f"{SUBDIR}/{name}", upstream_sha256=sha256(raw), sha256=sha256(new))
        out[f"_fa4/{name}"] = (new.encode("utf-8"), entry)
    for name in LEGAL:
        raw = read(os.path.join(src, name))
        out[f"_fa4/{name}"] = (raw, dict(kind="verbatim", upstream=f"{SUBDIR}/{name}", upstream_sha256=sha256(raw),
                                         sha256=sha256(raw)))
    for module, upstream, upstream_sha, patches in MLA:
        raw = read(os.path.join(src, upstream))
        if sha256(raw) != upstream_sha:
            sys.exit(f"{upstream}: sha256 {sha256(raw)} is not the pinned {upstream_sha}")
        text = raw.decode("utf-8")
        steps = []
        for patch_name, digest in patches:
            patch = read(os.path.join(PATCH_DIR, patch_name)).decode("utf-8")
            text = _apply_patch(text, patch)
            if sha256(text) != digest:
                sys.exit(f"{module}: {patch_name} gives sha256 {sha256(text)}, not the pinned {digest}")
            steps.append(dict(patch=f"tools/mla_patches/{patch_name}", patch_sha256=sha256(patch), result_sha256=digest))
        new, changed, nst = rewrite(text)
        left = imports_of(new, old_packages())
        if left:
            sys.exit(f"{module}: after the rewrite it still imports {sorted(set(left))}; handle it explicitly")
        out[f"_mla_kernels/{module}.py"] = (new.encode("utf-8"), dict(
            kind="patched+rewritten", module=module, upstream=f"{SUBDIR}/{upstream}", upstream_sha256=upstream_sha,
            patches=steps, patched_sha256=steps[-1]["result_sha256"], import_statements=nst, lines_changed=changed,
            sha256=sha256(new)))
    return out


def manifest_of(files):
    return dict(
        about="Files of delta_matching carried from FlashAttention-4 (written by tools/vendor_fa4.py; see UPSTREAM.md). "
              "Paths are relative to the delta_matching package directory.",
        repository=REPOSITORY, commit=FA4_COMMIT, subdirectory=SUBDIR,
        rewrite=[list(r) for r in REWRITES],
        not_carried=[f"{SUBDIR}/{n}" for n in NOT_CARRIED],
        files={k: e for k, (_, e) in sorted(files.items())},
    )


def upstream_md(manifest):
    files = manifest["files"]
    copied = [k for k, e in files.items() if k.startswith("_fa4/") and e["kind"] in ("rewritten", "verbatim")
              and k.endswith(".py")]
    reduced = [k for k, e in files.items() if k.startswith("_fa4/") and e["kind"] == "reduced"]
    rewritten = [k for k in copied if files[k]["kind"] == "rewritten"]
    nst = sum(files[k]["import_statements"] for k in copied)
    nlines = sum(len(files[k]["lines_changed"]) for k in copied)
    rules = "; ".join(f"`{o}` -> `{n}`" for o, n in manifest["rewrite"])
    mla = [k for k, e in files.items() if e["kind"] == "patched+rewritten"]
    lines = [
        "# delta_matching._fa4: FlashAttention-4's CuTe package, carried in-tree",
        "",
        f"- Upstream: {manifest['repository']}, commit `{manifest['commit']}`, directory `{manifest['subdirectory']}/`",
        "  (the `flash-attn-4` distribution, BSD 3-Clause License; see `LICENSE` and `AUTHORS` beside this file).",
        f"- Carried: the whole import closure of delta_matching's imports, {len(copied) + len(reduced)} Python files:",
        f"  {len(copied)} copied and {len(reduced)} reduced (`testing.py`), plus `LICENSE` and `AUTHORS`. Not carried:",
        f"  {', '.join('`' + n.split('/')[-1] + '`' for n in manifest['not_carried'])}.",
        f"- The one transformation: in import statements, the module prefix {rules}. It changes {nlines} lines",
        f"  ({nst} import statements) in {len(rewritten)} of the {len(copied)} files and adds or removes no line: the line",
        "  numbers of all functions and the text of all DSL-decorated functions are kept. Two undecorated host functions",
        "  change text, in one import line each: `_flash_attn_fwd` (`interface.py:1303`, the function",
        "  `sm100/fa4_dispatch.py` rebinds) and `__getattr__` (`flash_fwd.py:1247`). Comments, strings, the logger name",
        "  `flash_attn`, environment variable names (`FLASH_ATTENTION_*`, `FA_LOG_LEVEL`) and cache directory conventions",
        "  are unchanged.",
        "- One reduction: `testing.py` keeps only `maybe_fake_tensor_mode` and `is_fake_mode`, byte-identical, with the",
        "  imports they need, so that `einops` is not required.",
        f"- Derived files: the {len(mla)} sparse-MLA kernel sources in `delta_matching/_mla_kernels/` are FA4's",
        "  `flash_bwd_mla_sm100.py` / `flash_bwd_mla_dq_dqv_sm100_h64.py` with the patches in `tools/mla_patches/`",
        "  applied, each result equal to the digest pinned before they were carried, then given the same rewrite. They",
        "  are loaded under the module names `_delta_matching_mla_*`, as before.",
        "- `MANIFEST.json` lists, per file, the SHA-256 upstream and in-tree (for the derived files also the patched",
        "  digest).",
        "",
        "Re-derive with `python tools/vendor_fa4.py --fa-src <flash-attention checkout at the commit>`; check with",
        "`python tools/vendor_fa4.py --check` (no checkout needed) or `--check --fa-src <checkout>`.",
        "",
    ]
    return "\n".join(lines)


def pinned_kinds(rel):
    """The kinds this tool gives a manifest entry.  --check tests each file by its entry's kind (the reduced file by its
    structure and pinned digest, a generated init file by its header and pinned excerpt, a copied file by the inverse
    rewrite against its pinned upstream digest, a sparse-MLA source against its pinned patched digest), so the kind is
    pinned per entry: a manifest cannot select a weaker test for a file."""
    sub, _, name = rel.partition("/")
    if sub == "_fa4":
        if name in REDUCED:
            return ("reduced",)
        if name in LEGAL:
            return ("verbatim",)
        return ("rewritten", "verbatim") if name in CLOSURE else ()
    if sub == "_mla_kernels":
        return ("patched+rewritten",) if any(name == f"{m[0]}.py" for m in MLA) else ()
    return ()


# ------------------------------------------------------------------------------------------------------------ check
def check(pkg, fa_src=None):
    problems = []
    mpath = os.path.join(pkg, "_fa4", "MANIFEST.json")
    try:
        manifest = json.loads(read(mpath))
    except (OSError, ValueError) as e:
        return [f"cannot read {mpath}: {e}"], 0
    if manifest.get("commit") != FA4_COMMIT or manifest.get("rewrite") != [list(r) for r in REWRITES] or \
            manifest.get("repository") != REPOSITORY or manifest.get("subdirectory") != SUBDIR:
        problems.append("manifest header (repository, commit, subdirectory, rewrite rules) differs from this tool's pins")
    files = manifest.get("files", {})
    expected = {f"_fa4/{n}" for n in CLOSURE + LEGAL} | {f"_mla_kernels/{m[0]}.py" for m in MLA}
    if set(files) != expected:
        problems.append(f"manifest lists {sorted(set(files) ^ expected)} unexpectedly / not")
    if set(files) == expected and upstream_listing_sha256(
            lambda n: files[f"_fa4/{n}"].get("upstream_sha256")) != UPSTREAM_SHA256:
        problems.append("the manifest's upstream digests are not the ones pinned in this tool (UPSTREAM_SHA256)")
    for module, upstream, upstream_sha, patches in MLA:       # the MLA entries against this tool's own pins
        e = files.get(f"_mla_kernels/{module}.py") or {}
        if e.get("upstream_sha256") != upstream_sha or e.get("patched_sha256") != patches[-1][1] or \
                [s.get("result_sha256") for s in e.get("patches", [])] != [d for _, d in patches]:
            problems.append(f"_mla_kernels/{module}.py: the manifest's upstream / patch digests are not this tool's pins")
    try:
        reach = closure(pkg)
        want = sorted(k for k in expected if k.endswith(".py") and k.startswith(tuple(f"{c}/" for c in CARRIED)))
        if reach != want:
            problems.append(f"import closure differs from the carried set: reached but not carried "
                            f"{sorted(set(reach) - set(want))}, carried but not reached {sorted(set(want) - set(reach))}")
        problems += [f"unresolved import: {p}" for p in unresolved_imports(pkg)[0]]
    except (OSError, SyntaxError, ValueError) as e:
        problems.append(f"import closure: cannot parse the package ({type(e).__name__}: {e})")
    for sub, meta in (("_fa4", {"MANIFEST.json", "UPSTREAM.md"}), ("_mla_kernels", {"__init__.py"})):
        d = os.path.join(pkg, sub)
        on_disk = {f"{sub}/{os.path.relpath(os.path.join(dp, f), d).replace(os.sep, '/')}"
                   for dp, dn, fn in os.walk(d) for f in fn if "__pycache__" not in dp}
        extra = sorted(on_disk - set(files) - {f"{sub}/{m}" for m in meta})
        if extra:
            problems.append(f"files in {sub}/ that the manifest does not list: {extra}")
    up = read(os.path.join(pkg, "_fa4", "UPSTREAM.md")).decode() if os.path.isfile(
        os.path.join(pkg, "_fa4", "UPSTREAM.md")) else None
    if up != upstream_md(manifest):
        problems.append("_fa4/UPSTREAM.md is not what this tool writes for the manifest")
    inv = inverse_rules()
    n = 0
    for rel, e in sorted(files.items()):
        path = os.path.join(pkg, *rel.split("/"))
        if not os.path.isfile(path):
            problems.append(f"{rel}: missing")
            continue
        raw = read(path)
        n += 1
        kinds = pinned_kinds(rel)
        if e.get("kind") not in kinds:
            problems.append(f"{rel}: kind {e.get('kind')!r} is not the kind this tool gives the file "
                            f"({' or '.join(kinds) or 'none: not a carried file'})")
            continue
        if sha256(raw) != e["sha256"]:
            problems.append(f"{rel}: sha256 {sha256(raw)[:16]}.. differs from the manifest's {e['sha256'][:16]}..")
            continue
        if not rel.endswith(".py"):
            if e["upstream_sha256"] != e["sha256"]:
                problems.append(f"{rel}: a verbatim file whose upstream digest differs")
            continue
        try:
            text = raw.decode("utf-8")
            ast.parse(text)
        except (UnicodeDecodeError, SyntaxError, ValueError) as err:
            problems.append(f"{rel}: does not parse ({type(err).__name__}: {err})")
            continue
        left = imports_of(text, old_packages())
        if left:    # any import of the old top-level package, not only of the rewritten prefix
            problems.append(f"{rel}: still imports {sorted(set(left))}")
        if e["kind"] == "reduced":     # pinned: the kept functions and the digest of the file this tool writes
            name = rel.split("/", 1)[1]
            if e.get("kept") != list(REDUCED[name]) or e["sha256"] != REDUCED_SHA256[name]:
                problems.append(f"{rel}: the manifest's kept functions or digest are not this tool's pins")
            problems += [f"{rel}: {p}" for p in check_reduced(text, REDUCED[name])]
            continue
        try:
            back, changed, _ = rewrite(text, inv)
        except ValueError as err:
            problems.append(f"{rel}: the inverse rewrite refuses it ({err})")
            continue
        target = e["patched_sha256"] if e["kind"] == "patched+rewritten" else e["upstream_sha256"]
        if sha256(back) != target:
            problems.append(f"{rel}: the inverse rewrite hashes to {sha256(back)[:16]}.., not {target[:16]}..")
        if rewrite(back)[0] != text:
            problems.append(f"{rel}: rewrite(inverse(file)) is not the file")
        if changed != e["lines_changed"]:
            problems.append(f"{rel}: rewritten lines {changed} differ from the manifest's {e['lines_changed']}")
        if e["kind"] != "patched+rewritten" and e["kind"] != ("rewritten" if changed else "verbatim"):
            problems.append(f"{rel}: kind {e['kind']!r}, but the inverse rewrite changes {len(changed)} lines")
    if fa_src is not None:
        derived = derive(fa_src)
        for rel, (data, e) in sorted(derived.items()):
            path = os.path.join(pkg, *rel.split("/"))
            if not os.path.isfile(path) or read(path) != data:
                problems.append(f"{rel}: differs from the file derived from {fa_src}")
            if files.get(rel) != e:
                problems.append(f"{rel}: manifest entry differs from the one derived from {fa_src}")
        for _, upstream, upstream_sha, _ in MLA:
            raw = read(os.path.join(fa_src, *SUBDIR.split("/"), upstream))
            if sha256(raw) != upstream_sha:
                problems.append(f"upstream {upstream}: sha256 is not the pinned {upstream_sha}")
    if os.path.isdir(PATCH_DIR) and os.path.realpath(pkg) == os.path.realpath(os.path.join(ROOT, "delta_matching")):
        for rel, e in files.items():
            for step in e.get("patches", []):
                p = os.path.join(ROOT, *step["patch"].split("/"))
                if not os.path.isfile(p) or sha256(read(p)) != step["patch_sha256"]:
                    problems.append(f"{step['patch']}: missing or not the patch the manifest records")
    problems += check_runtime_pins(pkg, files)
    return problems, n


def _assigned(path, name):
    """The literal assigned to a module-level name in a Python file, or None."""
    try:
        for node in ast.parse(read(path).decode("utf-8")).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
                return ast.literal_eval(node.value)
    except (OSError, ValueError, SyntaxError):
        pass
    return None


def check_runtime_pins(pkg, files):
    """The digests and the commit pinned in the run-time loaders must be the manifest's."""
    problems = []
    if _assigned(os.path.join(pkg, "mla.py"), "_FA4_COMMIT") != FA4_COMMIT:
        problems.append("mla.py: _FA4_COMMIT is not this tool's FA4_COMMIT")
    for loader, prefix in (("_mla_fa4.py", "_delta_matching_mla_"), ("_mla_grouped_kernels.py", "_delta_matching_mla_grouped_")):
        table = _assigned(os.path.join(pkg, loader), "_SOURCES")
        if not isinstance(table, dict):
            problems.append(f"{loader}: no _SOURCES table found")
            continue
        for kind, (_, digest) in sorted(table.items()):
            entry = files.get(f"_mla_kernels/{prefix}{kind}.py")
            if entry is None or entry["sha256"] != digest:
                problems.append(f"{loader}: the digest pinned for {kind!r} is not the manifest's for {prefix}{kind}.py")
    pinned = {f"{prefix}{kind}" for loader, prefix in (("_mla_fa4.py", "_delta_matching_mla_"),
                                                        ("_mla_grouped_kernels.py", "_delta_matching_mla_grouped_"))
              for kind in (_assigned(os.path.join(pkg, loader), "_SOURCES") or {})}
    if pinned != {m[0] for m in MLA}:
        problems.append(f"the loaders pin {sorted(pinned)}, the tool derives {sorted(m[0] for m in MLA)}")
    # site B: PATCHED_SHA256 must be the digest of the repository's own patch function applied to the carried file
    p = os.path.join(pkg, "sm100", "attention_bwd_dq_convert_hd128_sm100.py")
    try:
        src = read(p).decode()
        fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "patch_postprocess_source"]
        ns = {}
        exec(compile(ast.get_source_segment(src, fn[0]), p, "exec"), ns)
        patched = ns["patch_postprocess_source"](read(os.path.join(pkg, "_fa4", "flash_bwd_postprocess.py")).decode())
        if sha256(patched) != _assigned(p, "PATCHED_SHA256"):
            problems.append(f"site B: PATCHED_SHA256 is not the digest of the patched carried postprocess "
                            f"({sha256(patched)})")
    except Exception as err:  # noqa: BLE001
        problems.append(f"site B: cannot recompute the patched postprocess ({type(err).__name__}: {err})")
    # site A: the digest pinned in sm100/bwd.py is today's (carrying FA4 leaves the patched host text unchanged)
    if _assigned(os.path.join(pkg, "sm100", "bwd.py"), "_PATCHED_SHA256") != SITE_A:
        problems.append("site A: _PATCHED_SHA256 in sm100/bwd.py is not today's digest")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fa-src", help="flash-attention checkout at the pinned commit")
    ap.add_argument("--check", action="store_true", help="verify instead of writing")
    ap.add_argument("--package", default=os.path.join(ROOT, "delta_matching"),
                    help="the delta_matching package directory to write or check (default: this repository's)")
    a = ap.parse_args()
    pkg = os.path.abspath(a.package)
    if a.check:
        problems, n = check(pkg, a.fa_src)
        for p in problems:
            print("PROBLEM", p)
        try:
            _, total, inside = unresolved_imports(pkg)
            print(f"{total} import statements name the carried package{'' if len(CARRIED) == 1 else 's'} "
                  f"({inside} inside functions)")
        except (OSError, SyntaxError, ValueError):
            pass
        what = "compared with upstream" if a.fa_src else "without upstream"
        print(f"{n} manifest entries checked under {pkg}, {len(problems)} problems ({what})")
        sys.exit(1 if problems else 0)
    if not a.fa_src:
        ap.error("--fa-src is required unless --check is given")
    files = derive(a.fa_src)
    for sub in ("_fa4", "_mla_kernels"):
        d = os.path.join(pkg, sub)
        if os.path.isdir(d):
            for dp, dn, fn in os.walk(d):
                for f in fn:
                    rel = f"{sub}/{os.path.relpath(os.path.join(dp, f), d).replace(os.sep, '/')}"
                    if "__pycache__" not in dp and rel not in files and rel != "_mla_kernels/__init__.py":
                        os.remove(os.path.join(dp, f))
    for rel, (data, _) in files.items():
        write(os.path.join(pkg, *rel.split("/")), data)
    manifest = manifest_of(files)
    write(os.path.join(pkg, "_fa4", "MANIFEST.json"), json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    write(os.path.join(pkg, "_fa4", "UPSTREAM.md"), upstream_md(manifest))
    copied = sum(1 for k in files if k.startswith("_fa4/"))
    print(f"wrote {copied} files into {pkg}/_fa4 and {len(MLA)} into {pkg}/_mla_kernels; manifest {len(files)} entries")
    problems, n = check(pkg, a.fa_src)
    for p in problems:
        print("PROBLEM", p)
    print(f"{n} manifest entries checked, {len(problems)} problems (compared with upstream)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
