#!/usr/bin/env python3
"""Carry the third-party headers of the Hopper build in-tree, or check the in-tree copy.

The Hopper library (delta_matching._C) compiles against headers of FlashAttention-3 and of CUTLASS / CuTe.
They used to come from the git submodule third_party/flash-attention.  This tool copies them from an upstream
checkout into the repository at the SAME paths the submodule used, so that delta_matching/_buildcfg.py finds
them unchanged and the compiler is given the same files in the same include directories:

    third_party/flash-attention/hopper/*.h, *.hpp           every header directly in hopper/
    third_party/flash-attention/csrc/cutlass/include/**     the whole include/ directory of CUTLASS
    third_party/flash-attention/LICENSE, AUTHORS            flash-attention's licence and author list
    third_party/flash-attention/csrc/cutlass/LICENSE.txt    CUTLASS's licence
    third_party/MANIFEST.sha256                             sha256 of every carried file

Pinned upstream revisions (delta_matching/__init__.py: FA_SRC_COMMIT, CUTLASS_COMMIT):
    Dao-AILab/flash-attention  0251105a2fb19d2957484b7f023cd8c115286ced
    NVIDIA/cutlass             7127592069c2fe01b041e174ba4345ef9b279671   (its submodule csrc/cutlass)

Usage:
    python tools/vendor_hopper_headers.py --fa-src <flash-attention checkout>      copy, then write the manifest
    python tools/vendor_hopper_headers.py --check                                  verify the tree against the manifest
    python tools/vendor_hopper_headers.py --check --fa-src <checkout>              also compare with upstream bytes

<flash-attention checkout> must contain hopper/, LICENSE, AUTHORS and csrc/cutlass/include (the CUTLASS submodule
initialised).  If it is a git checkout, its commits are compared with the pins.  Nothing is downloaded.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys

FA_COMMIT = "0251105a2fb19d2957484b7f023cd8c115286ced"
CUTLASS_COMMIT = "7127592069c2fe01b041e174ba4345ef9b279671"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "third_party", "flash-attention")
MANIFEST = os.path.join(ROOT, "third_party", "MANIFEST.sha256")
HEADER_SUFFIXES = (".h", ".hpp")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(fa_src):
    """(source path, path relative to third_party/flash-attention) for every file to carry, sorted by destination."""
    out = []
    hopper = os.path.join(fa_src, "hopper")
    for name in sorted(os.listdir(hopper)):
        p = os.path.join(hopper, name)
        if os.path.isfile(p) and name.endswith(HEADER_SUFFIXES):
            out.append((p, os.path.join("hopper", name)))
    inc = os.path.join(fa_src, "csrc", "cutlass", "include")
    for dirpath, dirnames, filenames in os.walk(inc):
        dirnames.sort()
        for name in sorted(filenames):
            p = os.path.join(dirpath, name)
            out.append((p, os.path.join("csrc", "cutlass", "include", os.path.relpath(p, inc))))
    out.append((os.path.join(fa_src, "LICENSE"), "LICENSE"))
    out.append((os.path.join(fa_src, "AUTHORS"), "AUTHORS"))
    out.append((os.path.join(fa_src, "csrc", "cutlass", "LICENSE.txt"), os.path.join("csrc", "cutlass", "LICENSE.txt")))
    missing = [s for s, _ in out if not os.path.isfile(s)]
    if missing or not os.path.isdir(hopper) or not os.path.isdir(inc):
        sys.exit(f"upstream checkout incomplete under {fa_src}: missing {missing[:5] or 'hopper/ or csrc/cutlass/include'}")
    return sorted(out, key=lambda t: t[1].replace(os.sep, "/"))


def git_head(path):
    try:
        r = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        top = subprocess.run(["git", "-C", path, "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
        if os.path.realpath(top.stdout.strip()) != os.path.realpath(path):
            return None            # not the root of its own repository (for example a plain directory inside another one)
        return r.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def check_pins(fa_src):
    for path, pin, what in ((fa_src, FA_COMMIT, "flash-attention"), (os.path.join(fa_src, "csrc", "cutlass"), CUTLASS_COMMIT, "cutlass")):
        head = git_head(path)
        if head is None:
            print(f"note: {what} at {path} is not a git checkout; its revision was not checked (the manifest check still applies)")
        elif head != pin:
            sys.exit(f"{what} checkout is at {head}, expected the pinned {pin}")
        else:
            print(f"{what}: at the pinned commit {pin[:12]}")


def read_manifest():
    entries = {}
    with open(MANIFEST, encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                digest, rel = line.rstrip("\n").split("  ", 1)
                entries[rel] = digest
    return entries


def tree_files():
    out = {}
    for dirpath, dirnames, filenames in os.walk(DEST):
        dirnames.sort()
        for name in filenames:
            p = os.path.join(dirpath, name)
            out[os.path.relpath(p, DEST).replace(os.sep, "/")] = p
    return out


def do_copy(fa_src):
    check_pins(fa_src)
    items = plan(fa_src)
    if os.path.lexists(DEST):
        if os.path.isdir(DEST) and not os.path.islink(DEST):
            shutil.rmtree(DEST)
        else:
            os.remove(DEST)
    lines = []
    for src, rel in items:
        dst = os.path.join(DEST, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o644)
        lines.append(f"{sha256(dst)}  {rel.replace(os.sep, '/')}\n")
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        f.write("# sha256 of every file under third_party/flash-attention/ (paths relative to that directory).\n")
        f.write(f"# flash-attention {FA_COMMIT}; cutlass {CUTLASS_COMMIT}.  Written by tools/vendor_hopper_headers.py.\n")
        f.writelines(lines)
    print(f"copied {len(items)} files into {os.path.relpath(DEST, ROOT)}; manifest: {os.path.relpath(MANIFEST, ROOT)}")


def do_check(fa_src):
    entries = read_manifest()
    files = tree_files()
    problems = []
    for rel in sorted(set(entries) - set(files)):
        problems.append(f"missing from the tree: {rel}")
    for rel in sorted(set(files) - set(entries)):
        problems.append(f"not in the manifest: {rel}")
    for rel in sorted(set(entries) & set(files)):
        if sha256(files[rel]) != entries[rel]:
            problems.append(f"digest differs from the manifest: {rel}")
    if fa_src:
        check_pins(fa_src)
        upstream = {rel.replace(os.sep, "/"): src for src, rel in plan(fa_src)}
        for rel in sorted(set(upstream) ^ set(entries)):
            problems.append(f"file set differs from upstream: {rel}")
        for rel in sorted(set(upstream) & set(entries)):
            if sha256(upstream[rel]) != entries[rel]:
                problems.append(f"upstream bytes differ from the manifest: {rel}")
    for p in problems[:40]:
        print("PROBLEM:", p)
    print(f"{len(entries)} manifest entries, {len(files)} files in the tree, {len(problems)} problems"
          + (" (compared with upstream)" if fa_src else ""))
    return not problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fa-src", help="flash-attention checkout at the pinned commit, CUTLASS submodule initialised")
    ap.add_argument("--check", action="store_true", help="verify instead of copying")
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if do_check(a.fa_src) else 1)
    if not a.fa_src:
        ap.error("--fa-src is required unless --check is given")
    do_copy(a.fa_src)
    sys.exit(0 if do_check(a.fa_src) else 1)


if __name__ == "__main__":
    main()
