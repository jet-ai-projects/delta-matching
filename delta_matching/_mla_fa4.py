"""Compile the two MLA specializations against the pinned FA4 sources."""

from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from threading import Lock

import torch


# Both preimages and results are fixed so a different FA4 checkout cannot
# silently compile a different ABI or attention kernel.
_SOURCES = {
    "replay": (
        "flash_bwd_mla_sm100", "FlashAttentionSparseMLABackwardSm100", "_mla_replay_sm100.patch",
        "7f4e2a278bf0dd8970dcc4f5dbb80e07072577977f5bc934118c4deaab5ffc6a",
        "638131eac835e38e5c1c1d159eef82c32d9dbc8e85ece334dd4f3520b2ce0318",
    ),
    "dq": (
        "flash_bwd_mla_dq_dqv_sm100_h64", "dQdQvGemmKernelH64", "_mla_dq_sm100.patch",
        "1ad17d9e74e5e2761029c891b61824906830a11b9106f72bd2b9bc9f97717e89",
        "4b9aa86d8a622c92acffeb3876226be3572c5079eed01c4437ca9495afedcd60",
    ),
}
_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@")
_compile_lock = Lock()
_kernels = {}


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


@lru_cache(maxsize=2)
def _source_class(kind):
    module_name, class_name, patch_name, original_sha, result_sha = _SOURCES[kind]
    original = import_module(f"flash_attn.cute.{module_name}")
    source = Path(original.__file__).read_bytes()
    if sha256(source).hexdigest() != original_sha:
        raise RuntimeError(f"Sparse MLA requires the pinned FA4 source for {module_name}")
    patch = Path(__file__).with_name(patch_name).read_text(encoding="utf-8")
    modified = _apply_patch(source.decode(), patch)
    if sha256(modified.encode()).hexdigest() != result_sha:
        raise RuntimeError(f"Sparse MLA patch failed validation for {module_name}")

    # CuTe reads the source of decorated functions during compilation.
    # Keep the isolated source file alive for the lifetime of the cached class.
    directory = TemporaryDirectory(prefix="dm-mla-")
    path = Path(directory.name) / "kernel.py"
    path.write_text(modified, encoding="utf-8")
    spec = spec_from_file_location(f"_delta_matching_mla_{kind}", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[spec.name]
        directory.cleanup()
        raise
    return getattr(module, class_name), directory


def _kernel(kind, args, device, width, causal=False, packed=False):
    from flash_attn.cute import interface as fa4

    key = kind, device, width, causal, packed
    kernel = _kernels.get(key)
    if kernel is not None:
        return kernel
    with _compile_lock:
        kernel = _kernels.get(key)
        if kernel is not None:
            return kernel
        cls, _ = _source_class(kind)
        if kind == "replay":
            operator = cls(is_causal=causal, topk_length=width, qhead_per_kvhead=64, nheads_kv=1,
                           has_seqused_q=False, disable_bitmask=False, recompute_P=True)
        else:
            operator = cls(acc_dtype=fa4.Float32, nheads=64, head_dim_k=0, head_dim_v=512, top_k=width)
        typed = [fa4.to_cute_tensor(value) if isinstance(value, torch.Tensor) else value for value in args]
        kernel = fa4.cute.compile(
            operator, *typed, fa4.cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=fa4._compile_options(cls.ptxas_options),
        )
        _kernels[key] = kernel
        return kernel


def _bytes(tensor):
    # TVM-FFI accepts the FP8 operands as byte tensors.
    return tensor.view(torch.uint8)


def replay_gradient(q_bf16, q8, c8, packet, indices, dc, ds8, delta, ds_scale, lse_log2, weights, scale, causal, packed):
    # The pinned dispatch retains dtype-only BF16 Q/dO arguments. G8 and Q8
    # for both score GEMMs come from the interleaved packet.
    args = (q_bf16, c8.unsqueeze(2), q_bf16, None, dc, ds8, indices, scale, None, delta,
            None, None, lse_log2, None, None, None, None, None, q8, q8, packet, weights, ds_scale)
    replay = _kernel("replay", args, q8.device, indices.size(-1), causal, packed)
    replay(q_bf16, _bytes(args[1]), q_bf16, None, dc, _bytes(ds8), *args[6:18],
           _bytes(q8), _bytes(q8), _bytes(packet), weights, ds_scale)


def query_gradient(ds8, ds_scale, c8, c_scale, indices, dq, gain):
    args = ds8, None, c8, None, dq, indices, None, None, ds_scale, c_scale, gain
    kernel = _kernel("dq", args, ds8.device, ds8.size(-1))
    kernel(_bytes(ds8), None, _bytes(c8), *args[3:])
