"""Compile the two MLA specializations from the stored, patched FA4 sources."""

from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from threading import Lock

import torch


# _mla_kernels/ holds FA4's sources with the sparse MLA patches applied, derived by tools/vendor_fa4.py from the
# pinned FA4 commit and tools/mla_patches/. Their digests are fixed so a different file cannot silently compile a
# different ABI or attention kernel.
_KERNEL_DIR = Path(__file__).absolute().parent / "_mla_kernels"
_SOURCES = {
    "replay": ("FlashAttentionSparseMLABackwardSm100", "4981182e2403ab5d907b83603dabb16fc16db086c560459660a956f088275865"),
    "dq": ("dQdQvGemmKernelH64", "b3775cb449d1980c79cc400f9e89edd1c83f60d581246d19462b136528fb1c2e"),
}
_compile_lock = Lock()
_kernels = {}


def _load(module_name, class_name, digest):
    """Load a stored kernel source as the module its kernel symbols name, and return the class and the file."""
    path = _KERNEL_DIR / f"{module_name}.py"
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Sparse MLA kernel source {path.name} does not match its pinned digest")
    # CuTe reads the source of decorated functions from this file during compilation.
    spec = spec_from_file_location(module_name, path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[spec.name]
        raise
    return getattr(module, class_name), path


@lru_cache(maxsize=2)
def _source_class(kind):
    class_name, digest = _SOURCES[kind]
    return _load(f"_delta_matching_mla_{kind}", class_name, digest)


def _kernel(kind, args, device, width, causal=False, packed=False):
    from delta_matching._fa4 import interface as fa4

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
