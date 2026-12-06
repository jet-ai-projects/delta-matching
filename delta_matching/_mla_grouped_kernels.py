"""Native SM100 replay and compact dQ for certified grouped sparse MLA."""

from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock

import torch

from ._mla_fa4 import _SOURCES, _apply_patch, _bytes


_WIDTH = 2176
_REPLAY_PATCH = (
    "_mla_grouped_replay_sm100.patch",
    "2b7475022b61643a4b833387942857f4053b80a5533b0e36d99ea13e72be361d",
)
_PATCHES = {
    "replay": (_REPLAY_PATCH,),
    "packed": (_REPLAY_PATCH, (
        "_mla_grouped_packed_sm100.patch",
        "848ffae48a8f393e802b93ebd45d01d35f8081bf5a1b5809f35724a70e5b894e",
    )),
    "dq": ((
        "_mla_grouped_dq_sm100.patch",
        "f81a96df9c1a46e67d98ce3456cecba5760de9b55d6a082a59cc294e32b3123e",
    ),),
}
_compile_lock = Lock()
_kernels = {}


@lru_cache(maxsize=len(_PATCHES))
def _source_class(kind):
    base = "dq" if kind == "dq" else "replay"
    module_name, class_name, _, original_sha, _ = _SOURCES[base]
    original = import_module(f"flash_attn.cute.{module_name}")
    source = Path(original.__file__).read_bytes()
    if sha256(source).hexdigest() != original_sha:
        raise RuntimeError(f"Grouped sparse MLA requires the pinned FA4 source for {module_name}")

    modified = source.decode()
    for patch_name, digest in _PATCHES[kind]:
        patch = Path(__file__).with_name(patch_name).read_text(encoding="utf-8")
        modified = _apply_patch(modified, patch)
        if sha256(modified.encode()).hexdigest() != digest:
            raise RuntimeError(f"Grouped sparse MLA patch failed validation for {patch_name}")

    # CuTe reads Python source while compiling. The cache keeps its
    # TemporaryDirectory alive along with the patched class.
    directory = TemporaryDirectory(prefix="dm-mla-grouped-")
    path = Path(directory.name) / "kernel.py"
    path.write_text(modified, encoding="utf-8")
    spec = spec_from_file_location(f"_delta_matching_mla_grouped_{kind}", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[spec.name]
        directory.cleanup()
        raise
    return getattr(module, class_name), directory


def _kernel(kind, args, device, banks=1):
    from flash_attn.cute import interface as fa4

    key = kind, device, banks
    kernel = _kernels.get(key)
    if kernel is not None:
        return kernel
    with _compile_lock:
        kernel = _kernels.get(key)
        if kernel is not None:
            return kernel
        cls, _ = _source_class(kind)
        if kind == "dq":
            operator = cls(acc_dtype=fa4.Float32, nheads=64, head_dim_k=0, head_dim_v=512, top_k=_WIDTH)
        else:
            options = dict(is_causal=True, topk_length=_WIDTH, qhead_per_kvhead=64, nheads_kv=1,
                           has_seqused_q=False, disable_bitmask=False, recompute_P=True)
            if kind == "packed":
                options["dlatent_banks"] = banks
            operator = cls(**options)
        typed = [fa4.to_cute_tensor(value) if isinstance(value, torch.Tensor) else value for value in args]
        kernel = fa4.cute.compile(
            operator, *typed, fa4.cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=fa4._compile_options(cls.ptxas_options),
        )
        _kernels[key] = kernel
        return kernel


def replay(q_bf16, q8, c8, packet, indices, acc, ds8, delta, ds_scale, lse2, weights, scale, packed, banks=1):
    """Replay a certified causal slab and accumulate key/value gradients."""
    if indices.size(-1) != _WIDTH or banks not in (1, 2) or (not packed and banks != 1):
        raise ValueError("Grouped replay requires 2176 slots and banks consistent with its accumulation")
    c8 = c8.unsqueeze(2)
    # Keep the original FA4 ABI placeholders. The Q and dO contractions
    # both consume the interleaved FP8 packet.
    args = (q_bf16, c8, q_bf16, None, acc, ds8, indices, scale, None, delta, None, None,
            lse2, None, None, None, None, None, q8, q8, packet, weights, None, ds_scale)
    kernel = _kernel("packed" if packed else "replay", args, q8.device, banks)
    kernel(q_bf16, _bytes(c8), q_bf16, None, acc, _bytes(ds8), *args[6:18],
           _bytes(q8), _bytes(q8), _bytes(packet), weights, None, ds_scale)


def query_gradient(ds8, ds_scale, c8, c_scale, indices, dq, gain):
    """Compute dQ from grouped dS with gain restored before BF16 rounding."""
    if indices.size(-1) != _WIDTH:
        raise ValueError("Grouped dQ requires 2176 slots")
    args = ds8, None, c8, None, dq, indices, None, None, ds_scale, c_scale, gain
    kernel = _kernel("dq", args, ds8.device)
    kernel(_bytes(ds8), None, _bytes(c8), *args[3:])
