"""Native SM100 replay and compact dQ for certified grouped sparse MLA."""

from functools import lru_cache
from threading import Lock

import torch

from ._mla_fa4 import _bytes, _load


_WIDTH = 2176
# Stored patched FA4 sources in _mla_kernels/ (see _mla_fa4.py) and their pinned digests.
_SOURCES = {
    "replay": ("FlashAttentionSparseMLABackwardSm100", "981af9e20a8a379173293083e9a1e6c1984506890b250900d901ffc8fec0a71e"),
    "packed": ("FlashAttentionSparseMLABackwardSm100", "372c4d78a7d7b8f88266490f8e168448adc964130aaa5744f1b8d636b61cca28"),
    "dq": ("dQdQvGemmKernelH64", "1e219b2fae53652edd2b0c7955ed0285afd7810e041b3a26b9b870867264e345"),
}
_compile_lock = Lock()
_kernels = {}


@lru_cache(maxsize=len(_SOURCES))
def _source_class(kind):
    class_name, digest = _SOURCES[kind]
    return _load(f"_delta_matching_mla_grouped_{kind}", class_name, digest)


def _kernel(kind, args, device, banks=1):
    from delta_matching._fa4 import interface as fa4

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
