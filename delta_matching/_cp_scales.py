"""Decode the alternating UE8M0 K/V scale words produced by Delta-Matching."""

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack(words, key_scales, value_scales, count, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < count
    # Four scales per int32, with each K word followed by its V word.
    key_word = 2 * (index // 4)
    shift = 8 * (index % 4)
    key = tl.load(words + key_word, valid, other=0)
    value = tl.load(words + key_word + 1, valid, other=0)
    key = (((key >> shift) & 255) << 23).to(tl.float32, bitcast=True)
    value = (((value >> shift) & 255) << 23).to(tl.float32, bitcast=True)
    tl.store(key_scales + index, key, valid)
    tl.store(value_scales + index, value, valid)


def unpack_kv_scales(words):
    if words.dtype != torch.int32 or not words.is_contiguous() or words.shape[-1] % 2:
        raise ValueError("K/V scale words must be contiguous int32 in alternating pairs")
    shape = (*words.shape[:-1], words.shape[-1] * 2)
    keys = torch.empty(shape, device=words.device, dtype=torch.float32)
    values = torch.empty_like(keys)
    block = 256
    _unpack[(triton.cdiv(keys.numel(), block),)](words, keys, values, keys.numel(), block)
    return keys, values
