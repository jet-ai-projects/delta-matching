"""Selector checks and exact packed-accumulation routing for grouped MLA."""

import torch
import triton
import triton.language as tl


_GROUP_SIZE = 4
_GROUPS = 512
_PREFIX_WIDTH = _GROUPS * _GROUP_SIZE
_LOGICAL_WIDTH = _PREFIX_WIDTH + _GROUP_SIZE - 1
_WIDTH = 2176


@triton.jit
def _check_groups(indices, invalid, width: tl.constexpr, prefix: tl.constexpr,
                  groups: tl.constexpr, group_size: tl.constexpr):
    row = tl.program_id(0)
    visible = row + 1
    base_ptr = indices + row.to(tl.int64) * width
    group = tl.arange(0, groups)
    lane = tl.arange(0, group_size)
    ids = tl.load(base_ptr + group[:, None] * group_size + lane[None, :])
    first = tl.sum(tl.where(lane[None, :] == 0, ids, 0), axis=1)
    live = group < visible // group_size
    valid_base = (first >= 0) & (first <= visible - group_size) & (first % group_size == 0)
    expected = tl.where(live[:, None], first[:, None] + lane[None, :], -1)
    invalid_group = tl.max((live & ~valid_base).to(tl.int32), axis=0)
    invalid_id = tl.max(tl.max((ids != expected).to(tl.int32), axis=1), axis=0)

    tail_slot = tl.arange(0, width - prefix)
    tail = tl.load(base_ptr + prefix + tail_slot)
    tail_first = visible // group_size * group_size
    expected_tail = tl.where(tail_slot < visible % group_size, tail_first + tail_slot, -1)
    invalid_tail = tl.max((tail != expected_tail).to(tl.int32), axis=0)
    if invalid_group | invalid_id | invalid_tail:
        tl.atomic_or(invalid, 1, sem="relaxed")


def _is_grouped_shape(indices, widths):
    return (
        indices.ndim == 3 and indices.size(0) == 1 and 0 < indices.size(1) < 2**31
        and indices.size(2) in widths and indices.is_cuda
        and indices.dtype == torch.int32 and indices.is_contiguous()
    )


def grouped_indices_invalid(indices):
    """Enqueue the selector check and return its CUDA invalid flag."""
    if not _is_grouped_shape(indices, (_WIDTH,)):
        raise ValueError("expected nonempty contiguous CUDA int32 indices with width 2176")
    with torch.cuda.device(indices.device):
        invalid = torch.zeros((), device=indices.device, dtype=torch.int32)
        _check_groups[(indices.size(1),)](indices, invalid, _WIDTH, _PREFIX_WIDTH, _GROUPS, _GROUP_SIZE)
    return invalid


def certify_grouped_indices(indices):
    """Check the physical selector layout for square causal grouped replay.

    A row has as many full groups as its causal prefix permits, capped at
    512 groups. Each selected group contains four consecutive aligned keys.
    Group order is arbitrary, and duplicate full groups are allowed. The
    incomplete final group occupies slots 2048 through 2050. All unused
    slots are -1. The caller also checks square causal attention.
    """
    if not _is_grouped_shape(indices, (_WIDTH,)):
        return False
    return not bool(grouped_indices_invalid(indices).item())


@triton.jit
def _count_group_banks(indices, counts, rows, width: tl.constexpr, groups: tl.constexpr,
                       group_size: tl.constexpr, bounds: tl.constexpr, buckets: tl.constexpr,
                       block: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    row = offset // groups
    group = offset % groups
    visible = row + 1
    first = tl.load(indices + row * width + group * group_size,
                    (row < rows) & (group < visible // group_size), other=-1)

    slab = tl.full((block,), 0, tl.int32)
    for boundary in tl.static_range(1, len(bounds) - 1):
        slab += (row >= bounds[boundary]).to(tl.int32)
    bank = tl.where(slab == 0, row % 2, slab + 1)
    table = counts + bank * buckets
    tl.atomic_add(table + first // group_size, 1, first >= 0, sem="relaxed")
    # Each full group increments every key in the bucket once. A causal
    # tail always includes its first key. Counting the tail once therefore
    # gives the exact maximum per-key count in that bucket.
    tl.atomic_add(table + visible // group_size, 1,
                  (group == 0) & (row < rows) & (visible % group_size != 0), sem="relaxed")


def grouped_hot_chunks(indices, bounds):
    """Mark slabs with a per-bank count above the FP16 routing limit.

    The first slab uses two independent parity banks. Later slabs use one
    bank each. The caller certifies the padded layout before passing either
    the padded tensor or its contiguous 2051-slot input.
    """
    from ._mla_replay import _HALF_EXACT_COUNT, _mark_hot_chunks

    bounds = tuple(bounds)
    if not _is_grouped_shape(indices, (_LOGICAL_WIDTH, _WIDTH)):
        raise ValueError("expected nonempty CUDA int32 grouped indices with width 2051 or 2176")
    rows, width = indices.shape[1:]
    if (len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != rows
            or any(left >= right for left, right in zip(bounds, bounds[1:]))):
        raise ValueError("expected increasing slab bounds covering all queries")
    buckets = triton.cdiv(rows, _GROUP_SIZE)
    banks = len(bounds)
    counts = torch.zeros((banks, buckets), device=indices.device, dtype=torch.int32)
    flags = torch.zeros(banks, device=indices.device, dtype=torch.int32)
    _count_group_banks[(triton.cdiv(rows * _GROUPS, 256),)](
        indices, counts, rows, width, _GROUPS, _GROUP_SIZE, bounds, buckets, 256,
    )
    _mark_hot_chunks[(banks, triton.cdiv(buckets, 2048))](counts, flags, buckets, _HALF_EXACT_COUNT, 2048)
    first, second, *rest = flags.tolist()
    return [bool(first or second), *(bool(flag) for flag in rest)]
