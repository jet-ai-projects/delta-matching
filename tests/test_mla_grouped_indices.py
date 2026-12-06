import pytest
import torch

from delta_matching._mla_grouped_indices import certify_grouped_indices, grouped_hot_chunks


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _indices(length):
    visible = torch.arange(1, length + 1, device="cuda", dtype=torch.int32)[:, None]
    prefix = torch.arange(2048, device="cuda", dtype=torch.int32)[None, :]
    tail = torch.arange(128, device="cuda", dtype=torch.int32)[None, :]
    full = visible // 4 * 4
    return torch.cat((torch.where(prefix < full, prefix, -1),
                      torch.where(tail < visible % 4, full + tail, -1)), dim=1).unsqueeze(0)


@pytest.mark.parametrize("row,slot,key", [(7, 0, 1), (7, 2, 3), (8, 0, 12), (8, 8, 4),
                                          (8, 2048, -1), (8, 2051, 0), (8, 2175, -2)])
def test_grouped_selector_rejects_invalid_layout(row, slot, key):
    ids = _indices(13)
    assert certify_grouped_indices(ids)
    ids[0, row, slot] = key
    assert not certify_grouped_indices(ids)


@pytest.mark.parametrize("width", [2051, 2176])
def test_grouped_hot_counts_use_exact_per_bank_limits(width):
    ids = _indices(4097)
    assert certify_grouped_indices(ids)
    # The first slab has 4,096 updates to key zero, split evenly by parity.
    assert grouped_hot_chunks(ids[..., :width].contiguous(), (0, 4096, 4097)) == [False, False]
    # The same key in a later slab receives its updates in a single bank.
    assert grouped_hot_chunks(ids[..., :width].contiguous(), (0, 4, 4097)) == [False, True]
    ids[0, 4094, 4:8] = ids[0, 4094, :4]
    assert certify_grouped_indices(ids)
    assert grouped_hot_chunks(ids[..., :width].contiguous(), (0, 4096, 4097)) == [True, False]
