from types import SimpleNamespace

import pytest
import torch

from delta_matching import _cp_ring, _cp_sm90, _cp_sm90_d128, _cp_sm90_rotate


@pytest.mark.parametrize("rank", range(4))
def test_direct_query_gradient_matches_the_ordered_ring(rank):
    block = 7
    heads = 6
    values = [torch.randn((1, 2 * block, heads, 8), generator=torch.Generator().manual_seed(step),
                          dtype=torch.bfloat16) for step in range(4)]
    lse = torch.zeros((1, heads, 2 * block))
    ring = SimpleNamespace(rank=rank, size=4, post=lambda payload, recv: (tuple(t.clone() for t in payload), ()))
    rows = _cp_ring._row_slices(lse, ring, block)
    steps = tuple((step, values[step], *_cp_ring._step_shape(step, rank, block)) for step in range(4))

    def backward_step(state, payload, q_start, k_end, causal, lse, delta, *, dq_sink=None):
        dq = payload[:, q_start:]
        if dq_sink is not None:
            destinations = dq_sink if isinstance(dq_sink, tuple) else (dq_sink,)
            assert all(out.dtype == torch.float32 for out in destinations)
            _cp_sm90._add_query_gradient(dq_sink, slice(None), slice(None), dq)
            dq = None
        return dq, payload[:, :k_end, :1].contiguous(), payload[:, :k_end, :1].neg().contiguous()

    backend = SimpleNamespace(backward_step=backward_step)
    expected = _cp_ring._backward(backend, None, steps, ring, rows, rows, None)
    actual = _cp_ring._backward(backend, None, steps, ring, rows, rows, None, direct_dq=True)
    for control, direct in zip(expected, actual, strict=True):
        assert torch.equal(control.bfloat16(), direct.bfloat16())


def test_long_context_rotation_balances_the_zigzag_roles():
    block = 262_144
    for physical in range(4):
        ring = SimpleNamespace(rank=physical, size=4)
        ranks = [_cp_sm90_rotate._rank(ring, role) for role in range(2)]
        assert ranks == [physical, (physical - 1) % 4]
        for rank in ranks:
            shapes = [_cp_ring._step_shape(step, rank, block) for step in range(4)]
            assert shapes[0] == (0, 2 * block, True)
            assert shapes[1:rank + 1] == [(0, block, False)] * rank
            assert shapes[rank + 1:] == [(block, 2 * block, False)] * (3 - rank)


def _native_d128_ops():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires a Hopper SM90 GPU")
    ops = _cp_sm90._ops()
    if not _cp_sm90_d128.native_available(ops):
        pytest.skip("requires the release Hopper D128 CP operators")
    return ops


def test_causal_d128_panel_rejects_unaligned_statistics():
    ops = _native_d128_ops()
    rows = 262_144
    fp8 = torch.float8_e4m3fn
    q = torch.empty((1, rows, 1, 128), device="cuda", dtype=fp8)
    twin = torch.empty((1, 1, 128, rows), device="cuda", dtype=fp8)
    stats = torch.empty((1, 1, rows), device="cuda", dtype=torch.float32)
    unaligned = torch.empty(rows + 1, device="cuda", dtype=torch.float32)[1:].view_as(stats)
    qs = torch.empty_like(stats[..., :rows // 128])
    ks = torch.empty_like(stats[..., :rows // 64])
    for lse, delta in ((unaligned, stats), (stats, unaligned)):
        with pytest.raises(RuntimeError, match="16-byte-aligned D128 LSE and delta"):
            ops._cp_d128_panel(q, q, q, q, lse, delta, twin, twin, twin, qs, ks, ks, qs,
                               128 ** -0.5, True, 32768, 50688)


def test_d128_packet_rejects_overlapping_tma_rows():
    ops = _native_d128_ops()
    rows, keys = 262_144, 131_072
    fp8 = torch.float8_e4m3fn
    q = torch.empty((1, rows, 1, 128), device="cuda", dtype=fp8)
    v = q[:, :keys]
    k = v.as_strided(v.shape, (keys * 16, 16, 128, 1))
    kt = torch.empty((1, 1, 128, keys), device="cuda", dtype=fp8)
    lse = torch.empty((1, 1, rows), device="cuda", dtype=torch.float32)
    qs = torch.empty_like(lse[..., :rows // 128])
    ks = torch.empty_like(lse[..., :keys // 64])
    with pytest.raises(RuntimeError, match="non-overlapping rows"):
        ops._cp_d128_packet(q, q, k, v, lse, lse, kt, qs, ks, ks, qs, 128 ** -0.5, 65536, 48640, True)
