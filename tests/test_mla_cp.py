"""Run with `python -m pytest tests/test_mla_cp.py` on two visible SM100 GPUs."""

from datetime import timedelta
from importlib.metadata import PackageNotFoundError, version
from inspect import signature

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from delta_matching.mla import _FA4_VERSION, sparse_mla


_WORLD_SIZE = 2
_BLOCK_TOKENS = 65
_TOKENS = 2 * _WORLD_SIZE * _BLOCK_TOKENS
_QUERY_CHUNK = 47
_CANCELLATION_KEY = 2 * _BLOCK_TOKENS - 1


def _zigzag_positions(rank):
    front = rank * _BLOCK_TOKENS
    back = (2 * _WORLD_SIZE - 1 - rank) * _BLOCK_TOKENS
    offsets = torch.arange(_BLOCK_TOKENS)
    return torch.cat((front + offsets, back + offsets))


def _fixture():
    rng = torch.Generator().manual_seed(729)
    q, latent, dout = (
        (0.5 * torch.randn(shape, generator=rng)).to(torch.bfloat16)
        for shape in ((1, _TOKENS, 64, 512), (1, _TOKENS, 512), (1, _TOKENS, 64, 512))
    )
    # Force the global Q, latent and dO scales to differ from the local ones.
    q[0, _BLOCK_TOKENS, 0, 0] = 8
    latent[0, 0, 0] = 6
    dout[0, 2 * _BLOCK_TOKENS + 1, 0, 0] = 32

    pos = torch.arange(_TOKENS, dtype=torch.int32)
    zero = torch.zeros_like(pos)
    last = torch.full_like(pos, _TOKENS - 1)
    selected = torch.full((1, _TOKENS, 133), -1, dtype=torch.int32)
    selected[0, :, :10] = torch.stack(
        (zero, zero, pos, (pos - 1).clamp_min(0), pos // 2, last,
         (pos + _TOKENS // 2) % _TOKENS, (pos + 1) % _TOKENS, last + 1, torch.full_like(pos, -7)), dim=-1,
    )
    selected[0, :, -3:] = torch.stack((pos // 3, pos // 5, pos // 7), dim=-1)
    selected[:, pos % 17 == 5] = -1
    selected[0, 0] = -1
    selected[0, 0, :2] = torch.tensor([_TOKENS - 1, _TOKENS], dtype=selected.dtype)

    # One key receives 257 and -256 on different ranks. BF16 rounding on
    # the local updates would lose the unit before the collective sum.
    positive, negative = _TOKENS - 7, 2 * _BLOCK_TOKENS + 7
    selected.masked_fill_(selected == _CANCELLATION_KEY, -1)
    selected[0, [positive, negative]] = -1
    selected[0, [positive, negative], 0] = _CANCELLATION_KEY
    q[:, [positive, negative]] = 0
    latent[:, _CANCELLATION_KEY] = 0
    dout[:, [positive, negative]] = 0
    dout[0, positive, :16, 0] = 16
    dout[0, positive, 16, 0] = 1
    dout[0, negative, :16, 0] = -16
    return q, latent, dout, selected


def _worker(world_rank, rendezvous, accumulation):
    from delta_matching.mla import sparse_mla_cp

    device = torch.device("cuda", world_rank)
    torch.cuda.set_device(device)
    timeout = timedelta(minutes=4)
    dist.init_process_group("nccl", init_method=rendezvous, rank=world_rank,
                            world_size=_WORLD_SIZE, timeout=timeout, device_id=device)
    group = None
    try:
        # Reverse the subgroup so a world-rank-based implementation fails.
        ranks = list(range(_WORLD_SIZE))
        group_kwargs = {}
        if "sort_ranks" in signature(dist.new_group).parameters:
            ranks.reverse()
            group_kwargs["sort_ranks"] = False
        group = dist.new_group(ranks=ranks, backend="nccl", timeout=timeout, **group_kwargs)
        rank = dist.get_rank(group)
        assert ranks[rank] == world_rank
        positions = _zigzag_positions(rank)
        inputs = _fixture()
        q, latent, dout, selected = (tensor.index_select(1, positions).to(device) for tensor in inputs)
        q.requires_grad_()
        latent.requires_grad_()
        options = dict(softmax_scale=0.05, query_chunk=_QUERY_CHUNK, accumulation=accumulation)
        with pytest.raises(ValueError, match="even"):
            sparse_mla_cp(q[:, :-1], latent[:, :-1], selected[:, :-1], group=group, **options)
        out = sparse_mla_cp(q, latent, selected, group=group, **options)
        dq, dlatent = torch.autograd.grad(out, (q, latent), dout)

        order = torch.cat([_zigzag_positions(peer) for peer in range(_WORLD_SIZE)]).argsort().to(device)
        actual = []
        for local in (out, dq, dlatent):
            gathered = local.new_empty((_TOKENS, *local.shape[2:]))
            dist.all_gather_into_tensor(gathered, local.detach()[0].contiguous(), group=group)
            if rank == 0:
                actual.append(gathered.index_select(0, order).unsqueeze(0))

        # Finite upstream values produce opposite rank-local gradients
        # beyond the FP32 range. The owner's final gradient is zero.
        q = torch.zeros((1, 2, 64, 512), dtype=torch.bfloat16, device=device)
        latent = q.new_zeros((1, 2, 512), requires_grad=True)
        selected = torch.zeros((1, 2, 1), dtype=torch.int32, device=device)
        dout = torch.zeros_like(q)
        dout[:, :, :8, 0] = 2.0**125 if rank == 0 else -(2.0**125)
        out = sparse_mla_cp(q, latent, selected, group=group, **options)
        (dlatent,) = torch.autograd.grad(out, (latent,), dout)
        assert torch.equal(dlatent, torch.zeros_like(dlatent))

        if rank == 0:
            q, latent, dout, selected = (tensor.to(device) for tensor in inputs)
            q.requires_grad_()
            latent.requires_grad_()
            reference = sparse_mla(q, latent, selected, **options)
            reference_grads = torch.autograd.grad(reference, (q, latent), dout)
            pos = torch.arange(_TOKENS, device=device)[None, :, None]
            empty = ~((selected >= 0) & (selected <= pos)).any(-1)
            assert not actual[0][empty].count_nonzero()
            assert not actual[1][empty].count_nonzero()
            assert actual[2][0, _CANCELLATION_KEY, 0].item() == 1
            for name, result, expected, limit in zip(
                ("output", "dQ", "dlatent"), actual, (reference, *reference_grads), (1e-4, 1e-4, 5e-3), strict=True,
            ):
                assert result.shape == expected.shape and result.dtype == expected.dtype == torch.bfloat16
                expected = expected.detach().float()
                relative_l2 = ((result.float() - expected).norm() / expected.norm()).item()
                assert relative_l2 < limit, f"{name} relative L2 was {relative_l2:.6g}"

    finally:
        if group is not None:
            dist.destroy_process_group(group)
        dist.destroy_process_group()


@pytest.mark.parametrize("accumulation", ["fp16", "fp32"])
def test_sparse_mla_cp_matches_unsharded(tmp_path, accumulation):
    if not dist.is_available() or not dist.is_nccl_available():
        pytest.skip("requires NCCL")
    if torch.cuda.device_count() < _WORLD_SIZE or any(
        torch.cuda.get_device_capability(rank) != (10, 0) for rank in range(_WORLD_SIZE)
    ):
        pytest.skip("requires two SM100 GPUs")
    try:
        installed = version("flash-attn-4")
    except PackageNotFoundError:
        installed = None
    if installed != _FA4_VERSION:
        pytest.skip(f"requires flash-attn-4=={_FA4_VERSION}")
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(), accumulation), nprocs=_WORLD_SIZE, join=True)
