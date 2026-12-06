"""Exercise the context-parallel graph boundary and native input layouts."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from delta_matching import context_parallel as cp
from delta_matching.core import blocks


def stand_in_native(monkeypatch, capability):
    monkeypatch.setattr(cp, "_capability", lambda tensor: capability)
    backend, _ = cp._backend(torch.empty(0, 0, 0, 128))
    hopper = capability == (9, 0)
    groups = []

    def encode(x, scale_block):
        batch, length, heads, _ = x.shape
        storage = x.transpose(1, 2).contiguous() if hopper else x.contiguous()
        codes = storage.to(torch.float8_e4m3fn)
        scales = torch.ones((batch, heads, length // scale_block), device=x.device, dtype=torch.float32)
        return codes, scales

    def prepare(q, k, v, scale, group, **options):
        groups.append(group)
        q_block, kv_block = blocks(q.shape[-1]) if hopper else (32, 32)
        codes, scales = encode(q, q_block)
        query = backend.Query(codes.transpose(1, 2) if hopper else codes, scales, **options)
        wire = (*encode(k, kv_block), *encode(v, kv_block))
        return query, tuple(t.view(torch.uint8) for t in wire)

    def decode(wire, k_end):
        operands = (t.view(torch.float8_e4m3fn) for t in wire[::2])
        return tuple((t.transpose(1, 2) if hopper else t)[:, :k_end].float() for t in operands)

    def forward(query, wire, q_start, k_end, causal):
        key, value = decode(wire, k_end)
        result = query.codes[:, q_start:].float() + key.mean() + value.mean()
        return result.bfloat16(), result[..., 0].transpose(1, 2).contiguous()

    def backward(state, wire, q_start, k_end, causal, lse, delta):
        dq = state.dout[:, q_start:].float() + state.query.codes[:, q_start:].float()
        dq = dq + delta.transpose(1, 2).unsqueeze(-1)
        return (dq.bfloat16(), *(part.bfloat16() for part in decode(wire, k_end)))

    monkeypatch.setattr(backend, "prepare", prepare)
    monkeypatch.setattr(backend, "forward_step", forward)
    monkeypatch.setattr(backend, "prepare_backward", lambda q, dout: SimpleNamespace(query=q, dout=dout))
    monkeypatch.setattr(backend, "delta_step", lambda *args: (args[-1], torch.ones_like(args[-1])))
    monkeypatch.setattr(backend, "backward_step", backward)
    return groups


def operands(width):
    generator = torch.Generator().manual_seed(1925)
    return tuple(torch.randn((1, 256, heads, width), dtype=torch.bfloat16, generator=generator).requires_grad_()
                 for heads in (4, 2, 2))


def output_and_grads(stage, inputs):
    out = stage(*inputs)
    return out, *torch.autograd.grad(out, inputs, torch.ones_like(out))


@pytest.mark.parametrize("capability", ((9, 0), (10, 0)))
@pytest.mark.parametrize("width", (128, 256))
def test_fullgraph_matches_eager_and_saves_encoded_state(monkeypatch, capability, width):
    groups = stand_in_native(monkeypatch, capability)
    inputs = operands(width)

    def attention(q, k, v):
        return cp.matched_attention(q, k, v)

    def policy(ctx, op, *args, **kwargs):
        if op == torch.ops.delta_matching._cp_matched_forward.default:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def stage(q, k, v):
        return checkpoint(attention, q, k, v, use_reentrant=False,
                          context_fn=partial(create_selective_checkpoint_contexts, policy))

    expected = output_and_grads(attention, inputs)
    actual = output_and_grads(torch.compile(stage, backend="aot_eager", fullgraph=True), inputs)
    assert groups == [None, None]
    assert all(torch.equal(got, ref) for got, ref in zip(actual, expected, strict=True))
    torch.library.opcheck(cp._compiled_forward, (*inputs, ""), test_utils=("test_schema", "test_faketensor"))


def test_fullgraph_preserves_ordered_attention_calls(monkeypatch):
    groups = stand_in_native(monkeypatch, (10, 0))
    inputs = operands(128)

    def stage(q, k, v):
        cp.matched_attention(q, k, v)
        return cp.matched_attention(q, k, v)

    output_and_grads(torch.compile(stage, backend="aot_eager", fullgraph=True), inputs)
    assert groups == [None, None]


@pytest.mark.skipif(not dist.is_available(), reason="requires torch.distributed")
def test_fullgraph_resolves_explicit_group_and_default_world(monkeypatch):
    fake_pg = pytest.importorskip("torch.testing._internal.distributed.fake_pg")
    groups = stand_in_native(monkeypatch, (10, 0))
    inputs = operands(128)
    dist.init_process_group("fake", store=fake_pg.FakeStore(), rank=0, world_size=1)
    try:
        subgroup = dist.new_group([0])

        def attention(q, k, v, group):
            return cp.matched_attention(q, k, v, group=group)

        compiled = torch.compile(attention, backend="aot_eager", fullgraph=True)
        for group in (subgroup, None):
            expected = output_and_grads(lambda *tensors: attention(*tensors, group), inputs)
            actual = output_and_grads(lambda *tensors: compiled(*tensors, group), inputs)
            assert all(torch.equal(got, ref) for got, ref in zip(actual, expected, strict=True))
        assert groups == [subgroup, subgroup, dist.group.WORLD, dist.group.WORLD]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                    reason="requires a Blackwell SM100 GPU")
@pytest.mark.parametrize("width", (128, 256))
def test_sm100_accepts_strided_head_dimension(width):
    generator = torch.Generator(device="cuda").manual_seed(1925)
    strided = tuple(
        torch.randn(1, 256, heads, 2 * width, device="cuda", dtype=torch.bfloat16,
                    generator=generator)[..., ::2].requires_grad_()
        for heads in (4, 2, 2)
    )
    dense = tuple(t.detach().contiguous().requires_grad_() for t in strided)
    actual = output_and_grads(cp.matched_attention, strided)
    expected = output_and_grads(cp.matched_attention, dense)
    assert all(torch.equal(got, ref) for got, ref in zip(actual, expected, strict=True))
