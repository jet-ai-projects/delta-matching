"""Exercise the grouped MLA dispatcher and its backward recovery paths."""

from importlib.metadata import PackageNotFoundError, version
from unittest.mock import patch

import pytest
import torch

from delta_matching.mla import _FA4_VERSION, sparse_mla


@pytest.fixture(autouse=True)
def _require_runtime():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    try:
        actual = version("flash-attn-4")
    except PackageNotFoundError:
        actual = None
    if actual != _FA4_VERSION:
        pytest.skip(f"requires flash-attn-4=={_FA4_VERSION}")


def _selectors(length, device="cuda"):
    # Complete aligned groups, followed by the short causal tail.
    visible = torch.arange(1, length + 1, device=device, dtype=torch.int32)[:, None]
    prefix = torch.arange(2048, device=device, dtype=torch.int32)[None, :]
    tail_start = visible // 4 * 4
    tail = tail_start + torch.arange(3, device=device, dtype=torch.int32)[None, :]
    return torch.cat((torch.where(prefix < tail_start, prefix, -1), torch.where(tail < visible, tail, -1)), dim=1)[None]


def _run(q, c, indices, grad, **kwargs):
    output = sparse_mla(q, c, indices, **kwargs)
    return output, *torch.autograd.grad(output, (q, c), grad)


def _relative(actual, reference):
    reference = reference.float()
    return (actual.float() - reference).norm() / reference.norm().clamp_min(1e-20)


def test_grouped_dispatch_and_fallback():
    length = 257
    rng = torch.Generator(device="cuda").manual_seed(490)
    q = torch.randn((1, length, 64, 512), device="cuda", dtype=torch.bfloat16, generator=rng, requires_grad=True)
    c = torch.randn((1, length, 512), device="cuda", dtype=q.dtype, generator=rng, requires_grad=True)
    # A contiguous storage-offset view still needs alignment for TVM-FFI.
    grad = torch.randn(q.numel() + 1, device="cuda", dtype=q.dtype, generator=rng)[1:].view_as(q)
    assert grad.is_contiguous() and grad.data_ptr() % 16
    indices = _selectors(length)
    clean = _run(q, c, indices, grad, grouped=True, query_chunk=193, accumulation="fp32")
    assert type(clean[0].grad_fn).__name__ == "GroupedSparseMLABackward"
    general = _run(q, c, indices, grad, query_chunk=193, accumulation="fp32")
    assert torch.equal(clean[0], general[0])
    assert _relative(clean[1], general[1]) < 0.02
    assert _relative(clean[2], general[2]) < 0.06

    # A masked hole violates the complete four-token group contract.
    indices[0, -1, 1] = -1
    fallback = _run(q, c, indices, grad, grouped=True, query_chunk=193, accumulation="fp32")
    expected = _run(q, c, indices, grad, query_chunk=193, accumulation="fp32")
    assert type(fallback[0].grad_fn).__name__ == "SparseMLABackward"
    assert torch.equal(fallback[0], expected[0]) and torch.equal(fallback[1], expected[1])
    # FP32 atomics can change BF16 rounding when the reduction order changes.
    assert _relative(fallback[2], expected[2]) < 1e-3


def test_grouped_uses_the_input_cuda_device():
    if torch.cuda.device_count() < 2 or torch.cuda.get_device_capability(1) != (10, 0):
        pytest.skip("requires two SM100 GPUs")
    with torch.cuda.device(0):
        q = torch.ones((1, 7, 64, 512), dtype=torch.bfloat16, device="cuda:1", requires_grad=True)
        c = torch.ones((1, 7, 512), dtype=q.dtype, device=q.device, requires_grad=True)
        out, dq, dc = _run(q, c, _selectors(7, q.device), torch.ones_like(q), grouped=True)
        assert type(out.grad_fn).__name__ == "GroupedSparseMLABackward"
        assert all(t.device == q.device and torch.isfinite(t).all() for t in (out, dq, dc))
        assert torch.cuda.current_device() == 0


@pytest.mark.parametrize("late_value,flags", [(6., 2), (8., 3)])
def test_grouped_replay_corrects_scale_and_overflow(late_value, flags):
    from delta_matching import _mla_grouped as grouped

    length = 2051
    q = torch.zeros((1, length, 64, 512), device="cuda", dtype=torch.bfloat16)
    c = torch.zeros((1, length, 512), device="cuda", dtype=q.dtype)
    q[..., 0], c[:, 0, 0] = 1, 256
    q.requires_grad_()
    c.requires_grad_()
    grad = torch.full_like(q, 6.)
    grad.view(-1)[-1] = late_value
    indices = _selectors(length)
    expected = _run(q, c, indices, grad, grouped=True, accumulation="fp32")
    observed = []
    original = grouped.verify_gradient_scales

    def verify(*args):
        status = original(*args)
        observed.append(status[0])
        return status

    with patch.object(grouped, "verify_gradient_scales", verify):
        actual = _run(q, c, indices, grad, grouped=True)
    assert observed == [flags]
    assert torch.equal(actual[0], expected[0]) and torch.equal(actual[1], expected[1])
    assert _relative(actual[2], expected[2]) < 1e-5
