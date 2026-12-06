from importlib.metadata import PackageNotFoundError, version
from unittest.mock import patch

import pytest
import torch

from delta_matching.mla import _FA4_VERSION, absorb_query, expand_value, sparse_mla, sparse_mla_reference


@pytest.fixture
def mla_runtime():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    try:
        installed = version("flash-attn-4")
    except PackageNotFoundError:
        installed = None
    if installed != _FA4_VERSION:
        pytest.skip(f"requires flash-attn-4=={_FA4_VERSION}")


def _oracle(q, k, v, indices, scale, causal):
    batches = []
    for b in range(q.size(0)):
        rows = []
        for i in range(q.size(1)):
            valid = [j for j in indices[b, i].tolist()
                     if 0 <= j < k.size(1) and (not causal or j <= i + k.size(1) - q.size(1))]
            if valid:
                scores = torch.einsum("hd,thd->ht", q[b, i], k[b, valid]) * scale
                rows.append(torch.einsum("ht,thd->hd", scores.softmax(-1), v[b, valid]))
            else:
                rows.append(torch.zeros_like(v[b, 0]))
        batches.append(torch.stack(rows))
    return torch.stack(batches)


@pytest.mark.parametrize("causal", [False, True])
def test_sparse_mla_matches_expanded_values_and_gradients(causal):
    rng = torch.Generator().manual_seed(729)
    q, latent, wk, wv = [
        torch.randn(shape, dtype=torch.float64, generator=rng).requires_grad_()
        for shape in ((2, 4, 3, 2), (2, 3, 5), (3, 2, 5), (3, 4, 5))
    ]
    indices = torch.tensor([[[0, -1, 9], [0, 0, 1], [0, 1, 2], [2, -1, 0]],
                            [[-1, -1, -1], [1, 0, 2], [2, 2, 0], [0, 1, -1]]], dtype=torch.int32)
    scale = 0.2
    expanded_k = torch.einsum("bkr,hdr->bkhd", latent, wk)
    expanded_v = torch.einsum("bkr,hdr->bkhd", latent, wv)
    expected = _oracle(q, expanded_k, expanded_v, indices, scale, causal)
    absorbed = sparse_mla_reference(absorb_query(q, wk), latent, indices, softmax_scale=scale,
                                    causal=causal, query_chunk=2)
    actual = expand_value(absorbed, wv)
    torch.testing.assert_close(actual, expected)
    assert not actual[1, 0].any()
    if causal:
        assert not actual[:, 0].any()
    upstream = torch.randn(actual.shape, dtype=torch.float64, generator=rng)
    variables = q, latent, wk, wv
    expected_grads = torch.autograd.grad(expected, variables, upstream)
    actual_grads = torch.autograd.grad(actual, variables, upstream)
    for a, b in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(a, b)


def test_empty_rows_and_single_input_gradient():
    q = torch.randn(1, 2, 3, 4)
    latent = torch.randn(1, 2, 4, requires_grad=True)
    indices = torch.full((1, 2, 3), -1, dtype=torch.int64)
    output = sparse_mla_reference(q, latent, indices)
    assert not output.any()
    output.sum().backward()
    assert not latent.grad.any()


def test_sparse_mla_accepts_unaligned_contiguous_indices(mla_runtime):
    rng = torch.Generator(device="cuda").manual_seed(729)
    q = torch.randn((1, 9, 64, 512), generator=rng, device="cuda", dtype=torch.bfloat16).requires_grad_()
    latent = torch.randn((1, 17, 512), generator=rng, device=q.device, dtype=q.dtype).requires_grad_()
    dout = torch.randn(q.shape, generator=rng, device=q.device, dtype=q.dtype)
    storage = torch.full((1 + 9 * 128,), -1, device=q.device, dtype=torch.int32)
    selected = storage[1:].view(1, 9, 128)
    selected[..., :5] = torch.randint(0, 17, (1, 9, 5), generator=rng, device=q.device, dtype=torch.int32)
    assert selected.is_contiguous() and selected.data_ptr() % 16

    def run(indices):
        output = sparse_mla(q, latent, indices, query_chunk=7, accumulation="fp32")
        return output, *torch.autograd.grad(output, (q, latent), dout)

    for result, expected in zip(run(selected), run(selected.clone()), strict=True):
        torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("context,causal,cta_override", [(65, True, None), (19, True, None), (19, False, "0")])
def test_sparse_mla_matches_encoded_reference(mla_runtime, monkeypatch, context, causal, cta_override):
    from delta_matching.mla_quant import quantize_e4m3

    if cta_override is not None:
        monkeypatch.setenv("FLASH_ATTENTION_MLA_1CTA", cta_override)

    rng = torch.Generator(device="cuda").manual_seed(729)
    q = torch.randn((1, 33, 64, 512), generator=rng, device="cuda", dtype=torch.bfloat16).requires_grad_()
    latent = torch.randn((1, context, 512), generator=rng, device=q.device, dtype=q.dtype).requires_grad_()
    dout = torch.randn(q.shape, generator=rng, device=q.device, dtype=q.dtype)
    indices = torch.randint(0, context, (1, 33, 19), generator=rng, device=q.device, dtype=torch.int32)
    indices[:, :1] = -1
    indices[:, -1, :4] = torch.tensor([0, 0, context, -3], device=q.device, dtype=indices.dtype)

    encoded = []
    for operand in (q, latent, dout):
        codes, scale = quantize_e4m3(operand.detach(), power_of_two=True)
        encoded.append(codes.float() * scale)
    rq, rc, rdout = encoded
    rq.requires_grad_()
    rc.requires_grad_()
    ref = sparse_mla_reference(rq, rc, indices, causal=causal)
    expected = (ref, *torch.autograd.grad(ref, (rq, rc), rdout))
    actual = sparse_mla(q, latent, indices, causal=causal, query_chunk=7)
    dq, dc = torch.autograd.grad(actual, (q, latent), dout)

    empty_prefix = max(1, q.size(1) - context) if causal else 1
    assert not actual[:, :empty_prefix].count_nonzero()
    assert not dq[:, :empty_prefix].count_nonzero()
    for result, reference, tolerance in zip((actual, dq, dc), expected, (0.025, 0.04, 0.035), strict=True):
        relative_l2 = (result.float() - reference).norm() / reference.norm()
        assert relative_l2 < tolerance


def test_sparse_mla_retries_latent_gradient_on_fp16_overflow(mla_runtime):
    from delta_matching import _mla_replay

    # Every query contributes to the same latent. Normalization alone leaves
    # this 256 * 64 * 6 accumulation above the FP16 range.
    q = torch.zeros((1, 256, 64, 512), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    latent = torch.zeros((1, 1, 512), dtype=q.dtype, device=q.device, requires_grad=True)
    indices = torch.zeros((1, 256, 1), dtype=torch.int32, device=q.device)
    dout = torch.full_like(q, 6)
    with patch.object(_mla_replay, "replay_gradient", wraps=_mla_replay.replay_gradient) as launch:
        output = sparse_mla(q, latent, indices, causal=False)
        dq, dc = torch.autograd.grad(output, (q, latent), dout)

    assert [call.args[-1] for call in launch.call_args_list] == [True, False]
    assert torch.equal(output, torch.zeros_like(output))
    assert torch.equal(dq, torch.zeros_like(dq))
    assert torch.equal(dc, torch.full_like(dc, 98304))


def test_sparse_mla_uses_fp32_for_frequently_repeated_keys(mla_runtime):
    from delta_matching import _mla_replay

    q = torch.zeros((1, 1025, 64, 512), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    latent = torch.zeros((1, 2, 512), dtype=q.dtype, device=q.device, requires_grad=True)
    indices = torch.zeros((1, 1025, 4), dtype=torch.int32, device=q.device)
    indices[:, -1].fill_(1)
    dout = torch.full_like(q, 2 ** -10)
    dout[:, -1].fill_(1)

    # A hot key receives 4096 equal updates. A finite FP16 sum can stop
    # increasing after 2048 of these, so require the FP32 route directly.
    with patch.object(_mla_replay, "replay_gradient", wraps=_mla_replay.replay_gradient) as launch:
        output = sparse_mla(q, latent, indices, causal=False)
        dq, dc = torch.autograd.grad(output, (q, latent), dout)

    assert [call.args[-1] for call in launch.call_args_list] == [False]
    assert torch.equal(dq, torch.zeros_like(dq))
    assert torch.equal(dc, torch.full_like(dc, 64))
