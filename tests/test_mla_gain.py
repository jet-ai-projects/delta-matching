from importlib.metadata import PackageNotFoundError, version

import pytest
import torch

from delta_matching.mla import _FA4_VERSION, sparse_mla


@pytest.mark.parametrize("accumulation", ["fp16", "fp32"])
def test_sparse_mla_restores_gain_before_casting_dq(accumulation):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    try:
        installed = version("flash-attn-4")
    except PackageNotFoundError:
        installed = None
    if installed != _FA4_VERSION:
        pytest.skip(f"requires flash-attn-4=={_FA4_VERSION}")

    q = torch.zeros((1, 1, 64, 512), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    latent = q.new_zeros((1, 2, 512))
    latent[0, 1, 0] = 2.0**-70
    latent.requires_grad_()
    indices = torch.tensor([[[0, 1]]], device=q.device, dtype=torch.int32)
    dout = torch.zeros_like(q)
    dout[0, 0, 0, 0] = 2.0**125

    output = sparse_mla(q, latent, indices, causal=False, accumulation=accumulation)
    dq, dlatent = torch.autograd.grad(output, (q, latent), dout)

    expected_output = torch.zeros_like(output)
    expected_output[0, 0, :, 0] = 2.0**-71
    expected_dq = torch.zeros_like(dq)
    # A uniform two-key softmax gives dQ = 2**125 * (2**-70)**2 / 64.
    # Casting the normalized dQ before restoring gain rounds it to zero.
    expected_dq[0, 0, 0, 0] = 2.0**-21
    expected_dlatent = torch.zeros_like(dlatent)
    expected_dlatent[0, :, 0] = 2.0**124
    assert torch.equal(output, expected_output)
    assert torch.equal(dq, expected_dq)
    assert torch.equal(dlatent, expected_dlatent)
