import pytest
import torch

from delta_matching._cp_sm90 import _ops


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="requires a Hopper SM90 GPU",
)


@pytest.fixture
def operands():
    generator = torch.Generator(device="cuda").manual_seed(12)

    def codes(heads):
        return (torch.randn((1, 256, heads, 256), device="cuda", generator=generator) / 16).to(torch.float8_e4m3fn)

    return codes(2), codes(2), codes(1), codes(1)


def calls(codes, *, head_major=False):
    ops = _ops()
    rows = 128
    if head_major:
        codes = tuple(t.transpose(1, 2).contiguous().transpose(1, 2) for t in codes)
    dout, q, k, v = (t[:, rows:] for t in codes)
    qt, dot = (ops.twin_pi(t)[..., rows:] for t in (codes[1], codes[0]))
    lse = torch.zeros((1, 2, rows), device="cuda")
    qs = torch.ones((1, 2, rows // 64), device="cuda")
    ks = torch.ones((1, 1, rows // 32), device="cuda")
    prepass = (dout, q, k, v, lse, qs, ks, ks, qs, True)
    panel = (dout, q, k, v, lse, lse, qt, dot, qs, ks, ks, qs, 1 / 16, True, rows, rows)
    return {
        "prepass": (ops.delta_fp8_parts_cp_d256, prepass),
        "panel": (ops.bwd_fp8_panel_cp_d256, panel),
    }


def test_sliced_code_layouts(operands):
    seq_major = calls(operands)
    head_major = calls(operands, head_major=True)
    for name in seq_major:
        op, arguments = seq_major[name]
        expected = op(*arguments)
        actual = op(*head_major[name][1])
        for baseline, result in zip(expected, actual, strict=True):
            assert torch.isfinite(result).all()
            assert torch.equal(result, baseline)


@pytest.mark.parametrize(("route", "operand", "issue", "match"), [
    ("prepass", 1, "overlapping", "FP8 tensor map rows"),
    ("prepass", 4, "misaligned", "row statistics"),
    ("prepass", 4, "wrong_order", "row statistics"),
    ("prepass", 5, "missing_batch", "FP8 scales"),
    ("panel", 1, "overlapping", "FP8 tensor map rows"),
    ("panel", 6, "overlapping", "FP8 tensor map rows"),
    ("panel", 4, "misaligned", "row statistics"),
    ("panel", 5, "misaligned", "row statistics"),
    ("panel", 8, "missing_batch", "FP8 scales"),
])
def test_invalid_native_operands(operands, route, operand, issue, match):
    op, arguments = calls(operands)[route]
    arguments = list(arguments)
    tensor = arguments[operand]
    if issue == "overlapping":
        strides = list(tensor.stride())
        strides[2 if operand == 6 else 1] = 16
        arguments[operand] = tensor.as_strided(tensor.shape, strides)
    elif issue == "misaligned":
        arguments[operand] = tensor.new_empty(tensor.numel() + 1)[1:].view(tensor.shape)
    elif issue == "wrong_order":
        arguments[operand] = tensor.view(1, tensor.size(2), tensor.size(1))
    else:
        arguments[operand] = tensor[:0]
    with pytest.raises(RuntimeError, match=match):
        op(*arguments)
