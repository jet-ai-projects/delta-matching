from unittest.mock import Mock

import pytest
import torch


SCALE = 128 ** -0.5


def _shapes(q_tokens, k_tokens):
    return [(2, n, h, 128) for n, h in ((q_tokens, 8), (k_tokens, 2), (k_tokens, 2), (q_tokens, 8))]


@pytest.mark.parametrize("q_tokens,k_tokens", [(768, 384), (384, 768)])
def test_dq_tail_dispatch_uses_key_length(q_tokens, k_tokens, monkeypatch):
    import cutlass.cute as cute
    from delta_matching._fa4 import cache_utils
    from torch._subclasses.fake_tensor import FakeTensorMode

    from delta_matching.sm100 import attention_bwd_dq_convert_hd128_sm100 as tail
    from delta_matching.sm100 import bwd

    monkeypatch.setenv("FLASH_ATTENTION_NUM_SMS", "152")
    monkeypatch.setenv("DM_BWD_OPTS", "gloop,tconv")
    monkeypatch.setenv("DM_B6", "0")
    monkeypatch.delenv("DM_TCONV_OFF", raising=False)
    monkeypatch.setitem(bwd._ns, "_get_device_arch", lambda: 100)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(cache_utils, "CUTE_DSL_CACHE_ENABLED", False)
    monkeypatch.setattr(bwd, "_CACHES", {})
    monkeypatch.setattr(cute, "compile", Mock())
    convert = Mock()
    monkeypatch.setattr(tail, "convert_dq_tail", convert)

    with FakeTensorMode():
        q, k, v, dout = (torch.empty(shape, device="cuda", dtype=torch.float8_e4m3fn)
                         for shape in _shapes(q_tokens, k_tokens))
        qs, ks, vs, dos = (torch.empty(2, x.shape[2], x.shape[1] // 32, device="cuda")
                           for x in (q, k, v, dout))
        rows = torch.empty(2, 8, q_tokens, device="cuda")
        dq, dk, dv = bwd.dm_bwd_main(q, qs, k, ks, v, vs, dout, dos, rows, rows, False, SCALE)
    assert dq.shape == q.shape and dk.shape == dv.shape == k.shape
    convert.assert_called_once()
    assert convert.call_args.kwargs["seqlen_k"] == k_tokens


def test_dq_tail_launch_reuses_converter_for_different_key_lengths(monkeypatch):
    import cutlass

    from delta_matching.sm100 import attention_bwd_dq_convert_hd128_sm100 as tail

    launch = Mock()
    compile_converter = Mock(return_value=launch)
    monkeypatch.setattr(tail, "COMPILE_CACHE", {})
    monkeypatch.setattr(tail, "compile_converter", compile_converter)
    output = torch.empty(2, 384, 8, 128, dtype=torch.bfloat16)
    for k_tokens in (768, 128, None):
        tail.convert_dq_tail(None, None, output, SCALE, None, None, 100, cutlass.BFloat16,
                             128, 128, 128, 1, False, fake_mode=False, dm_causal=False,
                             dm_ctn=256, seqlen_k=k_tokens)
    compile_converter.assert_called_once()
    assert [call.args[-1] for call in launch.call_args_list] == [3, 1, 2]


def test_additive_pass0_reuses_lse_output(monkeypatch):
    from delta_matching.sm100 import pass0

    q, k, v, dout = (torch.empty(shape, dtype=torch.float8_e4m3fn) for shape in _shapes(384, 768))
    qs, ks, vs, dos = (torch.empty(2, x.shape[2], x.shape[1] // 32) for x in (q, k, v, dout))
    lse, numerator = (torch.empty(2, 8, 384) for _ in range(2))
    denominator = None

    def forward(*args, aux_tensors, **kwargs):
        nonlocal denominator
        assert len(aux_tensors) == 7 and aux_tensors[5] is lse
        denominator = aux_tensors[6]
        assert denominator.shape == numerator.shape
        return None, numerator

    def replay(tag, inputs, key, slow, *, cmp):
        assert cmp == [1, 2]
        return slow()

    monkeypatch.setenv("DM_B6", "0")
    monkeypatch.delenv("DM_P0_EXP", raising=False)
    monkeypatch.setattr(pass0, "compile_env", lambda: "")
    monkeypatch.setattr(pass0, "_variant", lambda _: (None, {}))
    monkeypatch.setattr(pass0, "bind_fa4_forward", lambda *args, **kwargs: forward)
    monkeypatch.setattr(pass0.launch_cache_sm100, "call", replay)
    num, den = pass0.dm_delta(q, qs, k, ks, v, vs, dout, dos, lse, False, return_parts=True)
    assert num is numerator and den is denominator


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                    reason="needs a Blackwell SM100 GPU")
@pytest.mark.parametrize("q_tokens,k_tokens", [(256, 128), (128, 256), (768, 384), (384, 768)])
def test_rectangular_native_d128_with_two_batch_items(q_tokens, k_tokens, monkeypatch):
    from delta_matching.sm100.bwd import dm_bwd_main
    from delta_matching.sm100.fwd import dm_fwd
    from delta_matching.sm100.pass0 import dm_delta
    from delta_matching.sm100.quant import kmean_fast, quant_rows

    generator = torch.Generator(device="cuda").manual_seed(512)
    q, k, v, dout = (torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
                     for shape in _shapes(q_tokens, k_tokens))
    q8, qs = quant_rows(q, prescale=SCALE)
    k8, ks = quant_rows(k, mean=kmean_fast(k))
    v8, vs = quant_rows(v)
    do8, dos = quant_rows(dout)
    inputs = (q8, qs, k8, ks, v8, vs, do8, dos)

    def run(operands):
        out, lse = dm_fwd(*operands[:6], False)
        num, den = dm_delta(*operands, lse, False, return_parts=True)
        delta = num / den.clamp_min(torch.finfo(den.dtype).tiny)
        direct = dm_delta(*operands, lse, False, config_override={"q_stage": 2})
        torch.testing.assert_close(delta, direct, rtol=2e-7, atol=2e-7)
        grads = dm_bwd_main(*operands, lse, delta, False, SCALE)
        return out, lse, num, den, *grads

    monkeypatch.setenv("DM_BWD_OPTS", "tconv")
    monkeypatch.delenv("DM_TCONV_OFF", raising=False)
    actual = run(inputs)
    assert [x.shape for x in actual] == [q.shape, (2, 8, q_tokens), (2, 8, q_tokens),
                                         (2, 8, q_tokens), q.shape, k.shape, v.shape]
    assert all(bool(torch.isfinite(x).all()) for x in actual)
    monkeypatch.setenv("DM_TCONV_OFF", "1")
    expected = run(inputs)
    assert all(torch.equal(x, y) for x, y in zip(actual, expected, strict=True))

    # Each batch item is independent even for a noncausal partial K cluster.
    for batch in range(2):
        item = run(tuple(x[batch:batch + 1].contiguous() for x in inputs))
        for x, y in zip(actual, item, strict=True):
            torch.testing.assert_close(x[batch:batch + 1], y)
