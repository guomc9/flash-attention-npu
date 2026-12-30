# Copyright (c) 2026, Minghua Shen.

"""Ascend 950 FA3 and FA4 forward/backward learnable_sink tests."""

import importlib
import math

import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")
if torch_npu.npu.device_count() == 0:
    pytest.skip("Ascend 950 sink tests require an Ascend NPU", allow_module_level=True)
if "Ascend950" not in torch_npu.npu.get_device_name():
    pytest.skip("Ascend 950 sink tests require Ascend 950", allow_module_level=True)

import flash_attn_npu_3  # noqa: E402
import flash_attn_npu_4  # noqa: E402


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float16:
        return 6e-3, 6e-3
    return 2.5e-2, 2.5e-2


def _lse_tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float16:
        return 2e-3, 2e-3
    return 8e-3, 8e-3


def _build_mask(sq: int, sk: int, causal: bool, window_size: tuple[int, int]) -> torch.Tensor:
    row = torch.arange(sq)[:, None] + sk - sq
    col = torch.arange(sk)[None, :]
    visible = torch.ones((sq, sk), dtype=torch.bool)
    if causal:
        visible &= col <= row
    if window_size[0] >= 0:
        visible &= col >= row - window_size[0]
    if window_size[1] >= 0:
        visible &= col <= row + window_size[1]
    return visible


def _sink_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor,
    dout: torch.Tensor | None = None,
    *,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    softmax_scale: float | None = None,
):
    """Exact CPU float64 forward and optional backward reference for BSND inputs."""
    need_bwd = dout is not None
    q_f = q.detach().cpu().double().requires_grad_(need_bwd)
    k_f = k.detach().cpu().double().requires_grad_(need_bwd)
    v_f = v.detach().cpu().double().requires_grad_(need_bwd)
    s_f = sink.detach().cpu().double().requires_grad_(need_bwd)

    b, sq, hq, dqk = q_f.shape
    sk, hkv = k_f.shape[1], k_f.shape[2]
    scale = (dqk**-0.5) if softmax_scale is None else float(softmax_scale)
    group = hq // hkv

    # [B, H, S, D]
    qh = q_f.transpose(1, 2)
    kh = k_f.transpose(1, 2).repeat_interleave(group, dim=1)
    vh = v_f.transpose(1, 2).repeat_interleave(group, dim=1)

    scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)
    visible = _build_mask(sq, sk, causal, window_size)
    scores = scores.masked_fill(~visible[None, None, :, :], float("-inf"))

    sink_col = s_f.view(1, hq, 1, 1).expand(b, hq, sq, 1)
    logits = torch.cat([scores, sink_col], dim=-1)
    lse = torch.logsumexp(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)[..., :-1]
    out = torch.matmul(probs, vh).transpose(1, 2)

    if not need_bwd:
        return out.detach(), lse.detach()
    dq, dk, dv, dsink = torch.autograd.grad(out, (q_f, k_f, v_f, s_f), dout.detach().cpu().double())
    return out.detach(), lse.detach(), dq.detach(), dk.detach(), dv.detach(), dsink.detach()


def _sink_varlen_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor,
    cu_q: list[int],
    cu_k: list[int],
    dout: torch.Tensor | None = None,
    *,
    seqused_q: list[int] | None = None,
    seqused_k: list[int] | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    softmax_scale: float | None = None,
):
    total_q, hq, dqk = q.shape
    total_k, hkv, _ = k.shape
    dv_dim = v.shape[-1]
    batch = len(cu_q) - 1

    out_ref = torch.zeros((total_q, hq, dv_dim), dtype=torch.float64)
    lse_ref = torch.zeros((hq, total_q), dtype=torch.float64)
    dq_ref = torch.zeros((total_q, hq, dqk), dtype=torch.float64)
    dk_ref = torch.zeros((total_k, hkv, dqk), dtype=torch.float64)
    dv_ref = torch.zeros((total_k, hkv, dv_dim), dtype=torch.float64)
    dsink_ref = torch.zeros((hq,), dtype=torch.float64)
    active_q = torch.zeros((total_q,), dtype=torch.bool)
    active_k = torch.zeros((total_k,), dtype=torch.bool)

    for bi in range(batch):
        qs, qe = cu_q[bi], cu_q[bi + 1]
        ks, ke = cu_k[bi], cu_k[bi + 1]
        uq = (qe - qs) if seqused_q is None else seqused_q[bi]
        uk = (ke - ks) if seqused_k is None else seqused_k[bi]
        if uq == 0:
            continue
        active_q[qs : qs + uq] = True
        if uk > 0:
            active_k[ks : ks + uk] = True
        if uk == 0:
            out_ref[qs : qs + uq] = 0.0
            lse_ref[:, qs : qs + uq] = sink.detach().cpu().double().view(hq, 1)
            continue

        qb = q[qs : qs + uq].unsqueeze(0)
        kb = k[ks : ks + uk].unsqueeze(0)
        vb = v[ks : ks + uk].unsqueeze(0)
        dob = None if dout is None else dout[qs : qs + uq].unsqueeze(0)
        res = _sink_attention_ref(
            qb,
            kb,
            vb,
            sink,
            dob,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            softmax_scale=softmax_scale,
        )
        if dout is None:
            ob, lb = res
        else:
            ob, lb, dqb, dkb, dvb, dsb = res
            dq_ref[qs : qs + uq] = dqb.squeeze(0)
            dk_ref[ks : ks + uk] = dkb.squeeze(0)
            dv_ref[ks : ks + uk] = dvb.squeeze(0)
            dsink_ref += dsb
        out_ref[qs : qs + uq] = ob.squeeze(0)
        lse_ref[:, qs : qs + uq] = lb.squeeze(0)

    if dout is None:
        return out_ref, lse_ref, active_q
    return out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref, active_q, active_k


def _call_dense(
    version: int,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    deterministic: bool = False,
    return_lse: bool = True,
):
    if version == 3:
        return flash_attn_npu_3.flash_attn_func(
            q,
            k,
            v,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            deterministic=deterministic,
            return_attn_probs=return_lse,
            learnable_sink=sink,
        )
    return flash_attn_npu_4.flash_attn_func(
        q,
        k,
        v,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        deterministic=deterministic,
        return_lse=return_lse,
        learnable_sink=sink,
    )


def _call_varlen(
    version: int,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q: int,
    max_k: int,
    sink: torch.Tensor | None,
    *,
    seqused_q: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    deterministic: bool = False,
    return_lse: bool = True,
):
    if version == 3:
        return flash_attn_npu_3.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            deterministic=deterministic,
            return_attn_probs=return_lse,
            learnable_sink=sink,
        )
    return flash_attn_npu_4.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        deterministic=deterministic,
        return_lse=return_lse,
        learnable_sink=sink,
    )


def _assert_close_f64(actual: torch.Tensor, ref: torch.Tensor, rtol: float, atol: float, name: str):
    actual_f64 = actual.detach().cpu().double()
    assert torch.isfinite(actual_f64).all(), f"{name} contains non-finite values"
    torch.testing.assert_close(actual_f64, ref, rtol=rtol, atol=atol, msg=f"{name} mismatch")


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("sink_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("deterministic", [False, True])
def test_sink_dense_core_dtypes_and_determinism(version, dtype, sink_dtype, deterministic):
    torch.manual_seed(101)
    b, sq, sk, hq, hkv, d = 2, 137, 149, 8, 2, 128
    q = (torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.35).requires_grad_()
    k = (torch.randn(b, sk, hkv, d, dtype=dtype, device="npu") * 0.35).requires_grad_()
    v = (torch.randn(b, sk, hkv, d, dtype=dtype, device="npu") * 0.35).requires_grad_()
    sink = torch.linspace(-2.0, 3.0, hq, dtype=sink_dtype, device="npu").requires_grad_()
    dout = torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.35

    out, lse = _call_dense(version, q, k, v, sink, causal=True, deterministic=deterministic)
    out.backward(dout)
    torch_npu.npu.synchronize()

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref = _sink_attention_ref(
        q, k, v, sink, dout, causal=True
    )
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    sink_rtol, sink_atol = _tol(sink_dtype if sink_dtype != torch.float32 else dtype)

    _assert_close_f64(out, out_ref, rtol, atol, "out")
    _assert_close_f64(lse, lse_ref, lse_rtol, lse_atol, "lse")
    _assert_close_f64(q.grad, dq_ref, rtol, atol, "dq")
    _assert_close_f64(k.grad, dk_ref, rtol, atol, "dk")
    _assert_close_f64(v.grad, dv_ref, rtol, atol, "dv")
    assert sink.grad.dtype == sink_dtype
    _assert_close_f64(sink.grad, dsink_ref, sink_rtol, sink_atol, "dsink")


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize(
    "case_id,shape,causal,window,softcap,extreme_sink",
    [
        # Fused short-Q GQA (qNBlockSize > 1 and multi-segment cross-group)
        ("gqa_fused_short_q", (2, 8, 256, 16, 4, 128, 128), False, (-1, -1), 0.0, False),
        ("gqa_fused_short_q_causal", (2, 6, 192, 16, 4, 128, 128), True, (-1, -1), 0.0, True),
        # Causal S_q > S_k empty prefix rows (O=0, LSE=sink)
        ("causal_empty_prefix", (2, 192, 96, 6, 2, 128, 128), True, (-1, -1), 0.0, True),
        # Sliding window with valid + invalid rows
        ("swa_mqa", (2, 256, 256, 6, 1, 128, 128), False, (32, 16), 0.0, False),
        ("swa_empty_rows", (1, 160, 64, 4, 2, 64, 64), False, (16, 0), 0.0, True),
        # Softcap + causal
        ("softcap_causal", (2, 144, 160, 4, 2, 128, 128), True, (-1, -1), 20.0, False),
        # D=256 causal & SWA
        ("d256_causal", (1, 192, 192, 4, 2, 256, 256), True, (-1, -1), 0.0, False),
        ("d256_swa", (1, 192, 192, 4, 2, 256, 256), False, (64, 32), 0.0, False),
        # D=512 dense & causal
        ("d512_dense", (1, 128, 128, 2, 2, 512, 512), False, (-1, -1), 0.0, False),
        ("d512_causal", (1, 128, 128, 2, 2, 512, 512), True, (-1, -1), 0.0, False),
        # Unaligned / odd head dimensions
        ("d72_unaligned", (2, 96, 112, 4, 2, 72, 72), False, (-1, -1), 0.0, False),
        ("d127_odd", (1, 80, 96, 4, 2, 127, 127), True, (-1, -1), 0.0, False),
        # Asymmetric / MLA head dims (qk=192, v=128)
        ("mla_192_128", (1, 144, 160, 4, 2, 192, 128), True, (-1, -1), 0.0, False),
    ],
)
def test_sink_dense_feature_matrix(
    version, deterministic, case_id, shape, causal, window, softcap, extreme_sink
):
    b, sq, sk, hq, hkv, dqk, dv = shape
    if deterministic and (dqk, dv) == (192, 128):
        pytest.skip("Ascend 950 deterministic MLA backward requires TND")
    if deterministic and (dqk > 256 or dv > 256):
        pytest.skip("Ascend 950 deterministic backward does not support head_dim > 256")
    torch.manual_seed(202)
    dtype = torch.bfloat16
    q = (torch.randn(b, sq, hq, dqk, dtype=dtype, device="npu") * 0.3).requires_grad_()
    k = (torch.randn(b, sk, hkv, dqk, dtype=dtype, device="npu") * 0.3).requires_grad_()
    v = (torch.randn(b, sk, hkv, dv, dtype=dtype, device="npu") * 0.3).requires_grad_()
    if extreme_sink:
        sink = torch.linspace(-8.0, 10.0, hq, dtype=torch.float32, device="npu").requires_grad_()
    else:
        sink = (torch.randn(hq, dtype=torch.float32, device="npu") * 1.5).requires_grad_()
    dout = torch.randn(b, sq, hq, dv, dtype=dtype, device="npu") * 0.3

    out, lse = _call_dense(
        version,
        q,
        k,
        v,
        sink,
        causal=causal,
        window_size=window,
        softcap=softcap,
        deterministic=deterministic,
    )
    out.backward(dout)
    torch_npu.npu.synchronize()

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref = _sink_attention_ref(
        q, k, v, sink, dout, causal=causal, window_size=window, softcap=softcap
    )
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    _assert_close_f64(out, out_ref, rtol, atol, f"{case_id} out")
    _assert_close_f64(lse, lse_ref, lse_rtol, lse_atol, f"{case_id} lse")
    _assert_close_f64(q.grad, dq_ref, rtol, atol, f"{case_id} dq")
    _assert_close_f64(k.grad, dk_ref, rtol, atol, f"{case_id} dk")
    _assert_close_f64(v.grad, dv_ref, rtol, atol, f"{case_id} dv")
    _assert_close_f64(sink.grad, dsink_ref, rtol, atol, f"{case_id} dsink")

    if causal and sq > sk:
        prefix = sq - sk
        assert torch.equal(out[:, :prefix], torch.zeros_like(out[:, :prefix]))
        expected_lse = sink.detach().float().view(1, hq, 1).expand(b, hq, prefix)
        torch.testing.assert_close(lse[:, :, :prefix], expected_lse, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_sink_bnsd_and_strided_sink_autograd(version, dtype, deterministic, causal):
    torch.manual_seed(303)
    b, sq, sk, hq, hkv, d = 2, 129, 145, 6, 2, 128
    q_bnsd = (torch.randn(b, hq, sq, d, dtype=dtype, device="npu") * 0.3).requires_grad_()
    k_bnsd = (torch.randn(b, hkv, sk, d, dtype=dtype, device="npu") * 0.3).requires_grad_()
    v_bnsd = (torch.randn(b, hkv, sk, d, dtype=dtype, device="npu") * 0.3).requires_grad_()
    sink_storage = torch.randn(hq * 2, dtype=torch.float32, device="npu").requires_grad_()
    sink_view = sink_storage[::2]
    assert not sink_view.is_contiguous()

    q_view = q_bnsd.transpose(1, 2)
    k_view = k_bnsd.transpose(1, 2)
    v_view = v_bnsd.transpose(1, 2)
    dout = torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.3

    out, lse = _call_dense(
        version, q_view, k_view, v_view, sink_view, causal=causal, deterministic=deterministic
    )
    out.backward(dout)
    torch_npu.npu.synchronize()

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref = _sink_attention_ref(
        q_view, k_view, v_view, sink_view, dout, causal=causal
    )
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    _assert_close_f64(out, out_ref, rtol, atol, "bnsd out")
    _assert_close_f64(lse, lse_ref, lse_rtol, lse_atol, "bnsd lse")
    _assert_close_f64(q_bnsd.grad.transpose(1, 2), dq_ref, rtol, atol, "bnsd dq")
    _assert_close_f64(k_bnsd.grad.transpose(1, 2), dk_ref, rtol, atol, "bnsd dk")
    _assert_close_f64(v_bnsd.grad.transpose(1, 2), dv_ref, rtol, atol, "bnsd dv")
    _assert_close_f64(sink_storage.grad[::2], dsink_ref, rtol, atol, "strided dsink")
    assert torch.equal(sink_storage.grad[1::2], torch.zeros(hq, dtype=torch.float32, device="npu"))


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize(
    "case_id,q_lens,k_lens,hq,hkv,dqk,dv,causal,window,softcap",
    [
        (
            "ragged_causal_zero",
            [64, 137, 0, 192],
            [128, 96, 64, 128],
            8,
            2,
            128,
            128,
            True,
            (-1, -1),
            0.0,
        ),
        ("ragged_causal", [64, 137, 192], [128, 96, 128], 8, 2, 128, 128, True, (-1, -1), 0.0),
        ("ragged_swa", [96, 160, 48], [160, 128, 96], 6, 2, 128, 128, False, (48, 16), 0.0),
        ("ragged_softcap", [80, 129], [144, 129], 4, 2, 64, 64, True, (-1, -1), 15.0),
        ("uniform_d256", [128, 128, 128], [128, 128, 128], 4, 2, 256, 256, True, (-1, -1), 0.0),
        ("d512_varlen", [96, 128], [128, 96], 2, 2, 512, 512, True, (-1, -1), 0.0),
        ("mla_varlen", [128, 96], [128, 160], 4, 2, 192, 128, True, (-1, -1), 0.0),
    ],
)
def test_sink_varlen_tnd_fwd_bwd(
    version,
    dtype,
    deterministic,
    case_id,
    q_lens,
    k_lens,
    hq,
    hkv,
    dqk,
    dv,
    causal,
    window,
    softcap,
):
    if dtype == torch.float16 and case_id not in ("ragged_causal", "uniform_d256"):
        pytest.skip("Run full varlen matrix in bf16 plus key fp16 cases")
    if deterministic and (dqk > 256 or dv > 256):
        pytest.skip("Ascend 950 deterministic backward does not support head_dim > 256")
    if deterministic and any(ln == 0 for ln in q_lens):
        pytest.skip("Ascend 950 deterministic TND backward requires non-empty query segments")
    torch.manual_seed(404)
    cu_q_list = [0]
    for ln in q_lens:
        cu_q_list.append(cu_q_list[-1] + ln)
    cu_k_list = [0]
    for ln in k_lens:
        cu_k_list.append(cu_k_list[-1] + ln)
    total_q, total_k = cu_q_list[-1], cu_k_list[-1]

    q = (torch.randn(total_q, hq, dqk, dtype=dtype, device="npu") * 0.3).requires_grad_()
    k = (torch.randn(total_k, hkv, dqk, dtype=dtype, device="npu") * 0.3).requires_grad_()
    v = (torch.randn(total_k, hkv, dv, dtype=dtype, device="npu") * 0.3).requires_grad_()
    sink = (torch.randn(hq, dtype=torch.float32, device="npu") * 1.5).requires_grad_()
    dout = torch.randn(total_q, hq, dv, dtype=dtype, device="npu") * 0.3
    cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device="npu")
    cu_k = torch.tensor(cu_k_list, dtype=torch.int32, device="npu")

    out, lse = _call_varlen(
        version,
        q,
        k,
        v,
        cu_q,
        cu_k,
        max(q_lens),
        max(k_lens),
        sink,
        causal=causal,
        window_size=window,
        softcap=softcap,
        deterministic=deterministic,
    )
    out.backward(dout)
    torch_npu.npu.synchronize()

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref, active_q, active_k = _sink_varlen_ref(
        q,
        k,
        v,
        sink,
        cu_q_list,
        cu_k_list,
        dout,
        causal=causal,
        window_size=window,
        softcap=softcap,
    )
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    _assert_close_f64(out[active_q], out_ref[active_q], rtol, atol, f"{case_id} out")
    _assert_close_f64(lse[:, active_q], lse_ref[:, active_q], lse_rtol, lse_atol, f"{case_id} lse")
    _assert_close_f64(q.grad[active_q], dq_ref[active_q], rtol, atol, f"{case_id} dq")
    _assert_close_f64(k.grad[active_k], dk_ref[active_k], rtol, atol, f"{case_id} dk")
    _assert_close_f64(v.grad[active_k], dv_ref[active_k], rtol, atol, f"{case_id} dv")
    _assert_close_f64(sink.grad, dsink_ref, rtol, atol, f"{case_id} dsink")


@pytest.mark.parametrize("version", [3, 4])
def test_sink_varlen_seqused_skips_padding(version):
    deterministic = False
    torch.manual_seed(505)
    alloc_q = [128, 96, 160]
    used_q = [73, 0, 111]
    alloc_k = [160, 128, 192]
    used_k = [105, 64, 140]
    hq, hkv, d = 6, 2, 128
    dtype = torch.bfloat16

    cu_q_list = [0, 128, 224, 384]
    cu_k_list = [0, 160, 288, 480]
    q_data = torch.randn(cu_q_list[-1], hq, d, dtype=dtype, device="npu") * 0.3
    k_data = torch.randn(cu_k_list[-1], hkv, d, dtype=dtype, device="npu") * 0.3
    v_data = torch.randn(cu_k_list[-1], hkv, d, dtype=dtype, device="npu") * 0.3
    dout = torch.randn(cu_q_list[-1], hq, d, dtype=dtype, device="npu") * 0.3

    # Poison padded tail tokens with huge values so any leak into dsink fails immediately.
    for bi in range(len(alloc_q)):
        pad_start = cu_q_list[bi] + used_q[bi]
        pad_end = cu_q_list[bi + 1]
        if pad_start < pad_end:
            q_data[pad_start:pad_end] = 50.0
            dout[pad_start:pad_end] = 50.0

    q = q_data.detach().clone().requires_grad_()
    k = k_data.detach().clone().requires_grad_()
    v = v_data.detach().clone().requires_grad_()
    sink = (torch.randn(hq, dtype=torch.float32, device="npu") * 1.2).requires_grad_()
    cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device="npu")
    cu_k = torch.tensor(cu_k_list, dtype=torch.int32, device="npu")
    seqused_q = torch.tensor(used_q, dtype=torch.int32, device="npu")
    seqused_k = torch.tensor(used_k, dtype=torch.int32, device="npu")

    out, lse = _call_varlen(
        version,
        q,
        k,
        v,
        cu_q,
        cu_k,
        max(alloc_q),
        max(alloc_k),
        sink,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        causal=True,
        deterministic=deterministic,
    )
    out.backward(dout)
    torch_npu.npu.synchronize()

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref, active_q, active_k = _sink_varlen_ref(
        q,
        k,
        v,
        sink,
        cu_q_list,
        cu_k_list,
        dout,
        seqused_q=used_q,
        seqused_k=used_k,
        causal=True,
    )
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    _assert_close_f64(out[active_q], out_ref[active_q], rtol, atol, "seqused out")
    _assert_close_f64(lse[:, active_q], lse_ref[:, active_q], lse_rtol, lse_atol, "seqused lse")
    _assert_close_f64(q.grad[active_q], dq_ref[active_q], rtol, atol, "seqused dq")
    _assert_close_f64(k.grad[active_k], dk_ref[active_k], rtol, atol, "seqused dk")
    _assert_close_f64(v.grad[active_k], dv_ref[active_k], rtol, atol, "seqused dv")
    _assert_close_f64(sink.grad, dsink_ref, rtol, atol, "seqused dsink")


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("mode", ["bsnd_d128", "bnsd_d128", "tnd_d128_ragged", "tnd_d256"])
def test_sink_deterministic_bit_exact(version, mode):
    torch.manual_seed(606)
    dtype = torch.bfloat16
    if mode in ("bsnd_d128", "bnsd_d128"):
        b, sq, sk, hq, hkv, d = 2, 256, 256, 8, 2, 128
        if mode == "bnsd_d128":
            q0 = torch.randn(b, hq, sq, d, dtype=dtype, device="npu") * 0.3
            k0 = torch.randn(b, hkv, sk, d, dtype=dtype, device="npu") * 0.3
            v0 = torch.randn(b, hkv, sk, d, dtype=dtype, device="npu") * 0.3
        else:
            q0 = torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.3
            k0 = torch.randn(b, sk, hkv, d, dtype=dtype, device="npu") * 0.3
            v0 = torch.randn(b, sk, hkv, d, dtype=dtype, device="npu") * 0.3
        sink0 = torch.randn(hq, dtype=torch.float32, device="npu")
        dout = torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.3
    else:
        d = 256 if mode == "tnd_d256" else 128
        hq, hkv = 8, 2
        q_lens = [192, 128, 256] if mode == "tnd_d256" else [137, 259, 96]
        cu_list = [0]
        for ln in q_lens:
            cu_list.append(cu_list[-1] + ln)
        cu = torch.tensor(cu_list, dtype=torch.int32, device="npu")
        q0 = torch.randn(sum(q_lens), hq, d, dtype=dtype, device="npu") * 0.3
        k0 = torch.randn(sum(q_lens), hkv, d, dtype=dtype, device="npu") * 0.3
        v0 = torch.randn(sum(q_lens), hkv, d, dtype=dtype, device="npu") * 0.3
        sink0 = torch.randn(hq, dtype=torch.float32, device="npu")
        dout = torch.randn(sum(q_lens), hq, d, dtype=dtype, device="npu") * 0.3

    baseline = None
    for _ in range(5):
        q = q0.detach().clone().requires_grad_()
        k = k0.detach().clone().requires_grad_()
        v = v0.detach().clone().requires_grad_()
        sink = sink0.detach().clone().requires_grad_()
        if mode == "bnsd_d128":
            out = _call_dense(
                version,
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                sink,
                causal=True,
                deterministic=True,
                return_lse=False,
            )
        elif mode == "bsnd_d128":
            out = _call_dense(
                version, q, k, v, sink, causal=True, deterministic=True, return_lse=False
            )
        else:
            out = _call_varlen(
                version,
                q,
                k,
                v,
                cu,
                cu,
                max(q_lens),
                max(q_lens),
                sink,
                causal=True,
                deterministic=True,
                return_lse=False,
            )
        out.backward(dout)
        torch_npu.npu.synchronize()
        grads = (q.grad.clone(), k.grad.clone(), v.grad.clone(), sink.grad.clone())
        if baseline is None:
            baseline = grads
        else:
            for name, cur, ref in zip(("dq", "dk", "dv", "dsink"), grads, baseline):
                assert torch.equal(cur, ref), f"Non-deterministic {name} in {mode} (v{version})"


@pytest.mark.parametrize("version", [3, 4])
def test_sink_no_grad_direct_bwd_and_dlse_guard(version):
    torch.manual_seed(707)
    b, sq, sk, hq, hkv, d = 2, 96, 112, 4, 2, 128
    dtype = torch.bfloat16
    q = (torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.3).requires_grad_()
    k = (torch.randn(b, sk, hkv, d, dtype=dtype, device="npu") * 0.3).requires_grad_()
    v = (torch.randn(b, sk, hkv, d, dtype=dtype, device="npu") * 0.3).requires_grad_()
    sink = torch.randn(hq, dtype=torch.float32, device="npu")  # requires_grad=False
    dout = torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.3

    # 1) requires_grad=False on sink: dq/dk/dv match sink reference, sink.grad stays None.
    out, lse = _call_dense(version, q, k, v, sink, causal=True)
    out.backward(dout)
    torch_npu.npu.synchronize()
    assert sink.grad is None

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref = _sink_attention_ref(
        q, k, v, sink, dout, causal=True
    )
    rtol, atol = _tol(dtype)
    _assert_close_f64(q.grad, dq_ref, rtol, atol, "no-sink-grad dq")
    _assert_close_f64(k.grad, dk_ref, rtol, atol, "no-sink-grad dk")
    _assert_close_f64(v.grad, dv_ref, rtol, atol, "no-sink-grad dv")

    # 2) Direct _flash_attn_backward call computes explicit dsink buffer.
    mod = importlib.import_module(f"flash_attn_npu_{version}.flash_attn_npu_interface_950")
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dsink = torch.empty_like(sink)
    if version == 3:
        mod._flash_attn_backward(
            dout,
            q.detach(),
            k.detach(),
            v.detach(),
            out.detach(),
            lse.detach(),
            dq=dq,
            dk=dk,
            dv=dv,
            is_causal=True,
            sink=sink,
            dsink=dsink,
        )
    else:
        mod._flash_attn_backward(
            q.detach(),
            k.detach(),
            v.detach(),
            out.detach(),
            dout,
            lse.detach(),
            causal=True,
            dq=dq,
            dk=dk,
            dv=dv,
            learnable_sink=sink,
            dsink=dsink,
        )
    torch_npu.npu.synchronize()
    _assert_close_f64(dsink, dsink_ref, rtol, atol, "direct bwd dsink")

    # 3) Non-zero dlse with learnable_sink must fail explicitly.
    q2 = q.detach().clone().requires_grad_()
    k2 = k.detach().clone().requires_grad_()
    v2 = v.detach().clone().requires_grad_()
    s2 = sink.detach().clone().requires_grad_()
    out2, lse2 = _call_dense(version, q2, k2, v2, s2, causal=True, return_lse=True)
    with pytest.raises(NotImplementedError, match="LSE"):
        (out2.sum() + lse2.sum()).backward()


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("page_layout", ["BBND", "BNBD"])
@pytest.mark.parametrize("num_splits", [1, 4])
@pytest.mark.parametrize("causal", [False, True])
def test_sink_paged_kv_and_flash_decode(version, page_layout, num_splits, causal):
    torch.manual_seed(808)
    dtype = torch.bfloat16
    q_lens = [1, 4, 2]
    kv_lens = [384, 512, 160]
    page_size = 128
    hq, hkv, d = 16, 4, 128
    batch = len(q_lens)
    max_pages = max(math.ceil(kl / page_size) for kl in kv_lens)
    num_pages = batch * max_pages

    cu_q_list = [0]
    for ql in q_lens:
        cu_q_list.append(cu_q_list[-1] + ql)
    q = torch.randn(cu_q_list[-1], hq, d, dtype=dtype, device="npu") * 0.3
    k_logical = torch.randn(num_pages, page_size, hkv, d, dtype=dtype, device="npu") * 0.3
    v_logical = torch.randn(num_pages, page_size, hkv, d, dtype=dtype, device="npu") * 0.3
    if page_layout == "BNBD":
        k_cache = k_logical.transpose(1, 2).contiguous().transpose(1, 2)
        v_cache = v_logical.transpose(1, 2).contiguous().transpose(1, 2)
    else:
        k_cache = k_logical
        v_cache = v_logical

    page_table = torch.arange(num_pages, dtype=torch.int32, device="npu").view(batch, max_pages)
    cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device="npu")
    cache_seqlens = torch.tensor(kv_lens, dtype=torch.int32, device="npu")
    sink = torch.linspace(-3.0, 4.0, hq, dtype=torch.float32, device="npu")

    if version == 3:
        out, lse = flash_attn_npu_3.flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=cache_seqlens,
            page_table=page_table,
            cu_seqlens_q=cu_q,
            max_seqlen_q=max(q_lens),
            causal=causal,
            num_splits=num_splits,
            return_softmax_lse=True,
            learnable_sink=sink,
        )
    else:
        out, lse = flash_attn_npu_4.flash_attn_varlen_func(
            q,
            k_cache,
            v_cache,
            cu_seqlens_q=cu_q,
            max_seqlen_q=max(q_lens),
            seqused_k=cache_seqlens,
            page_table=page_table,
            causal=causal,
            num_splits=num_splits,
            return_lse=True,
            learnable_sink=sink,
        )
    torch_npu.npu.synchronize()

    # Build gathered reference per batch sequence.
    out_pieces, lse_pieces = [], []
    for bi in range(batch):
        qs, qe = cu_q_list[bi], cu_q_list[bi + 1]
        kl = kv_lens[bi]
        blocks = page_table[bi].cpu().tolist()
        kb = k_logical[blocks].reshape(-1, hkv, d)[:kl].unsqueeze(0)
        vb = v_logical[blocks].reshape(-1, hkv, d)[:kl].unsqueeze(0)
        qb = q[qs:qe].unsqueeze(0)
        ob, lb = _sink_attention_ref(qb, kb, vb, sink, causal=causal)
        out_pieces.append(ob.squeeze(0))
        lse_pieces.append(lb.squeeze(0))

    out_ref = torch.cat(out_pieces, dim=0)
    lse_ref = torch.cat(lse_pieces, dim=1)
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    _assert_close_f64(
        out, out_ref, rtol, atol, f"paged v{version} {page_layout} splits={num_splits} out"
    )
    _assert_close_f64(
        lse, lse_ref, lse_rtol, lse_atol, f"paged v{version} {page_layout} splits={num_splits} lse"
    )


@pytest.mark.parametrize("version", [3, 4])
def test_sink_validation_errors(version):
    b, sq, sk, hq, hkv, d = 1, 32, 32, 4, 2, 128
    q = torch.randn(b, sq, hq, d, dtype=torch.bfloat16, device="npu")
    k = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device="npu")
    v = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device="npu")

    # Wrong shape
    with pytest.raises((RuntimeError, ValueError), match="learnable_sink|num_heads|shape"):
        _call_dense(version, q, k, v, torch.randn(hq + 1, dtype=torch.float32, device="npu"))

    # Wrong rank
    with pytest.raises((RuntimeError, ValueError), match="learnable_sink|1D"):
        _call_dense(version, q, k, v, torch.randn(1, hq, dtype=torch.float32, device="npu"))

    # Unsupported sink dtype
    with pytest.raises((RuntimeError, ValueError), match="learnable_sink|FP32"):
        _call_dense(version, q, k, v, torch.randn(hq, dtype=torch.float64, device="npu"))

    # FP8 QKV with learnable_sink rejected
    qf = torch.randn(b, sq, hq, d, dtype=torch.bfloat16, device="npu").to(torch.float8_e4m3fn)
    kf = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device="npu").to(torch.float8_e4m3fn)
    vf = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device="npu").to(torch.float8_e4m3fn)
    with pytest.raises((RuntimeError, ValueError, NotImplementedError), match="FP8|learnable_sink"):
        _call_dense(
            version,
            qf,
            kf,
            vf,
            torch.randn(hq, dtype=torch.float32, device="npu"),
            return_lse=False,
        )

    # Direct backward validation: dsink without sink, non-contiguous dsink, mismatched dtype
    out, lse = _call_dense(version, q, k, v, torch.randn(hq, dtype=torch.float32, device="npu"))
    dout = torch.randn_like(out)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    mod = importlib.import_module(f"flash_attn_npu_{version}.flash_attn_npu_interface_950")

    def _run_bwd(sink_arg, dsink_arg):
        if version == 3:
            mod._flash_attn_backward(
                dout, q, k, v, out, lse, dq=dq, dk=dk, dv=dv, sink=sink_arg, dsink=dsink_arg
            )
        else:
            mod._flash_attn_backward(
                q,
                k,
                v,
                out,
                dout,
                lse,
                dq=dq,
                dk=dk,
                dv=dv,
                learnable_sink=sink_arg,
                dsink=dsink_arg,
            )

    with pytest.raises((RuntimeError, ValueError), match="sink"):
        _run_bwd(None, torch.empty(hq, dtype=torch.float32, device="npu"))

    with pytest.raises((RuntimeError, ValueError), match="contiguous"):
        _run_bwd(
            torch.randn(hq, dtype=torch.float32, device="npu"),
            torch.empty(hq * 2, dtype=torch.float32, device="npu")[::2],
        )

    with pytest.raises((RuntimeError, ValueError), match="dtype"):
        _run_bwd(
            torch.randn(hq, dtype=torch.float32, device="npu"),
            torch.empty(hq, dtype=torch.bfloat16, device="npu"),
        )
