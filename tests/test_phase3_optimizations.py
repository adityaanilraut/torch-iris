"""Phase 3 kernel vectorization, large-batch embedding backward, norm/softmax/reduction, and Python op tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
import torch_iris


pytestmark = pytest.mark.skipif(not torch_iris.is_available(), reason="requires Intel Iris Xe")


def _strict_mode():
    prev = torch_iris.is_cpu_fallback_enabled()
    torch_iris.set_cpu_fallback_enabled(False)
    return prev


def test_embedding_backward_large_token_count_fp32_fp16_scale_and_padding():
    prev = _strict_mode()
    try:
        for dtype in (torch.float32, torch.float16):
            if dtype == torch.float16 and torch.float16 not in torch_iris.get_amp_supported_dtype():
                continue
            for idx_dtype in (torch.int64, torch.int32):
                for scale_grad in (False, True):
                    torch.manual_seed(17)
                    vocab, dim, tokens = 1024, 64, 5120  # > 4096 triggers scatter-add fast path
                    w_cpu = torch.randn(vocab, dim, dtype=dtype, requires_grad=True)
                    w_iris = w_cpu.detach().clone().to("iris:0").requires_grad_(True)
                    idx_cpu = torch.randint(0, vocab, (2, tokens // 2), dtype=idx_dtype)
                    idx_cpu[0, :10] = 5  # exercise padding_idx & duplicate contention
                    idx_iris = idx_cpu.to("iris:0")
                    g_cpu = torch.randn(2, tokens // 2, dim, dtype=dtype)
                    g_iris = g_cpu.to("iris:0")

                    y_cpu = F.embedding(idx_cpu, w_cpu, padding_idx=5, scale_grad_by_freq=scale_grad)
                    y_cpu.backward(g_cpu)
                    y_iris = F.embedding(idx_iris, w_iris, padding_idx=5, scale_grad_by_freq=scale_grad)
                    y_iris.backward(g_iris)

                    tol = {"rtol": 1e-4, "atol": 1e-4} if dtype == torch.float32 else {"rtol": 3e-2, "atol": 3e-2}
                    torch.testing.assert_close(w_iris.grad.cpu(), w_cpu.grad, **tol)
                    assert torch.all(w_iris.grad.cpu()[5] == 0)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_vectorized_fp16_and_fp32_contiguous_ops_tails_offsets_and_nans():
    prev = _strict_mode()
    try:
        for dtype in (torch.float32, torch.float16):
            if dtype == torch.float16 and torch.float16 not in torch_iris.get_amp_supported_dtype():
                continue
            torch.manual_seed(23)
            # Non-multiple-of-4 length + nonzero storage_offset
            raw_a = torch.randn(1031, dtype=dtype)
            raw_b = torch.randn(1031, dtype=dtype) + 2.0
            raw_a[7] = float("nan")
            a_cpu = raw_a[3:1030]
            b_cpu = raw_b[3:1030]
            a_iris = raw_a.to("iris:0")[3:1030]
            b_iris = raw_b.to("iris:0")[3:1030]
            assert a_iris.storage_offset() == 3 and a_iris.numel() % 4 == 3

            tol = {"rtol": 1e-4, "atol": 1e-4} if dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
            ops = [
                lambda x, y: x + 0.5 * y,
                lambda x, y: x - 0.25 * y,
                lambda x, y: x * y,
                lambda x, y: x / (y.abs() + 0.5),
                lambda x, y: x * 1.5,
                lambda x, y: x + 0.75,
                lambda x, y: x - 0.75,
                lambda x, y: F.relu(x),
                lambda x, y: F.silu(x),
                lambda x, y: F.gelu(x),
                lambda x, y: F.gelu(x, approximate="tanh"),
                lambda x, y: torch.sigmoid(x),
                lambda x, y: torch.tanh(x),
                lambda x, y: -x,
                lambda x, y: torch.exp(x.clamp(-5.0, 5.0)),
                lambda x, y: x.clamp(-1.0, 1.0),
            ]
            for fn in ops:
                torch.testing.assert_close(fn(a_iris, b_iris).cpu(), fn(a_cpu, b_cpu), equal_nan=True, **tol)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


@pytest.mark.parametrize("dtype", [torch.float32, pytest.param(torch.float16, marks=pytest.mark.requires_fp16)])
def test_relu_preserves_nan_and_signed_zero_in_all_layouts(dtype):
    host = torch.tensor([float("nan"), float("-nan"), float("-inf"), -2.0, -0.0,
                         0.0, float("inf"), 2.0, float("nan")], dtype=dtype)
    expected = torch.relu(host)
    prev = _strict_mode()
    try:
        for strided in (False, True):
            if strided:
                data = torch.empty((host.numel(), 2), device="iris", dtype=dtype)[:, 0]
                data.copy_(host)
            else:
                data = host.to("iris")

            output = torch.empty_like(data)
            for actual in (torch.relu(data), torch.ops.aten.relu.out(data, out=output), data.relu_()):
                actual = actual.cpu()
                torch.testing.assert_close(actual, expected, equal_nan=True)
                torch.testing.assert_close(torch.signbit(actual[4:6]), torch.signbit(expected[4:6]))
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_vectorized_softmax_fwd_bwd_fp32_and_fp16():
    prev = _strict_mode()
    try:
        for dtype in (torch.float32, torch.float16):
            if dtype == torch.float16 and torch.float16 not in torch_iris.get_amp_supported_dtype():
                continue
            for width in (512, 8192):
                for log_mode in (False, True):
                    torch.manual_seed(31)
                    x_cpu = torch.randn(4, width, dtype=dtype, requires_grad=True)
                    x_iris = x_cpu.detach().clone().to("iris:0").requires_grad_(True)
                    g_cpu = torch.randn(4, width, dtype=dtype)
                    g_iris = g_cpu.to("iris:0")
                    fn = (lambda t: F.log_softmax(t, dim=-1)) if log_mode else (lambda t: F.softmax(t, dim=-1))
                    y_cpu = fn(x_cpu)
                    y_cpu.backward(g_cpu)
                    y_iris = fn(x_iris)
                    y_iris.backward(g_iris)
                    tol = {"rtol": 1e-4, "atol": 1e-4} if dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
                    torch.testing.assert_close(y_iris.cpu(), y_cpu, **tol)
                    torch.testing.assert_close(x_iris.grad.cpu(), x_cpu.grad, **tol)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_layernorm_rmsnorm_and_2d_sum_parallel_reductions():
    prev = _strict_mode()
    try:
        for width in (128, 768, 2560):  # exercises both <= 2048 register cache and > 2048 fallback
            torch.manual_seed(41)
            x_cpu = torch.randn(64, width, requires_grad=True)
            w_cpu = torch.randn(width, requires_grad=True)
            b_cpu = torch.randn(width, requires_grad=True)
            x_iris = x_cpu.detach().clone().to("iris:0").requires_grad_(True)
            w_iris = w_cpu.detach().clone().to("iris:0").requires_grad_(True)
            b_iris = b_cpu.detach().clone().to("iris:0").requires_grad_(True)
            g_cpu = torch.randn(64, width)
            g_iris = g_cpu.to("iris:0")

            y_cpu = F.layer_norm(x_cpu, (width,), w_cpu, b_cpu)
            y_cpu.backward(g_cpu)
            y_iris = F.layer_norm(x_iris, (width,), w_iris, b_iris)
            y_iris.backward(g_iris)

            torch.testing.assert_close(y_iris.cpu(), y_cpu, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(x_iris.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(w_iris.grad.cpu(), w_cpu.grad, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(b_iris.grad.cpu(), b_cpu.grad, rtol=1e-3, atol=1e-3)

            # RMSNorm fwd + bwd
            xr_cpu = x_cpu.detach().clone().requires_grad_(True)
            wr_cpu = w_cpu.detach().clone().requires_grad_(True)
            xr_iris = xr_cpu.detach().clone().to("iris:0").requires_grad_(True)
            wr_iris = wr_cpu.detach().clone().to("iris:0").requires_grad_(True)
            yr_cpu = F.rms_norm(xr_cpu, (width,), wr_cpu, eps=1e-5)
            yr_cpu.backward(g_cpu)
            yr_iris = F.rms_norm(xr_iris, (width,), wr_iris, eps=1e-5)
            yr_iris.backward(g_iris)
            torch.testing.assert_close(yr_iris.cpu(), yr_cpu, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(xr_iris.grad.cpu(), xr_cpu.grad, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(wr_iris.grad.cpu(), wr_cpu.grad, rtol=1e-3, atol=1e-3)

        # sum_2d_dim0 + vectorized sum_all_stage1 (non-multiple-of-4 tail)
        m_cpu = torch.randn(137, 259)
        m_iris = m_cpu.to("iris:0")
        torch.testing.assert_close(m_iris.sum(dim=0).cpu(), m_cpu.sum(dim=0), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(m_iris.mean(dim=0).cpu(), m_cpu.mean(dim=0), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(m_iris.sum().cpu(), m_cpu.sum(), rtol=1e-4, atol=1e-4)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_fused_sgd_vec4_and_python_hotpath_optimizations():
    prev = _strict_mode()
    try:
        # Fused SGD vec4 path (>= 16384 elems, multiple of 4)
        torch.manual_seed(53)
        p_cpu = torch.nn.Parameter(torch.randn(128, 256))
        p_iris = torch.nn.Parameter(p_cpu.detach().clone().to("iris:0"))
        opt_cpu = torch.optim.SGD([p_cpu], lr=0.05, momentum=0.9, weight_decay=0.01, nesterov=True)
        opt_iris = torch.optim.SGD([p_iris], lr=0.05, momentum=0.9, weight_decay=0.01, nesterov=True, fused=True)
        for _ in range(3):
            g = torch.randn_like(p_cpu)
            p_cpu.grad = g
            p_iris.grad = g.to("iris:0")
            opt_cpu.step()
            opt_iris.step()
        torch.testing.assert_close(p_iris.detach().cpu(), p_cpu.detach(), rtol=1e-4, atol=1e-4)

        # Horner _bessel (i0 & special_i1), _nan_to_num, _weight_norm
        x_b = torch.tensor([-25.0, -3.5, 0.0, 2.5, 25.0])
        torch.testing.assert_close(torch.special.i0(x_b.to("iris:0")).cpu(), torch.special.i0(x_b), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(torch.special.i1(x_b.to("iris:0")).cpu(), torch.special.i1(x_b), rtol=1e-4, atol=1e-4)
        assert torch.isinf(torch.special.i0(torch.tensor([float("inf")], device="iris:0")).cpu()).all()

        x_nan = torch.tensor([float("nan"), float("inf"), float("-inf"), 1.5])
        torch.testing.assert_close(
            torch.nan_to_num(x_nan.to("iris:0"), nan=0.5, posinf=10.0, neginf=-10.0).cpu(),
            torch.nan_to_num(x_nan, nan=0.5, posinf=10.0, neginf=-10.0),
        )

        # Batched deform_conv2d parity (if torchvision installed)
        tv_ops = pytest.importorskip("torchvision.ops")
        inp = torch.randn(2, 4, 8, 8, requires_grad=True)
        w = torch.randn(6, 4, 3, 3, requires_grad=True)
        off = torch.randn(2, 2 * 9, 6, 6, requires_grad=True) * 0.25
        msk = torch.rand(2, 9, 6, 6, requires_grad=True)
        bias = torch.randn(6, requires_grad=True)
        ref = tv_ops.deform_conv2d(inp, off, w, bias=bias, mask=msk)
        out = tv_ops.deform_conv2d(
            inp.detach().to("iris:0"), off.detach().to("iris:0"), w.detach().to("iris:0"),
            bias=bias.detach().to("iris:0"), mask=msk.detach().to("iris:0"),
        )
        torch.testing.assert_close(out.cpu(), ref.detach(), rtol=1e-4, atol=1e-4)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)
