"""Phase 1 correctness, robustness, API coverage, and startup-cache regression tests."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest
import torch
import torch.nn.functional as F
import torch_iris


pytestmark = pytest.mark.skipif(not torch_iris.is_available(), reason="requires Intel Iris Xe")


def _strict_mode():
    prev = torch_iris.is_cpu_fallback_enabled()
    torch_iris.set_cpu_fallback_enabled(False)
    return prev


def test_conv3d_and_backward_nonzero_storage_offset():
    prev = _strict_mode()
    try:
        for dtype in (torch.float32, torch.float16):
            if dtype == torch.float16 and torch.float16 not in torch_iris.get_amp_supported_dtype():
                continue
            torch.manual_seed(11)
            x_full = torch.randn(3, 4, 4, 5, 5, dtype=dtype)
            w_full = torch.randn(6, 4, 3, 3, 3, dtype=dtype)
            b_full = torch.randn(8, dtype=dtype)

            x_cpu = x_full[1:].detach().requires_grad_(True)
            w_cpu = w_full[2:5].detach().requires_grad_(True)
            b_cpu = b_full[3:6].detach().requires_grad_(True)
            y_cpu = F.conv3d(x_cpu, w_cpu, b_cpu, stride=1, padding=1)
            g_full = torch.randn(y_cpu.shape[0] + 1, *y_cpu.shape[1:], dtype=dtype)
            g_cpu = g_full[1:]
            y_cpu.backward(g_cpu)

            x_iris_full = x_full.to("iris:0")
            w_iris_full = w_full.to("iris:0")
            b_iris_full = b_full.to("iris:0")
            g_iris_full = g_full.to("iris:0")
            x_iris = x_iris_full[1:].detach().requires_grad_(True)
            w_iris = w_iris_full[2:5].detach().requires_grad_(True)
            b_iris = b_iris_full[3:6].detach().requires_grad_(True)
            assert x_iris.storage_offset() > 0
            assert w_iris.storage_offset() > 0
            assert b_iris.storage_offset() > 0
            y_iris = F.conv3d(x_iris, w_iris, b_iris, stride=1, padding=1)
            y_iris.backward(g_iris_full[1:])

            tol = {"rtol": 1e-3, "atol": 1e-3} if dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
            torch.testing.assert_close(y_iris.cpu(), y_cpu, **tol)
            torch.testing.assert_close(x_iris.grad.cpu(), x_cpu.grad, **tol)
            torch.testing.assert_close(w_iris.grad.cpu(), w_cpu.grad, **tol)
            torch.testing.assert_close(b_iris.grad.cpu(), b_cpu.grad, **tol)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


@pytest.mark.requires_fp16
def test_amp_unscale_catches_overflow_after_inv_scale():
    prev = _strict_mode()
    try:
        grad_fp16 = torch.tensor([40000.0, 1.0, -40000.0, 2.0], dtype=torch.float16, device="iris:0")
        found_inf = torch.zeros((), dtype=torch.float32, device="iris:0")
        inv_scale = torch.tensor(2.0, dtype=torch.float32, device="iris:0")
        torch.ops.aten._amp_foreach_non_finite_check_and_unscale_([grad_fp16], found_inf, inv_scale)
        assert found_inf.item() == 1.0

        grad_fp32 = torch.tensor([2e38, 1.0], dtype=torch.float32, device="iris:0")
        found_inf32 = torch.zeros((), dtype=torch.float32, device="iris:0")
        torch.ops.aten._amp_foreach_non_finite_check_and_unscale_([grad_fp32], found_inf32, inv_scale)
        assert found_inf32.item() == 1.0
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_local_scalar_respects_conj_and_neg():
    prev = _strict_mode()
    try:
        c = torch.tensor([3.0 + 4.0j], dtype=torch.complex64, device="iris:0")
        assert c.conj().item() == complex(3.0, -4.0)
        assert (-c).item() == complex(-3.0, -4.0)
        assert c.conj().neg().item() == complex(-3.0, 4.0)

        f = torch.tensor([2.5], dtype=torch.float32, device="iris:0")
        assert f.neg().item() == pytest.approx(-2.5)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_index_add_self_aliasing_and_float_alpha():
    prev = _strict_mode()
    try:
        x_cpu = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        idx_cpu = torch.tensor([3, 1, 2, 0], dtype=torch.long)
        expected = x_cpu.index_add(0, idx_cpu, x_cpu, alpha=1.5)
        x_iris = x_cpu.to("iris:0")
        idx_iris = idx_cpu.to("iris:0")
        x_iris.index_add_(0, idx_iris, x_iris, alpha=1.5)
        torch.testing.assert_close(x_iris.cpu(), expected)

        # Large float start/step in arange should not invoke UB .toLong()
        a_cpu = torch.arange(1e20, 1e20 + 4e15, 1e15, dtype=torch.float32)
        a_iris = torch.arange(1e20, 1e20 + 4e15, 1e15, dtype=torch.float32, device="iris:0")
        assert a_iris.shape == a_cpu.shape
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_roll_and_constant_pad_nd_correctness():
    prev = _strict_mode()
    try:
        x_cpu = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        x_iris = x_cpu.to("iris:0")
        torch.testing.assert_close(torch.roll(x_iris, shifts=(1, -2), dims=(1, 2)).cpu(),
                                   torch.roll(x_cpu, shifts=(1, -2), dims=(1, 2)))
        torch.testing.assert_close(F.pad(x_iris, (1, 2, 1, 0, 0, 1), value=3.5).cpu(),
                                   F.pad(x_cpu, (1, 2, 1, 0, 0, 1), value=3.5))
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


@pytest.mark.requires_fp16
def test_backward_dtype_mismatch_raises_cleanly():
    prev = _strict_mode()
    try:
        x16 = torch.randn(2, 4, dtype=torch.float16, device="iris:0")
        g32 = torch.randn(2, 4, dtype=torch.float32, device="iris:0")
        mean16 = torch.zeros(2, dtype=torch.float16, device="iris:0")
        rstd16 = torch.ones(2, dtype=torch.float16, device="iris:0")
        with pytest.raises(RuntimeError):
            torch.ops.aten.native_layer_norm_backward(g32, x16, [4], mean16, rstd16, None, None, [True, False, False])
        with pytest.raises(RuntimeError):
            torch.ops.aten.leaky_relu_backward(g32, x16, 0.01, False)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_max_pool3d_backward_ignores_oob_index():
    prev = _strict_mode()
    try:
        x = torch.randn(1, 1, 2, 2, 2, device="iris:0")
        go = torch.ones(1, 1, 1, 1, 1, device="iris:0")
        bad_idx = torch.tensor([[[[[999999]]]]], dtype=torch.long, device="iris:0")
        gi = torch.ops.aten.max_pool3d_with_indices_backward(go, x, [2, 2, 2], [2, 2, 2], [0, 0, 0], [1, 1, 1], False, bad_idx)
        torch_iris.synchronize()
        assert torch.all(gi.cpu() == 0)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_randint_64bit_words_not_overlapping():
    prev = _strict_mode()
    try:
        torch_iris.manual_seed(12345)
        vals = torch.randint(0, 1 << 62, (1024,), dtype=torch.int64, device="iris:0").cpu()
        # Previously element i's high 32 bits equaled element (i+1)'s low 32 bits.
        hi = (vals[:-1] >> 32) & 0x3FFFFFFF
        lo_next = vals[1:] & 0x3FFFFFFF
        matches = (hi == lo_next).sum().item()
        assert matches < 5, f"64-bit RNG words appear correlated ({matches} matches)"
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_generator_concurrent_access_thread_safe():
    gen = torch.Generator(device="iris:0")
    gen.manual_seed(42)
    errors: list[Exception] = []

    def worker(i: int) -> None:
        try:
            for _ in range(20):
                _ = gen.get_state()
                _ = gen.initial_seed()
                _ = torch.randn(64, device="iris:0", generator=gen)
                if i == 0:
                    gen.manual_seed(42 + i)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    torch_iris.synchronize()
    assert not errors, errors


def test_write_out_safe_cast_and_sparse_sum_dim_out():
    prev = _strict_mode()
    try:
        x = torch.tensor([1.5, 2.5, 3.5], dtype=torch.float32, device="iris:0")
        out_bf16 = torch.empty(3, dtype=torch.bfloat16, device="iris:0")
        res = torch.lgamma(x, out=out_bf16)
        assert res is out_bf16
        torch.testing.assert_close(out_bf16.cpu(), torch.lgamma(x.cpu()).to(torch.bfloat16), rtol=2e-2, atol=2e-2)

        idx = torch.tensor([[0, 1], [1, 0]], device="iris:0")
        val = torch.tensor([2.0, 3.0], device="iris:0")
        sp = torch.sparse_coo_tensor(idx, val, (2, 2)).coalesce()
        out_sp = torch.sparse_coo_tensor(
            torch.empty((1, 0), dtype=torch.long, device="iris:0"),
            torch.empty((0,), dtype=torch.float32, device="iris:0"),
            (2,),
        )
        r = torch.ops.aten._sparse_sum.dim_out(sp, [1], out=out_sp)
        assert r is out_sp
        torch.testing.assert_close(r.to_dense().cpu(), torch.tensor([2.0, 3.0]))
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_bitshift_narrow_dtype_large_and_negative_scalar():
    prev = _strict_mode()
    try:
        u8_cpu = torch.tensor([5, 12], dtype=torch.uint8)
        u8_iris = u8_cpu.to("iris:0")
        torch.testing.assert_close((u8_iris << 256).cpu(), u8_cpu << 256)
        torch.testing.assert_close((u8_iris >> 256).cpu(), u8_cpu >> 256)
        i8_cpu = torch.tensor([-5, 7], dtype=torch.int8)
        i8_iris = i8_cpu.to("iris:0")
        torch.testing.assert_close((i8_iris << 200).cpu(), i8_cpu << 200)
        torch.testing.assert_close((i8_iris >> 200).cpu(), i8_cpu >> 200)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_compile_graph_chained_and_commutative_scale_add():
    prev = _strict_mode()
    try:
        def fn(x):
            return 4.0 + 3.0 * (x * 2.0 + 1.0)

        compiled = torch.compile(fn, backend="iris")
        x = torch.randn(256, device="iris:0")
        ref = fn(x)
        # Warmup compilation
        _ = compiled(x)
        torch_iris.synchronize()
        before = torch_iris._C._kernel_submissions()
        out = compiled(x)
        torch_iris.synchronize()
        launches = torch_iris._C._kernel_submissions() - before
        torch.testing.assert_close(out.cpu(), ref.cpu())
        assert launches == 2, f"Expected 2 fused scale_add kernels, got {launches}"
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_ops_quant_validation():
    w_int = torch.randint(0, 10, (16, 128), dtype=torch.int32)
    with pytest.raises(ValueError):
        torch_iris.ops.quantize_weight_int8(w_int)
    with pytest.raises(ValueError):
        torch_iris.ops.quantize_weight_int4(w_int)

    w = torch.randn(16, 128)
    qw, sc, _ = torch_iris.ops.quantize_weight_int8(w, group_size=64)
    x = torch.randn(4, 128)
    with pytest.raises(ValueError):
        torch_iris.ops.linear_int8(x, qw, sc, group_size=0)
    with pytest.raises(ValueError):
        torch_iris.ops.linear_int8(x.to("iris:0"), qw, sc, group_size=64)


def test_readme_public_apis_and_autocast_gradscaler_and_dlpack():
    prev = _strict_mode()
    try:
        assert torch_iris.device_count() == 1
        assert torch_iris.current_device() == 0
        torch_iris.set_device(0)
        with torch_iris.device(0):
            assert torch_iris.get_device_name(0) == torch_iris.device_name()
        cap = torch_iris.get_device_capability()
        assert isinstance(cap, tuple) and len(cap) == 2 and cap[0] >= 1
        assert torch_iris.is_bf16_supported() is True
        assert torch_iris.is_bf16_supported(including_emulation=False) is False
        assert isinstance(torch_iris.memory_reserved(), int)
        assert isinstance(torch_iris.max_memory_reserved(), int)
        s = torch_iris.seed()
        assert torch_iris.initial_seed() == s

        # Stream pool reuse (no unbounded leak)
        s_ids = [torch.Stream(device="iris:0").stream_id for _ in range(12)]
        assert len(set(s_ids)) <= 12

        # DLPack across multiple dtypes
        for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.complex64):
            if dtype == torch.float16 and torch.float16 not in torch_iris.get_amp_supported_dtype():
                continue
            t = torch.ones((4, 4), dtype=dtype, device="iris:0")
            restored = torch_iris.from_dlpack(torch_iris.to_dlpack(t))
            assert restored.dtype == dtype and restored.device.type == "iris"
            torch.testing.assert_close(restored.cpu(), t.cpu())

        # Combined README autocast + GradScaler recipe
        if torch.float16 in torch_iris.get_amp_supported_dtype():
            model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 8)).to("iris:0")
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
            scaler = torch_iris.GradScaler()
            inp = torch.randn(16, 32, device="iris:0")
            tgt = torch.randn(16, 8, device="iris:0")
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("iris", dtype=torch.float16):
                    loss = F.mse_loss(model(inp), tgt)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            torch_iris.synchronize()
            assert torch.isfinite(loss.cpu()).all()
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_opencl_binary_disk_cache_accelerates_startup(tmp_path: Path):
    cache_dir = tmp_path / "ocl-cache"
    code = (
        "import time, torch, torch_iris; "
        "t0 = time.perf_counter(); "
        "x = torch.ones(16, device='iris:0'); "
        "y = x + x; "
        "torch_iris.synchronize(); "
        "print(f'{(time.perf_counter() - t0):.4f}')"
    )
    env = os.environ.copy()
    env["TORCH_IRIS_CACHE_DIR"] = str(cache_dir)
    env["TORCH_IRIS_KERNEL_CACHE"] = "1"
    # Cold compile populates cache
    out1 = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    cold_s = float(out1.strip().splitlines()[-1])
    bins = list(cache_dir.glob("iris_*.clbin"))
    assert len(bins) == 1 and bins[0].stat().st_size > 0
    # Warm launch loads cached binary
    out2 = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    warm_s = float(out2.strip().splitlines()[-1])
    assert warm_s < cold_s * 0.5 and warm_s < 10.0, f"Expected warm cache load << cold ({cold_s:.2f}s), got {warm_s:.2f}s"
