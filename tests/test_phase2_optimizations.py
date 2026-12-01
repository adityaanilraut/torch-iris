"""Phase 2 optimization correctness, sync-elimination, allocator-bucketing, and kernel-count tests."""

from __future__ import annotations

import threading

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
import torch_iris


pytestmark = pytest.mark.skipif(not torch_iris.is_available(), reason="requires Intel Iris Xe")


def _strict_mode():
    prev = torch_iris.is_cpu_fallback_enabled()
    torch_iris.set_cpu_fallback_enabled(False)
    return prev


class _SyncCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.item_calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if "_local_scalar_dense" in str(func):
            self.item_calls += 1
        return func(*args, **(kwargs or {}))


def test_allocator_size_bucketing_reuses_dynamic_shapes():
    torch_iris.empty_cache()
    before = torch_iris.memory_stats()
    # Warm one 128 KB bucket (65537..131072 B all align to 64 KB -> 131,072 B bucket)
    t1 = torch.empty(18000, dtype=torch.float32, device="iris:0")  # 72,000 B -> 131,072 B bucket
    assert torch_iris.memory_allocated() == before["allocated_bytes"] + t1.nbytes
    del t1
    reuses_before = torch_iris.memory_stats()["reuses"]
    allocs_before = torch_iris.memory_stats()["allocations"]
    for n in (19000, 22000, 28000, 32768):  # 76 KB..128 KB -> all reuse the 131,072 B bucket
        t = torch.empty(n, dtype=torch.float32, device="iris:0")
        assert torch_iris.memory_allocated() == before["allocated_bytes"] + t.nbytes
        del t
    after = torch_iris.memory_stats()
    assert after["reuses"] >= reuses_before + 4
    assert after["allocations"] == allocs_before
    torch_iris.empty_cache()
    assert torch_iris.memory_stats()["cached_bytes"] == 0


def test_fused_adamw_cpu_and_device_steps_parity_and_no_step_upload():
    prev = _strict_mode()
    try:
        for capturable in (False, True):
            torch.manual_seed(7)
            p_cpu = [torch.nn.Parameter(torch.randn(128, 64)) for _ in range(4)]
            p_iris = [torch.nn.Parameter(p.detach().clone().to("iris:0")) for p in p_cpu]
            opt_cpu = torch.optim.AdamW(p_cpu, lr=1e-3, weight_decay=0.05)
            opt_iris = torch.optim.AdamW(p_iris, lr=1e-3, weight_decay=0.05, fused=True, capturable=capturable)
            for step_i in range(3):
                for pc, pi in zip(p_cpu, p_iris):
                    g = torch.randn_like(pc)
                    pc.grad = g
                    pi.grad = g.to("iris:0")
                opt_cpu.step()
                if step_i == 1 and not capturable:
                    # Warm step should perform zero new buffer allocations for CPU state_steps
                    allocs_before = torch_iris.memory_stats()["allocations"]
                    opt_iris.step()
                    assert torch_iris.memory_stats()["allocations"] == allocs_before
                else:
                    opt_iris.step()
            torch_iris.synchronize()
            for pc, pi in zip(p_cpu, p_iris):
                torch.testing.assert_close(pi.detach().cpu(), pc.detach(), rtol=1e-4, atol=1e-5)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_fused_dropout_single_kernel_and_parity():
    prev = _strict_mode()
    try:
        for dtype in (torch.float32, torch.float16):
            if dtype == torch.float16 and torch.float16 not in torch_iris.get_amp_supported_dtype():
                continue
            x = torch.randn(64, 128, dtype=dtype, device="iris:0", requires_grad=True)
            torch_iris.manual_seed(99)
            before_fwd = torch_iris._C._kernel_submissions()
            y = F.dropout(x, p=0.25, training=True)
            fwd_launches = torch_iris._C._kernel_submissions() - before_fwd
            assert fwd_launches == 1, f"Expected 1 fused dropout fwd kernel, got {fwd_launches}"

            g = torch.randn_like(y)
            before_bwd = torch_iris._C._kernel_submissions()
            (dx,) = torch.autograd.grad(y, [x], g)
            bwd_launches = torch_iris._C._kernel_submissions() - before_bwd
            assert bwd_launches == 1, f"Expected 1 fused dropout bwd kernel, got {bwd_launches}"

            # Verify exact mask consistency: zero outputs correspond to zero gradients, kept outputs scale by 1/(1-p)
            y_cpu = y.detach().cpu().float()
            x_cpu = x.detach().cpu().float()
            dx_cpu = dx.detach().cpu().float()
            g_cpu = g.detach().cpu().float()
            kept = y_cpu != 0
            scale = 1.0 / (1.0 - 0.25)
            tol = {"rtol": 1e-4, "atol": 1e-4} if dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
            torch.testing.assert_close(y_cpu[kept], x_cpu[kept] * scale, **tol)
            torch.testing.assert_close(dx_cpu[kept], g_cpu[kept] * scale, **tol)
            assert torch.all(dx_cpu[~kept] == 0)
            keep_frac = kept.float().mean().item()
            assert 0.65 < keep_frac < 0.85

            # Determinism check
            torch_iris.manual_seed(99)
            y2 = F.dropout(x.detach(), p=0.25, training=True)
            torch.testing.assert_close(y2.cpu(), y.detach().cpu(), rtol=0, atol=0)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_masked_fill_device_scalar_zero_host_syncs():
    prev = _strict_mode()
    try:
        x_cpu = torch.randn(16, 32)
        mask_cpu = torch.rand(16, 32) > 0.6
        val_cpu = torch.tensor(-1e9)
        x_iris = x_cpu.to("iris:0")
        mask_iris = mask_cpu.to("iris:0")
        val_iris = val_cpu.to("iris:0")

        with _SyncCounter() as counter:
            out_iris = x_iris.masked_fill(mask_iris, val_iris)
            x_in_iris = x_iris.clone()
            x_in_iris.masked_fill_(mask_iris, val_iris)
        assert counter.item_calls == 0, f"masked_fill with device scalar triggered {counter.item_calls} host syncs"

        expected = x_cpu.masked_fill(mask_cpu, val_cpu)
        torch.testing.assert_close(out_iris.cpu(), expected)
        torch.testing.assert_close(x_in_iris.cpu(), expected)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_inplace_sub_clamp_lerp_zero_temp_alloc_and_parity():
    prev = _strict_mode()
    try:
        torch.manual_seed(5)
        a_cpu = torch.randn(256, 128)
        b_cpu = torch.randn(256, 128)
        w_cpu = torch.rand(256, 128)

        a_iris = a_cpu.to("iris:0")
        b_iris = b_cpu.to("iris:0")
        w_iris = w_cpu.to("iris:0")

        # Verify scalar lerp matches CPU without materializing full weight tensor
        lerp_s_iris = torch.lerp(a_iris, b_iris, 0.25)
        torch.testing.assert_close(lerp_s_iris.cpu(), torch.lerp(a_cpu, b_cpu, 0.25), rtol=1e-5, atol=1e-5)

        # Warm cache then verify in-place sub_, clamp_, lerp_ perform zero extra tensor allocations
        torch_iris.synchronize()
        allocs0 = torch_iris.memory_stats()["allocations"]
        a_iris.sub_(b_iris, alpha=0.5)
        a_iris.clamp_(-1.25, 1.25)
        a_iris.lerp_(b_iris, w_iris)
        assert torch_iris.memory_stats()["allocations"] == allocs0

        a_cpu.sub_(b_cpu, alpha=0.5).clamp_(-1.25, 1.25).lerp_(b_cpu, w_cpu)
        torch.testing.assert_close(a_iris.cpu(), a_cpu, rtol=1e-5, atol=1e-5)
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_embedding_bag_searchsorted_and_bce_validation():
    prev = _strict_mode()
    try:
        torch.manual_seed(3)
        weight_cpu = torch.randn(64, 16)
        indices_cpu = torch.randint(0, 64, (80,), dtype=torch.long)
        offsets_cpu = torch.tensor([0, 5, 5, 19, 41, 60], dtype=torch.long)
        weight_iris = weight_cpu.to("iris:0")
        indices_iris = indices_cpu.to("iris:0")
        offsets_iris = offsets_cpu.to("iris:0")
        for mode in ("sum", "mean", "max"):
            ref = F.embedding_bag(indices_cpu, weight_cpu, offsets_cpu, mode=mode)
            out = F.embedding_bag(indices_iris, weight_iris, offsets_iris, mode=mode)
            torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-4)

        # Coalesced BCE validation
        p_ok = torch.rand(32, device="iris:0")
        t_ok = torch.rand(32, device="iris:0")
        torch.testing.assert_close(F.binary_cross_entropy(p_ok, t_ok).cpu(),
                                   F.binary_cross_entropy(p_ok.cpu(), t_ok.cpu()), rtol=1e-4, atol=1e-4)
        with pytest.raises(RuntimeError, match="input"):
            F.binary_cross_entropy(torch.tensor([-0.1, 0.5], device="iris:0"),
                                   torch.tensor([0.0, 1.0], device="iris:0"))
        with pytest.raises(RuntimeError, match="target"):
            F.binary_cross_entropy(torch.tensor([0.2, 0.5], device="iris:0"),
                                   torch.tensor([0.0, 1.5], device="iris:0"))
    finally:
        torch_iris.set_cpu_fallback_enabled(prev)


def test_concurrent_synchronize_and_allocator_thread_safety():
    errors: list[Exception] = []

    def worker(tid: int) -> None:
        try:
            stream = torch_iris.Stream()
            with torch_iris.stream(stream):
                for _ in range(15):
                    a = torch.randn(1024, device="iris:0")
                    b = (a * 2.0 + 1.0).sum()
                    _ = b.item()
                    torch_iris.synchronize()
                    del a, b
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    torch_iris.synchronize()
    torch_iris.empty_cache()
    assert not errors, errors
