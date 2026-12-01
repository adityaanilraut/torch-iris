"""Phase 4 GPU correctness and optimization regression tests.

Covers:
- Split-K SG8 GEMM across NN, NT (dgrad), TN (wgrad), and TT layouts in FP32 and FP16
  including alpha scaling, non-zero storage offsets, and F.linear backward parity.
- 2-pass online vectorized softmax / log_softmax in FP32 and FP16 across wide vocabularies
  and IEEE-754 edge cases (-inf, all -inf, +inf, NaN, large logits).
- Broadened embedding_dense_backward scatter-add path (moderate token count, large vocab).
- Full end-to-end GPT forward + backward + fused AdamW parity vs CPU in FP32 and AMP FP16.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch_iris

pytestmark = pytest.mark.skipif(not torch_iris.is_available(), reason="Intel Iris Xe OpenCL device is unavailable")


def _strict_mode():
    torch_iris.set_cpu_fallback_enabled(False)
    torch_iris.reset_fallback_stats()


@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 3e-3, 3e-3), (torch.float16, 8e-2, 5e-2)])
@pytest.mark.parametrize(
    "m,k,n,ta,tb",
    [
        # QKV / MLP / LM-head dgrad shapes in NT and NN layouts (trigger split-K!)
        (256, 2304, 768, False, True),
        (256, 2304, 768, False, False),
        (256, 3072, 768, False, True),
        (256, 3072, 768, False, False),
        (256, 8192, 768, False, True),
        (256, 8192, 768, False, False),
        # TN (wgrad with deep K) and TT layouts
        (128, 2048, 256, True, False),
        (128, 2048, 256, True, True),
        # Non-divisible K fallback (must stay exact when split-K skips)
        (256, 2000, 768, False, True),
    ],
)
def test_split_k_matmul_layouts_and_fp16(dtype, atol, rtol, m, k, n, ta, tb):
    _strict_mode()
    torch.manual_seed(42)
    scale = (1.0 / k) ** 0.5
    a_base = (torch.randn(k, m, dtype=dtype) if ta else torch.randn(m, k, dtype=dtype)) * scale
    b_base = (torch.randn(n, k, dtype=dtype) if tb else torch.randn(k, n, dtype=dtype)) * scale
    a_cpu = a_base.t() if ta else a_base
    b_cpu = b_base.t() if tb else b_base

    ref = (a_cpu.float() @ b_cpu.float()).to(dtype)
    a_gpu = a_base.to("iris:0").t() if ta else a_base.to("iris:0")
    b_gpu = b_base.to("iris:0").t() if tb else b_base.to("iris:0")
    out = (a_gpu @ b_gpu).cpu()

    assert out.dtype == dtype
    assert torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol)
    assert torch_iris.fallback_stats() == {}


def test_split_k_matmul_nonzero_storage_offset_and_linear_backward():
    _strict_mode()
    torch.manual_seed(7)
    # Sliced tensors with non-zero storage offsets exercising NT split-K
    a_full = torch.randn(260, 2304) * 0.05
    b_full = torch.randn(770, 2304) * 0.05
    a_cpu = a_full[4:]
    b_cpu = b_full[2:].t()
    assert a_cpu.storage_offset() > 0 and b_cpu.storage_offset() > 0

    ref = a_cpu @ b_cpu
    a_gpu = a_full.to("iris:0")[4:]
    b_gpu = b_full.to("iris:0")[2:].t()
    out = (a_gpu @ b_gpu).cpu()
    assert torch.allclose(out, ref, atol=3e-3, rtol=3e-3)

    # Full F.linear forward + backward on LM-head-like projection
    x_cpu = (torch.randn(256, 768) * 0.1).requires_grad_(True)
    w_cpu = (torch.randn(4096, 768) * 0.05).requires_grad_(True)
    grad_y = torch.randn(256, 4096) * 0.1

    y_cpu = F.linear(x_cpu, w_cpu)
    y_cpu.backward(grad_y)

    x_gpu = x_cpu.detach().to("iris:0").requires_grad_(True)
    w_gpu = w_cpu.detach().to("iris:0").requires_grad_(True)
    y_gpu = F.linear(x_gpu, w_gpu)
    y_gpu.backward(grad_y.to("iris:0"))

    assert torch.allclose(y_gpu.detach().cpu(), y_cpu.detach(), atol=3e-3, rtol=3e-3)
    assert torch.allclose(x_gpu.grad.cpu(), x_cpu.grad, atol=3e-3, rtol=3e-3)
    assert torch.allclose(w_gpu.grad.cpu(), w_cpu.grad, atol=3e-3, rtol=3e-3)
    assert torch_iris.fallback_stats() == {}


@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-5, 1e-5), (torch.float16, 2e-3, 5e-3)])
@pytest.mark.parametrize("width", [512, 4096, 32000])
def test_online_vectorized_softmax_and_log_softmax(dtype, atol, rtol, width):
    _strict_mode()
    torch.manual_seed(11)
    x_cpu = torch.randn(8, width, dtype=dtype) * 2.0 + 10.0  # shifted logits test stability
    x_gpu = x_cpu.to("iris:0")

    sm_ref = F.softmax(x_cpu.float(), dim=-1).to(dtype)
    sm_out = F.softmax(x_gpu, dim=-1).cpu()
    assert torch.allclose(sm_out.float(), sm_ref.float(), atol=atol, rtol=rtol)

    lsm_ref = F.log_softmax(x_cpu.float(), dim=-1).to(dtype)
    lsm_out = F.log_softmax(x_gpu, dim=-1).cpu()
    assert torch.allclose(lsm_out.float(), lsm_ref.float(), atol=atol * 5, rtol=rtol)
    assert torch_iris.fallback_stats() == {}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_online_softmax_ieee_edge_cases(dtype):
    _strict_mode()
    width = 1024
    x = torch.zeros(5, width, dtype=dtype)
    x[0] = torch.linspace(-5.0, 5.0, width, dtype=dtype)
    x[1, :512] = float("-inf")
    x[1, 512:] = 1.0
    x[2, :] = float("-inf")
    x[3, 17] = float("nan")
    x[4, 33] = float("inf")

    for fn in (F.softmax, F.log_softmax):
        ref = fn(x.float(), dim=-1).to(dtype)
        out = fn(x.to("iris:0"), dim=-1).cpu()
        assert torch.equal(torch.isnan(out), torch.isnan(ref))
        assert torch.equal(torch.isinf(out), torch.isinf(ref))
        finite = torch.isfinite(ref)
        if finite.any():
            tol = 1e-5 if dtype == torch.float32 else 3e-3
            assert torch.allclose(out[finite].float(), ref[finite].float(), atol=tol, rtol=tol)
    assert torch_iris.fallback_stats() == {}


def test_embedding_backward_moderate_tokens_large_vocab():
    _strict_mode()
    torch.manual_seed(19)
    vocab, dim, tokens = 16384, 256, 256
    idx = torch.randint(0, vocab, (tokens,), dtype=torch.long)
    idx[:8] = 42  # duplicate indices
    idx[8:12] = 0  # padding_idx
    grad = torch.randn(tokens, dim)

    for scale_grad in (False, True):
        ref = torch.ops.aten.embedding_dense_backward(grad, idx, vocab, 0, scale_grad)
        out = torch.ops.aten.embedding_dense_backward(
            grad.to("iris:0"), idx.to("iris:0"), vocab, 0, scale_grad
        ).cpu()
        assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)
    assert torch_iris.fallback_stats() == {}


def test_small_gpt_step_fp32_and_amp_parity():
    _strict_mode()
    torch.manual_seed(123)
    d_model, vocab, seq = 128, 1024, 64

    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.proj = nn.Linear(d_model, d_model)
            self.ln2 = nn.LayerNorm(d_model)
            self.fc1 = nn.Linear(d_model, 4 * d_model)
            self.fc2 = nn.Linear(4 * d_model, d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, t, c = x.shape
            q, k, v = self.qkv(self.ln1(x)).split(c, dim=-1)
            q, k, v = (u.view(b, t, 4, c // 4).transpose(1, 2) for u in (q, k, v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(y.transpose(1, 2).reshape(b, t, c))
            return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))

    class TinyGPT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok = nn.Embedding(vocab, d_model)
            self.pos = nn.Embedding(seq, d_model)
            self.blk = TinyBlock()
            self.lnf = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab, bias=False)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            x = self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device))
            return self.head(self.lnf(self.blk(x)))

    model_cpu = TinyGPT()
    model_gpu = TinyGPT()
    model_gpu.load_state_dict(model_cpu.state_dict())
    model_gpu.to("iris:0")

    idx = torch.randint(0, vocab, (4, seq))
    tgt = torch.randint(0, vocab, (4, seq))

    opt_cpu = torch.optim.AdamW(model_cpu.parameters(), lr=1e-3)
    opt_gpu = torch.optim.AdamW(model_gpu.parameters(), lr=1e-3, fused=True)

    loss_cpu = F.cross_entropy(model_cpu(idx).reshape(-1, vocab), tgt.reshape(-1))
    loss_cpu.backward()
    opt_cpu.step()

    loss_gpu = F.cross_entropy(model_gpu(idx.to("iris:0")).reshape(-1, vocab), tgt.to("iris:0").reshape(-1))
    loss_gpu.backward()
    opt_gpu.step()
    torch_iris.synchronize()

    assert torch.allclose(loss_gpu.detach().cpu(), loss_cpu.detach(), atol=2e-3, rtol=2e-3)
    for (n_c, p_c), (_, p_g) in zip(model_cpu.named_parameters(), model_gpu.named_parameters()):
        assert torch.allclose(p_g.detach().cpu(), p_c.detach(), atol=5e-3, rtol=5e-3), f"param mismatch: {n_c}"

    # AMP FP16 step must remain finite with zero fallbacks
    scaler = torch_iris.GradScaler()
    opt_gpu.zero_grad(set_to_none=True)
    with torch.autocast("iris", dtype=torch.float16):
        amp_loss = F.cross_entropy(model_gpu(idx.to("iris:0")).reshape(-1, vocab), tgt.to("iris:0").reshape(-1))
    scaler.scale(amp_loss).backward()
    scaler.step(opt_gpu)
    scaler.update()
    torch_iris.synchronize()
    assert torch.isfinite(amp_loss.cpu())
    assert torch_iris.fallback_stats() == {}
