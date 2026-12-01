"""Phase-by-phase performance & regression benchmark modeled on torch_iris_bottleneck_benchmark.ipynb."""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
import torch_iris


DEVICE = "iris:0"


def sync() -> None:
    torch_iris.synchronize()


def free_all() -> None:
    gc.collect()
    torch_iris.empty_cache()


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def bench(
    results: dict[str, Any],
    group: str,
    name: str,
    fn: Callable[[], Any],
    *,
    reps: int = 7,
    warmup: int = 2,
    inner: int = 1,
    flops: float | None = None,
    nbytes: float | None = None,
) -> dict[str, Any] | None:
    try:
        for _ in range(warmup):
            fn()
        sync()
        samples: list[float] = []
        for _ in range(reps):
            sync()
            t0 = time.perf_counter()
            for _ in range(inner):
                fn()
            sync()
            samples.append((time.perf_counter() - t0) / inner)
    except Exception as exc:
        results.setdefault(group, {})[name] = {"error": f"{type(exc).__name__}: {exc}"}
        return None

    med = statistics.median(samples)
    row: dict[str, Any] = {
        "median_ms": med * 1e3,
        "min_ms": min(samples) * 1e3,
        "p90_ms": pct(samples, 0.9) * 1e3,
    }
    if flops is not None and med > 0:
        row["tflops"] = flops / med / 1e12
    if nbytes is not None and med > 0:
        row["gbps"] = nbytes / med / 1e9
    results.setdefault(group, {})[name] = row
    return row


def measure_subprocess_startup(extra_env: dict[str, str] | None = None) -> float:
    """Measure fresh-process import + first kernel launch in milliseconds."""
    code = (
        "import time, torch, torch_iris; "
        "t0 = time.perf_counter(); "
        "x = torch.ones(16, device='iris:0'); "
        "y = x + x; "
        "torch_iris.synchronize(); "
        "print(f'{(time.perf_counter() - t0) * 1e3:.3f}')"
    )
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    return float(out.strip().splitlines()[-1])


class _GPTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(c, dim=-1)
        q, k, v = (u.view(b, t, self.n_heads, c // self.n_heads).transpose(1, 2) for u in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, c))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class _SmallGPT(nn.Module):
    def __init__(self, d_model: int = 256, n_layers: int = 4, n_heads: int = 4, vocab: int = 4096, ctx: int = 128) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(ctx, d_model)
        self.blocks = nn.ModuleList([_GPTBlock(d_model, n_heads) for _ in range(n_layers)])
        self.lnf = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.lnf(x))


class _OpCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.counts: dict[str, int] = {}

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        name = str(func).replace("aten.", "")
        self.counts[name] = self.counts.get(name, 0) + 1
        return func(*args, **(kwargs or {}))


def run_benchmark(tag: str, reps: int, skip_startup: bool) -> dict[str, Any]:
    assert torch_iris.is_available(), "Intel Iris Xe device unavailable"
    torch.manual_seed(0)
    torch_iris.manual_seed(0)
    torch_iris.set_cpu_fallback_enabled(False)
    torch_iris.reset_fallback_stats()

    results: dict[str, Any] = {
        "meta": {
            "tag": tag,
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
            "torch": torch.__version__,
            "torch_iris": getattr(torch_iris, "__version__", "?"),
            "device": torch_iris.device_name(),
        },
        "summary": {},
    }

    # 0. Startup / JIT time (warm subprocess launch)
    if not skip_startup:
        warm1 = measure_subprocess_startup()
        warm2 = measure_subprocess_startup()
        results.setdefault("startup", {})["first_kernel_ms_run1"] = {"median_ms": warm1}
        results.setdefault("startup", {})["first_kernel_ms_run2"] = {"median_ms": warm2}
        results["summary"]["startup_ms"] = min(warm1, warm2)

    # 1. Latency floors
    x1 = torch.ones(1, device=DEVICE)
    sync_samples = []
    for _ in range(100):
        t0 = time.perf_counter()
        sync()
        sync_samples.append((time.perf_counter() - t0) * 1e3)
    results.setdefault("latency", {})["sync_idle"] = {"median_ms": statistics.median(sync_samples)}
    bench(results, "latency", "tiny_add_sync", lambda: x1 + x1, reps=25)
    bench(results, "latency", "tiny_add_pipelined_200", lambda: x1 + x1, reps=7, inner=200)
    sync()
    t0 = time.perf_counter()
    for _ in range(300):
        _ = x1 + x1
    cpu_submit_ms = (time.perf_counter() - t0) / 300 * 1e3
    sync()
    results["latency"]["cpu_submit_tiny"] = {"median_ms": cpu_submit_ms}
    del x1
    free_all()

    # 2. Memory movement, casts, allocator
    n16 = 16 * (1 << 20) // 4
    d1 = torch.empty(n16, device=DEVICE)
    d2 = torch.empty(n16, device=DEVICE)
    bench(results, "memory", "d2d_copy_16mb", lambda: d2.copy_(d1), reps=reps, nbytes=8 * n16)
    del d1, d2
    free_all()

    ncast = 4 * (1 << 20)
    a32 = torch.randn(ncast, device=DEVICE)
    a16 = a32.half()
    bench(results, "memory", "cast_fp32_to_fp16_4m", lambda: a32.half(), reps=reps, inner=3, nbytes=6 * ncast)
    bench(results, "memory", "cast_fp16_to_fp32_4m", lambda: a16.float(), reps=reps, inner=3, nbytes=6 * ncast)
    del a32, a16
    free_all()

    # Allocator: warm exact, dynamic-size growing shapes (tests bucketing), small blocks
    t_warm = torch.empty(n16, device=DEVICE)
    del t_warm
    bench(results, "memory", "alloc_warm_16mb", lambda: torch.empty(n16, device=DEVICE), reps=15)

    def dynamic_alloc_cycle() -> None:
        for step in range(1, 33):
            buf = torch.empty(step * 4096 + 17, device=DEVICE)
            del buf

    bench(results, "memory", "alloc_dynamic_32_sizes", dynamic_alloc_cycle, reps=reps)

    def dynamic_decode_cycle() -> None:
        # Simulates autoregressive KV/activation growth (seq_len growing by 1)
        for seq_len in range(64, 128):
            buf = torch.empty((1, 12, seq_len, 64), device=DEVICE)
            del buf

    bench(results, "memory", "alloc_decode_grow_64", dynamic_decode_cycle, reps=reps)

    def small_alloc_500() -> None:
        items = [torch.empty(1024, device=DEVICE) for _ in range(500)]
        del items

    bench(results, "memory", "alloc_500x4kb", small_alloc_500, reps=reps)
    free_all()

    # 3. Matmul sweep (GPT shapes: T=256, D=768)
    d_model, vocab, seq = 768, 32000, 256
    mm_cases = [
        ("qkv", seq, d_model, 3 * d_model),
        ("mlp_up", seq, d_model, 4 * d_model),
        ("head", seq, d_model, vocab),
    ]
    for dtn, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        for label, m, k, n in mm_cases:
            for kind, mm_m, mm_k, mm_n, ta, tb in (
                ("fwd", m, k, n, False, False),
                ("dgrad", m, n, k, False, True),
                ("wgrad", k, m, n, True, False),
            ):
                a = torch.randn(mm_k, mm_m, device=DEVICE, dtype=dt).t() if ta else torch.randn(mm_m, mm_k, device=DEVICE, dtype=dt)
                b = torch.randn(mm_n, mm_k, device=DEVICE, dtype=dt).t() if tb else torch.randn(mm_k, mm_n, device=DEVICE, dtype=dt)
                bench(
                    results,
                    "matmul",
                    f"mm_{label}_{dtn}_{kind}",
                    lambda a=a, b=b: a @ b,
                    reps=reps,
                    flops=2 * mm_m * mm_k * mm_n,
                )
                del a, b
    free_all()

    # 4 & 5. Forward and backward ops at GPT shapes
    x = torch.randn(seq, d_model, device=DEVICE)
    x4 = torch.randn(seq, 4 * d_model, device=DEVICE)
    x4_h = x4.half()
    lg = torch.randn(seq, vocab, device=DEVICE)
    tg = torch.randint(0, vocab, (seq,), device=DEVICE)
    ix = torch.randint(0, vocab, (1, seq), device=DEVICE)
    ew = torch.randn(vocab, d_model, device=DEVICE)
    lw = torch.ones(d_model, device=DEVICE)
    lb = torch.zeros(d_model, device=DEVICE)
    qh = torch.randn(1, 12, seq, 64, device=DEVICE)

    bench(results, "ops", "add_fp32_256x3072", lambda: x4 + x4, reps=reps, inner=5, nbytes=12 * x4.numel())
    bench(results, "ops", "add_fp16_256x3072", lambda: x4_h + x4_h, reps=reps, inner=5, nbytes=6 * x4_h.numel())
    bench(results, "ops", "silu_fp16_256x3072", lambda: F.silu(x4_h), reps=reps, inner=5, nbytes=4 * x4_h.numel())
    bench(results, "ops", "gelu_fp32_256x3072", lambda: F.gelu(x4), reps=reps, inner=5, nbytes=8 * x4.numel())
    bench(results, "ops", "layer_norm_fp32_256x768", lambda: F.layer_norm(x, (d_model,), lw, lb), reps=reps, inner=5)
    bench(results, "ops", "softmax_fp32_256x32k", lambda: torch.softmax(lg, -1), reps=reps, inner=3)
    bench(results, "ops", "cross_entropy_256x32k", lambda: F.cross_entropy(lg, tg), reps=reps, inner=3)
    bench(results, "ops", "transpose_attn_contig", lambda: qh.transpose(1, 2).contiguous(), reps=reps, inner=5)
    mask_attn = torch.triu(torch.ones((1, 1, seq, seq), dtype=torch.bool, device=DEVICE), diagonal=1)
    scores_attn = torch.randn((1, 12, seq, seq), device=DEVICE)
    neg_inf_dev = torch.tensor(float("-inf"), device=DEVICE)
    bench(results, "ops", "masked_fill_dev_scalar", lambda: scores_attn.masked_fill_(mask_attn, neg_inf_dev), reps=reps, inner=5)
    bench(results, "ops", "dropout_fwd_256x3072", lambda: F.dropout(x4, p=0.1, training=True), reps=reps, inner=5)
    x4_tmp = x4.clone()
    bench(results, "ops", "inplace_sub_clamp_256x3072", lambda: x4_tmp.sub_(x4, alpha=0.01).clamp_(-1.0, 1.0), reps=reps, inner=5)
    bag_idx = torch.randint(0, 4096, (2048,), device=DEVICE)
    bag_off = torch.arange(0, 2048, 16, device=DEVICE)
    bag_w = torch.randn(4096, 256, device=DEVICE)
    bench(results, "ops", "embedding_bag_128bags", lambda: F.embedding_bag(bag_idx, bag_w, bag_off), reps=reps, inner=3)
    del mask_attn, scores_attn, neg_inf_dev, x4_tmp, bag_idx, bag_off, bag_w

    def bench_bwd(op_name: str, fn: Callable[..., torch.Tensor], inputs: list[torch.Tensor]) -> None:
        ins = [t.detach().clone().requires_grad_(t.is_floating_point()) for t in inputs]
        out = fn(*ins)
        grad_out = torch.randn_like(out)
        wrt = [t for t in ins if t.requires_grad]
        bench(results, "bwd", op_name, lambda: torch.autograd.grad(out, wrt, grad_out, retain_graph=True), reps=reps, inner=2)

    bench_bwd("layer_norm_bwd", lambda a, w, b: F.layer_norm(a, (d_model,), w, b), [x, lw, lb])
    bench_bwd("softmax_bwd_256x32k", lambda a: torch.softmax(a, -1), [lg])
    bench_bwd("embedding_bwd_256", F.embedding, [ix, ew])
    bench_bwd("sdpa_causal_bwd", lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True), [qh, qh, qh])

    # Large-token embedding backward (>4096 tokens)
    ix_big = torch.randint(0, 8192, (2, 2560), device=DEVICE)
    ew_big = torch.randn(8192, 256, device=DEVICE)
    bench_bwd("embedding_bwd_5120tok", F.embedding, [ix_big, ew_big])
    del x, x4, x4_h, lg, tg, ix, ew, lw, lb, qh, ix_big, ew_big
    free_all()

    # 7. Optimizer / GradScaler / clip_grad_norm_
    p_shapes = [(4096, 256), (128, 256)] + [(256,), (256,), (768, 256), (768,), (256, 256), (256,), (1024, 256), (1024,), (256, 1024), (256,)] * 4
    params = [nn.Parameter(torch.randn(*s, device=DEVICE) * 0.02) for s in p_shapes]
    for p in params:
        p.grad = torch.randn_like(p) * 0.01

    for label, kw in (
        ("adamw_standard", {"foreach": False}),
        ("adamw_foreach", {"foreach": True}),
        ("adamw_fused", {"fused": True}),
    ):
        opt = torch.optim.AdamW(params, lr=1e-4, **kw)
        bench(results, "opt", label, opt.step, reps=reps)
        del opt
        free_all()

    bench(results, "opt", "clip_grad_norm", lambda: torch.nn.utils.clip_grad_norm_(params, 1.0), reps=reps)

    scaler = torch_iris.GradScaler()
    opt_sc = torch.optim.AdamW(params, lr=1e-4, fused=True)
    loss0 = torch.ones((), device=DEVICE, requires_grad=True)

    def scaler_unscale_step() -> None:
        for p in params:
            p.grad = torch.randn_like(p) * 0.01
        scaler.scale(loss0)
        scaler.unscale_(opt_sc)
        scaler.step(opt_sc)
        scaler.update()

    bench(results, "opt", "gradscaler_fused_step", scaler_unscale_step, reps=reps)
    del opt_sc, scaler, loss0, params
    free_all()

    # 8 & 9. Small GPT end-to-end step (FP32 & AMP) + op trace
    for label, use_amp, use_fused in (
        ("gpt_small_fp32_fused", False, True),
        ("gpt_small_amp_fused", True, True),
    ):
        model = _SmallGPT().to(DEVICE)
        model.head.weight = model.tok.weight
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=use_fused)
        scaler = torch_iris.GradScaler() if use_amp else None
        data = torch.randint(0, 4096, (2, 129), device=DEVICE)
        xb, yb = data[:, :-1].contiguous(), data[:, 1:].contiguous()

        def step() -> None:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("iris", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

        row = bench(results, "e2e", label, step, reps=reps, warmup=2)
        if row is not None:
            row["tokens_per_s"] = (2 * 128) / (row["median_ms"] * 1e-3)

        # Op trace (no-sync) on 1 step
        with _OpCounter() as counter:
            step()
            sync()
        results.setdefault("trace", {})[label] = {
            "total_ops": sum(counter.counts.values()),
            "item_syncs": counter.counts.get("_local_scalar_dense.default", 0) + counter.counts.get("_local_scalar_dense", 0),
            "to_copy_ops": counter.counts.get("_to_copy.default", 0) + counter.counts.get("_to_copy", 0),
        }
        del model, opt, scaler, data, xb, yb
        free_all()

    results["summary"]["fallbacks"] = torch_iris.fallback_stats()
    assert not results["summary"]["fallbacks"], f"Unexpected CPU fallbacks: {results['summary']['fallbacks']}"
    return results


def compare_reports(base_path: Path, cand_path: Path, regression_threshold: float = 1.15) -> int:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    print(f"Compare: BASE={base['meta'].get('tag')} ({base['meta'].get('torch_iris')}) -> "
          f"CAND={cand['meta'].get('tag')} ({cand['meta'].get('torch_iris')})  [speedup > 1.00x is faster]")
    print(f"{'group':<9s} {'metric':<30s} {'base ms':>10s} {'cand ms':>10s} {'speedup':>9s}  status")
    regressions = 0
    for grp in ("startup", "latency", "memory", "matmul", "ops", "bwd", "opt", "e2e"):
        b_grp = base.get(grp, {})
        c_grp = cand.get(grp, {})
        for name in b_grp:
            if name not in c_grp:
                continue
            vb, vc = b_grp[name], c_grp[name]
            if not isinstance(vb, dict) or not isinstance(vc, dict):
                continue
            mb, mc = vb.get("median_ms"), vc.get("median_ms")
            if not mb or not mc:
                continue
            speedup = mb / mc
            flag = ""
            if mc > mb * regression_threshold and (mc - mb) > 0.08:
                flag = "REGRESSION"
                regressions += 1
            elif speedup >= 1.15:
                flag = "IMPROVED"
            print(f"{grp:<9s} {name:<30s} {mb:10.3f} {mc:10.3f} {speedup:8.2f}x  {flag}")
    for grp in ("trace",):
        for name, tb in base.get(grp, {}).items():
            tc = cand.get(grp, {}).get(name)
            if tc:
                print(f"trace     {name:<30s} ops {tb['total_ops']}->{tc['total_ops']}, "
                      f".item() {tb['item_syncs']}->{tc['item_syncs']}, _to_copy {tb['to_copy_ops']}->{tc['to_copy_ops']}")
    print(f"Regressions (> {(regression_threshold - 1) * 100:.0f}% & > 0.08ms): {regressions}")
    return regressions


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or compare torch-iris phase benchmarks.")
    parser.add_argument("--tag", default="run", help="Label for this benchmark run")
    parser.add_argument("--reps", type=int, default=7, help="Timed repetitions per case")
    parser.add_argument("--output", type=Path, help="Output JSON path")
    parser.add_argument("--skip-startup", action="store_true", help="Skip fresh-process startup timing")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BASE", "CAND"), help="Compare two JSON files")
    args = parser.parse_args()

    if args.compare:
        compare_reports(args.compare[0], args.compare[1])
        return 0

    report = run_benchmark(args.tag, args.reps, args.skip_startup)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")
    for grp in ("startup", "latency", "memory", "matmul", "ops", "bwd", "opt", "e2e"):
        for name, row in report.get(grp, {}).items():
            if "median_ms" in row:
                extra = ""
                if "tflops" in row:
                    extra += f"  {row['tflops']:.3f} TFLOPS"
                if "gbps" in row:
                    extra += f"  {row['gbps']:.1f} GB/s"
                if "tokens_per_s" in row:
                    extra += f"  {row['tokens_per_s']:.1f} tok/s"
                print(f"{grp:<8s} {name:<30s} {row['median_ms']:9.3f} ms{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
