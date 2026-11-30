"""Reproduce Iris Xe training bottlenecks in serial, isolated subprocesses."""

import argparse
import ctypes
import gc
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter


MIB = 1 << 20
DEVICE = "iris:0"
DEFAULT_CASES = (
    "allocation", "mm-small", "mm-fp32", "mm-fp16", "linear-backward", "bmm-backward",
    "sdpa-backward", "embedding-backward", "cast", "download",
)
CASES = (
    *DEFAULT_CASES, "sdpa-math-backward",
    "sdpa-amp-backward", "sdpa-math-amp-backward", "cast-transpose", "mm-nt", "mm-tn", "mm-deep-k",
    "broadcast-weight-backward", "singleton-reduction",
    "adamw-contiguous", "adamw-strided", "pointwise-dense",
    "gpt-small-fp32", "gpt-small-amp", "gpt-small-fused-fp32", "gpt-small-fused-amp",
    "gpt-mid-fp32", "gpt-mid-amp", "gpt-mid-b4-amp",
    "gpt-base-fp32", "gpt-base-amp", "gpt-base-b4-amp", "gpt-base-trace",
)


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64) for name in (
            "total", "available", "commit_limit", "available_commit", "virtual",
            "available_virtual", "available_extended",
        )
    ]


def available_memory():
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise RuntimeError("GlobalMemoryStatusEx failed")
    return status.available


class ProcessMemory(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("page_faults", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in (
            "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
            "peak_nonpaged_pool", "nonpaged_pool", "commit", "peak_commit", "private_usage",
        )
    ]


def process_memory():
    stats = ProcessMemory()
    stats.size = ctypes.sizeof(stats)
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = ctypes.c_void_p
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(process()), ctypes.byref(stats), stats.size):
        raise RuntimeError("GetProcessMemoryInfo failed")
    return {"peak_working_set_bytes": stats.peak_working_set, "peak_commit_bytes": stats.peak_commit}


def prepare(case, torch):
    from torch.nn import functional as F

    def rand(*shape, dtype=torch.float32):
        return torch.randn(shape, device=DEVICE, dtype=dtype)

    if case == "allocation":
        return lambda: torch.empty(MIB // 4, device=DEVICE), {"bytes": MIB}
    if case in {"cast", "cast-transpose"}:
        source = rand(1 << 24) if case == "cast" else rand(4096, 4096).t()
        return source.half, {"elements": source.numel(), "bytes": source.numel() * 6,
                             "strides": list(source.stride())}
    if case == "download":
        source = torch.zeros(128 * MIB // 4, device=DEVICE)
        return source.cpu, {"bytes": 128 * MIB}
    if case.startswith("mm-"):
        dtype = torch.float16 if case == "mm-fp16" else torch.float32
        size = 128 if case == "mm-small" else 2048
        if case == "mm-nt":
            a, b = rand(256, 3072), rand(768, 3072).t()
        elif case == "mm-tn":
            a, b = rand(256, 3072).t(), rand(256, 768)
        elif case == "mm-deep-k":
            a, b = rand(256, 8192), rand(8192, 512)
        else:
            a, b = (rand(size, size, dtype=dtype) for _ in range(2))
        return lambda: a @ b, {"shapes": [list(a.shape), list(b.shape)],
                               "strides": [list(a.stride()), list(b.stride())],
                               "flops": 2 * a.shape[0] * a.shape[1] * b.shape[1], "dtype": str(dtype)}
    if case == "linear-backward":
        a, w = rand(256, 768).requires_grad_(), rand(32000, 768).requires_grad_()
        output = F.linear(a, w)
        gradient = rand(*output.shape)
        return (lambda: torch.autograd.grad(output, (a, w), gradient, retain_graph=True),
                {"tokens": 256, "input_width": 768, "output_width": 32000})
    if case == "broadcast-weight-backward":
        a, w = rand(4, 128, 192).requires_grad_(), rand(4096, 192).requires_grad_()
        output = a @ w.t()
        gradient = rand(*output.shape)
        return (lambda: torch.autograd.grad(output, (a, w), gradient, retain_graph=True),
                {"left": list(a.shape), "weight": list(w.shape)})
    if case == "singleton-reduction":
        tensor = rand(1, 192, 4096)
        return lambda: tensor.sum(0), {"shape": list(tensor.shape), "dimension": 0}
    if case == "pointwise-dense":
        a, b = (rand(4096, 4096).t() for _ in range(2))
        return lambda: a.add_(b, alpha=0.25), {"shape": list(a.shape), "strides": list(a.stride())}
    if case.startswith("adamw-"):
        values, grad = (rand(2048, 2048) for _ in range(2))
        if case == "adamw-strided":
            values, grad = values.t(), grad.t()
        parameter = torch.nn.Parameter(values)
        parameter.grad = grad
        optimizer = torch.optim.AdamW([parameter], fused=True)
        return optimizer.step, {"shape": list(values.shape), "strides": list(values.stride())}
    if case == "bmm-backward":
        a, b = (rand(1, 256, 64, 12).transpose(2, 3).transpose(1, 2).requires_grad_()
                for _ in range(2))
        output = a @ b.transpose(-1, -2)
        gradient = rand(*output.shape)
        return (lambda: torch.autograd.grad(output, (a, b), gradient, retain_graph=True),
                {"shape": list(a.shape), "strides": list(a.stride())})
    if case.startswith("sdpa-"):
        dtype = torch.float16 if "amp" in case else torch.float32
        q, k, v = (rand(1, 12, 256, 64, dtype=dtype).requires_grad_() for _ in range(3))
        if case.startswith("sdpa-math-"):
            output = torch.ops.aten._scaled_dot_product_attention_math(q, k, v, is_causal=True)[0]
        else:
            output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        gradient = rand(*output.shape)
        return (lambda: torch.autograd.grad(output, (q, k, v), gradient, retain_graph=True),
                {"shape": list(q.shape), "causal": True, "dtype": str(dtype)})
    if case == "embedding-backward":
        indices = torch.randint(32000, (1, 256), device=DEVICE)
        weight = rand(32000, 768).requires_grad_()
        output = F.embedding(indices, weight)
        gradient = rand(*output.shape)
        return (lambda: torch.autograd.grad(output, weight, gradient, retain_graph=True),
                {"indices": list(indices.shape), "weight": list(weight.shape)})
    from parity.performance_gpt import prepare_gpt

    return prepare_gpt(case)


def cleanup(torch_iris):
    torch_iris.synchronize()
    gc.collect()
    torch_iris.empty_cache()


def worker(case, args):
    import torch
    import torch_iris

    torch.set_num_threads(2)
    torch.manual_seed(2026)
    torch_iris.manual_seed(2026)
    torch_iris.set_cpu_fallback_enabled(False)
    torch_iris.reset_fallback_stats()
    cleanup(torch_iris)
    torch_iris.reset_peak_memory_stats()
    minimum_available = available_memory()
    stop = Event()

    def sample():
        nonlocal minimum_available
        while not stop.wait(0.025):
            minimum_available = min(minimum_available, available_memory())

    def check_headroom(extra=0):
        if min(minimum_available, available_memory()) < (args.min_available_mib + extra) * MIB:
            raise MemoryError(f"insufficient physical memory for {case} at configured headroom")

    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    step = result = check_training = None
    row = {"case": case, "version": torch_iris.__version__, "python": sys.version.split()[0],
           "torch": torch.__version__,
           "warmup": args.warmup, "repeats": args.repeats, "min_available_mib": args.min_available_mib,
           "device": vars(torch_iris.get_device_properties())}
    try:
        extra = 0
        if case in {"embedding-backward", "linear-backward", "download"}:
            extra = 320
        if case.startswith("adamw-"):
            extra = 160
        if case == "pointwise-dense":
            extra = 220
        if case.startswith("gpt-base"):
            # FP32 weights, gradients and Adam moments already require about 1.64 GiB.
            extra = 2000 if case == "gpt-base-fp32" else 2300
            if case.endswith("trace"):
                extra = 1300  # Forward and backward only, without optimizer state.
        elif case.startswith("gpt-mid"):
            extra = 450 if "b4" in case else 350
        check_headroom(extra)
        step, row["workload"] = prepare(case, torch)
        trace = row["workload"].pop("trace", None)
        check_training = row["workload"].pop("check_training", None)
        torch_iris.synchronize()
        elapsed, submit, live = [], [], []
        for i in range(args.warmup + args.repeats):
            check_headroom()
            t0 = perf_counter()
            result = step()
            enqueued = perf_counter()
            torch_iris.synchronize()
            finished = perf_counter()
            if i >= args.warmup:
                elapsed.append((finished - t0) * 1000)
                submit.append((enqueued - t0) * 1000)
                if check_training:
                    live.append(torch_iris.memory_allocated())
            if check_training and i == args.warmup + args.repeats - 1:
                loss = result.item()
                if not math.isfinite(loss):
                    raise RuntimeError(f"nonfinite training loss in {case}: {loss}")
                row["training"] = {"final_loss": loss, "optimizer_updates": check_training(),
                                   "live_iris_bytes": live}
            result = None
            check_headroom()
        median_ms = statistics.median(elapsed)
        row.update(samples_ms=elapsed, median_ms=median_ms,
                   mad_ms=statistics.median(abs(x - median_ms) for x in elapsed),
                   host_call_samples_ms=submit, host_call_median_ms=statistics.median(submit),
                   iris_memory=torch_iris.memory_stats(), process_memory=process_memory(),
                   fallbacks=torch_iris.fallback_stats())
        if "tokens_per_step" in row["workload"]:
            row["tokens_per_second"] = 1000 * row["workload"]["tokens_per_step"] / row["median_ms"]
        if trace is not None:
            row["trace"] = trace.summary(args.warmup)
        if args.kernel_profile and hasattr(torch_iris._C, "_begin_kernel_profile"):
            try:
                check_headroom()
                torch_iris._C._begin_kernel_profile()
                try:
                    step()
                    torch_iris.synchronize()
                finally:
                    profile = torch_iris._C._end_kernel_profile()
                check_headroom()
                row["kernel_profile"] = profile
            except (MemoryError, torch.OutOfMemoryError) as exc:
                row["profile_skipped"] = str(exc)
    except (MemoryError, torch.OutOfMemoryError) as exc:
        row.update(skipped=str(exc), iris_memory=torch_iris.memory_stats(),
                   process_memory=process_memory(), fallbacks=torch_iris.fallback_stats())
    finally:
        del step, result, check_training
        cleanup(torch_iris)
        stop.set()
        monitor.join()
        row["minimum_available_bytes"] = minimum_available
        row["post_cleanup_iris_memory"] = torch_iris.memory_stats()
    return row


def suite(args):
    results = []
    for case in args.cases or DEFAULT_CASES:
        command = [sys.executable, "-m", "parity.performance", "--worker", case,
                   "--warmup", str(args.warmup), "--repeats", str(args.repeats),
                   "--min-available-mib", str(args.min_available_mib)]
        if args.kernel_profile:
            command.append("--kernel-profile")
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"{case} worker exited with {result.returncode}\n{result.stderr}")
        row = json.loads(result.stdout)
        results.append(row)
        if args.output:
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        value = f"{row['median_ms']:.4f} ms" if "median_ms" in row else row["skipped"]
        print(f"{row['version']}  {case}  {value}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", dest="cases", choices=CASES)
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--min-available-mib", type=int, default=1536)
    parser.add_argument("--kernel-profile", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1 or args.min_available_mib < 1:
        parser.error("warmup, repeats and minimum available memory must be positive")
    if args.worker:
        print(json.dumps(worker(args.worker, args)))
    else:
        suite(args)


if __name__ == "__main__":
    main()
