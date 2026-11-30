"""Reproduce Iris Xe training bottlenecks in serial, isolated subprocesses."""

import argparse
import ctypes
import gc
from importlib.metadata import version
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter, time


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
    "allocation-16", "allocation-128", "allocation-cold-1", "allocation-cold-16", "allocation-cold-128",
    "allocation-mixed", "cast-to-fp32", "cast-strided-to-fp32", "add-forward", "clone-forward", "layernorm-forward", "gelu-forward",
    "softmax-forward", "cross-entropy-forward", "transpose-copy", "adamw-standard", "adamw-foreach",
    "clip-grad", "clip-grad-norm", "clip-grad-scale", "bandwidth-copy", "bandwidth-add", "sync-idle", "transpose-attention-copy",
    "gpt-small-fp32", "gpt-small-amp", "gpt-small-fused-fp32", "gpt-small-fused-amp",
    "gpt-small-trace", "gpt-small-phases-fp32", "gpt-small-phases-amp", "gpt-small-inference-fp32",
    "gpt-mid-fp32", "gpt-mid-amp", "gpt-mid-b4-amp", "gpt-mid-fused-fp32",
    "gpt-mid-phases-fp32", "gpt-mid-phases-fused-fp32",
    "gpt-base-fp32", "gpt-base-amp", "gpt-base-b2-amp", "gpt-base-b4-amp", "gpt-base-trace",
)


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64) for name in (
            "total", "available", "commit_limit", "available_commit", "virtual",
            "available_virtual", "available_extended",
        )
    ]


def system_memory():
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise RuntimeError("GlobalMemoryStatusEx failed")
    return status


def available_memory():
    return system_memory().available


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
    return {"peak_working_set_bytes": stats.peak_working_set, "peak_commit_bytes": stats.peak_commit,
            "process_page_faults": stats.page_faults}


def prepare(case, torch):
    from torch.nn import functional as F

    def rand(*shape, dtype=torch.float32):
        return torch.randn(shape, device=DEVICE, dtype=dtype)

    if case == "sync-idle":
        return lambda: None, {}
    if case == "bandwidth-copy":
        data = rand(16 * MIB)
        return data.clone, {"bytes": 2 * data.nbytes}
    if case == "bandwidth-add":
        a, b = rand(12 * MIB), rand(12 * MIB)
        return lambda: a + b, {"bytes": 3 * a.nbytes}
    if case == "allocation-mixed":
        sizes = (1, 16, 128, 1, 64, 16, 128, 1)

        def cycle():
            for size in sizes:
                tensor = torch.empty(size * MIB // 4, device=DEVICE)
                del tensor

        return cycle, {"sizes_mib": sizes, "requests_per_sample": len(sizes)}
    if case.startswith("allocation"):
        size = int(case.rsplit("-", 1)[-1]) if "-" in case else 1
        return lambda: torch.empty(size * MIB // 4, device=DEVICE), {"bytes": size * MIB}
    if case in {"cast", "cast-transpose", "cast-to-fp32", "cast-strided-to-fp32"}:
        if case.endswith("to-fp32"):
            source = (rand(512, 4096, dtype=torch.float16)[::2, ::2] if case == "cast-strided-to-fp32"
                      else rand(1 << 24, dtype=torch.float16))
            convert = source.float
        else:
            source = rand(1 << 24) if case == "cast" else rand(4096, 4096).t()
            convert = source.half
        return convert, {"elements": source.numel(), "bytes": source.numel() * 6,
                         "strides": list(source.stride()), "input_dtype": str(source.dtype)}
    if case == "transpose-attention-copy":
        a = rand(1, 12, 256, 64).transpose(1, 2)
        return a.contiguous, {"shape": list(a.shape), "strides": list(a.stride())}
    if case in {"add-forward", "clone-forward", "layernorm-forward", "gelu-forward", "transpose-copy"}:
        a = rand(256, 3072 if case == "gelu-forward" else 768)
        if case == "add-forward":
            b = rand(*a.shape)
            step = lambda: a + b
        elif case == "clone-forward":
            step = a.clone
        elif case == "layernorm-forward":
            step = lambda: F.layer_norm(a, (a.shape[-1],))
        elif case == "gelu-forward":
            step = lambda: F.gelu(a)
        else:
            a = a.t()
            step = a.contiguous
        return step, {"shape": list(a.shape), "strides": list(a.stride())}
    if case in {"softmax-forward", "cross-entropy-forward"}:
        logits = rand(256, 32000)
        if case == "softmax-forward":
            step = lambda: logits.softmax(-1)
        else:
            target = torch.randint(32000, (256,), device=DEVICE)
            step = lambda: F.cross_entropy(logits, target)
        return step, {"logits_shape": list(logits.shape)}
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
        optimizer = torch.optim.AdamW([parameter], fused=case in {"adamw-strided", "adamw-contiguous"},
                                      foreach=case == "adamw-foreach")
        return optimizer.step, {"shape": list(values.shape), "strides": list(values.stride())}
    if case.startswith("clip-grad"):
        shapes = [(2048, 2048), (768, 3072), (768, 768), (768,)]
        parameter = [torch.nn.Parameter(torch.empty(shape, device=DEVICE)) for shape in shapes]
        originals = [rand(*shape) for shape in shapes]
        for p, gradient in zip(parameter, originals):
            p.grad = gradient.clone()
        grads = [p.grad for p in parameter]
        scale = torch.full((), 0.5, device=DEVICE)

        def reset():
            for gradient, original in zip(grads, originals):
                gradient.copy_(original)

        if case == "clip-grad":
            step = lambda: torch.nn.utils.clip_grad_norm_(parameter, 1.0)
        elif case == "clip-grad-norm":
            step = lambda: torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
        else:
            def step():
                for gradient in grads:
                    gradient.mul_(scale)

        return step, {"shapes": shapes, "reset_sample": reset}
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
    initial_memory = system_memory()
    minimum_available = initial_memory.available
    minimum_available_commit = initial_memory.available_commit
    stop = Event()

    def sample():
        nonlocal minimum_available, minimum_available_commit
        while not stop.wait(0.025):
            memory = system_memory()
            minimum_available = min(minimum_available, memory.available)
            minimum_available_commit = min(minimum_available_commit, memory.available_commit)

    def check_headroom(extra=0):
        if min(minimum_available, available_memory()) < (args.min_available_mib + extra) * MIB:
            raise MemoryError(f"insufficient physical memory for {case} at configured headroom")

    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    step = result = check_training = reset_sample = None
    row = {"case": case, "version": torch_iris.__version__, "python": sys.version.split()[0],
           "torch": torch.__version__,
           "warmup": args.warmup, "repeats": args.repeats, "min_available_mib": args.min_available_mib,
           "device": vars(torch_iris.get_device_properties())}
    try:
        extra = 0
        if case in {"embedding-backward", "linear-backward", "download"}:
            extra = 320
        if case == "allocation-mixed" or case.endswith("-128"):
            extra = 256
        if case.startswith("bandwidth-"):
            extra = 192
        if case.startswith("adamw-"):
            extra = 160
        if case.startswith("clip-grad"):
            extra = 128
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
        phase_samples = row["workload"].pop("phase_samples", None)
        check_training = row["workload"].pop("check_training", None)
        reset_sample = row["workload"].pop("reset_sample", None)
        if case.startswith("allocation-cold"):
            reset_sample = torch_iris.empty_cache
        torch_iris.synchronize()
        elapsed, submit, live = [], [], []
        for i in range(args.warmup + args.repeats):
            check_headroom()
            if reset_sample:
                reset_sample()
                torch_iris.synchronize()
            if i == args.warmup:
                warmup_memory = torch_iris.memory_stats()
                measured_start = time()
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
                updates = check_training()
                if updates != args.warmup + args.repeats:
                    raise RuntimeError(f"{case}: expected {args.warmup + args.repeats} optimizer updates, got {updates}")
                row["training"] = {"final_loss": loss, "optimizer_updates": updates,
                                   "live_iris_bytes": live}
            result = None
            check_headroom()
        row["measurement_window_unix_seconds"] = [measured_start, time()]
        median_ms = statistics.median(elapsed)
        row.update(samples_ms=elapsed, median_ms=median_ms,
                   p95_ms=sorted(elapsed)[math.ceil(0.95 * len(elapsed)) - 1],
                   mad_ms=statistics.median(abs(x - median_ms) for x in elapsed),
                   host_call_samples_ms=submit, host_call_median_ms=statistics.median(submit),
                   iris_memory=torch_iris.memory_stats(), process_memory=process_memory(),
                   fallbacks=torch_iris.fallback_stats())
        row["timed_allocator_counts"] = {key: row["iris_memory"][key] - warmup_memory[key]
                                         for key in ("allocations", "reuses", "cache_reclaims")
                                         if key in warmup_memory}
        if "tokens_per_step" in row["workload"]:
            row["tokens_per_second"] = 1000 * row["workload"]["tokens_per_step"] / row["median_ms"]
        if trace is not None:
            row["trace"] = trace.summary(args.warmup)
            row["trace_dispatch_counts"] = [sum(len(samples) for samples in run.values())
                                             for run in trace.runs[args.warmup:]]
            row["conversion_trace"] = trace.conversion_summary(args.warmup)
        if phase_samples:
            row["phase_medians_ms"] = {phase: statistics.median(run[phase] for run in phase_samples[args.warmup:])
                                       for phase in phase_samples[0]}
        if args.kernel_profile and hasattr(torch_iris._C, "_begin_kernel_profile"):
            try:
                check_headroom()
                if reset_sample:
                    reset_sample()
                    torch_iris.synchronize()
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
        del step, result, check_training, reset_sample
        cleanup(torch_iris)
        stop.set()
        monitor.join()
        row["minimum_available_bytes"] = minimum_available
        row["minimum_available_commit_bytes"] = minimum_available_commit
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
            error = f"{case} worker exited with {result.returncode}\n{result.stderr}"
            if not args.keep_going:
                raise RuntimeError(error)
            row = {"case": case, "version": version("torch-iris"), "error": error}
        else:
            row = json.loads(result.stdout)
        results.append(row)
        if args.output:
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        value = f"{row['median_ms']:.4f} ms" if "median_ms" in row else row.get("skipped", "worker failed")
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
    parser.add_argument("--keep-going", action="store_true", help="record failed workers and proceed to the next case")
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
