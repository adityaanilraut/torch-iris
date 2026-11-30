# Torch Iris 0.18.2 performance report

## Scope and method

Runs used the existing 80-EU Intel Iris Xe in an 8 GiB Windows system, Intel OpenCL driver `32.0.101.7092`, Python 3.12.9 and PyTorch `2.12.1+cpu`. The comparison uses released bits for 0.18.0, a wheel rebuilt from the exact `v0.17.0` tag, the validated 0.18.1 installation, and the 0.18.2 wheel. See the [hardware and roofline report](hardware-0.18.2.md) and [experiment log](experiments-0.18.2.md).

The runner disables CPU fallback and runs one case per process. Unless specified, it uses two warmups and seven samples. It records median, MAD and nearest-rank p95 in milliseconds, host-call time, peak allocation and reserve, process working set and commit, and minimum available Windows memory. The default preflight and runtime floor is 1,536 MiB. The worker finishes GPU work, releases tensors and optimizer state, runs GC, empties the allocator and exits between cases. The runner preserves cache state between warm samples and explicitly clears it before each cold sample.

Synchronized wall times include framework dispatch and the final GPU wait. OpenCL command start/end timings, synchronized GPT phases and the ATen trace use separate passes. Command profile totals may be truncated at the runtime's event cap. The machine-readable report records wall samples and per-command aggregates. Local files under `capability-runs` retain the individual command events. Synchronized trace totals should be compared only with the same tracing method.

## Matched four-release comparison

The table reports synchronized medians in milliseconds unless the row gives another unit. These runs compare the listed shapes and optimizer recipes. The original 109.8M and full optimizer figures used larger workloads and remain historical references. Timing variability can exceed several small differences in the table. The paired trials below repeat the critical training and backward measurements in alternating version order. See the [samples, p95, MAD, and memory counters](performance-0.18.2-data.json).

| Workload | 0.17.0 | 0.18.0 | 0.18.1 | 0.18.2 |
| --- | ---: | ---: | ---: | ---: |
| Warm 1 MiB allocation (µs) | 3.9 | 3.9 | 3.6 | 4.1 |
| Warm 16 MiB allocation (µs) | 4.3 | 3.9 | 4.3 | 3.3 |
| Warm 128 MiB allocation (µs) | 3.7 | 3.8 | 3.4 | 3.1 |
| Mixed eight-request allocation cycle | 17.40 | 8.21 | 19.27 | 0.019 |
| 2,048³ GEMM, FP32 | 22.59 | 22.16 | 22.33 | 22.19 |
| 2,048³ GEMM, FP16 | 14.51 | 14.87 | 14.75 | 14.72 |
| Vocabulary projection backward, 256 × 768 × 32,000 | 37.95 | 39.05 | 24.54 | 24.68 |
| Dense embedding backward | 284.16 | 284.21 | 4.83 | 4.62 |
| Causal SDPA backward | 10.55 | 10.67 | 3.10 | 2.82 |
| Contiguous FP32 → FP16 cast, 16M elements | 4.09 | 3.95 | 3.91 | 3.92 |
| Contiguous FP16 → FP32 cast, 16M elements | 4.56 | 4.45 | 4.46 | 4.52 |
| Tensor add, 256 × 768 | 0.082 | 0.158 | 0.178 | 0.148 |
| Contiguous clone, 256 × 768 | 0.135 | 0.188 | 0.155 | 0.153 |
| LayerNorm, 256 × 768 | 0.175 | 0.211 | 0.175 | 0.211 |
| Exact GELU, 256 × 3,072 | 0.648 | 0.661 | 0.655 | 0.542 |
| Softmax, 256 × 32,000 | 5.94 | 5.88 | 5.82 | 5.37 |
| Cross-entropy, 256 × 32,000 | 5.94 | 5.81 | 6.18 | 5.33 |
| Attention transpose and materialization | 0.363 | 0.373 | 0.343 | 0.178 |
| Standard AdamW, 4.2M FP32 elements | 19.52 | 19.40 | 22.86 | 19.56 |
| Foreach AdamW, 4.2M FP32 elements | 19.05 | 18.69 | 19.14 | 18.73 |
| Fused AdamW, 4.2M FP32 elements | 5.20 | 4.82 | 4.85 | 4.98 |
| Gradient clipping, 7.14M FP32 elements | 36.87 | 36.70 | 36.66 | 3.54 |
| 2.15M GPT FP32, standard (tokens/s) | 1,989 | 2,212 | 4,068 | 4,088 |
| 2.15M GPT AMP, standard (tokens/s) | 2,023 | 2,035 | 3,654 | 3,166 |
| 13.9M GPT FP32, standard (tokens/s) | 1,001 | 997 | 2,407 | 2,589 |

The fused AdamW microbenchmark had essentially the same latency in the four-release sweep. The fused training comparisons include the rest of the training step. The isolated forward add, clone and LayerNorm wall times remain above their stated goals. Their GPU commands were much shorter. The 2,048³ GEMMs reached 0.77 TFLOPS FP32 and 1.17 TFLOPS FP16 by wall time.

## Allocator and shared memory

Warm medians of 4.1, 3.3 and 3.1 µs met the respective 10, 15 and 30 µs targets. Each measured case recorded seven reuse hits and zero driver allocations. For comparison, the isolated cold v0.18.2 medians were 88, 977 and 4,604 µs. The driver still controls those cold costs.

The mixed benchmark issues eight sequential requests across 1, 16, 64 and 128 MiB classes. Over seven timed cycles, the allocator went from 14 driver allocations and 42 reuse hits to zero driver allocations and 56 hits. The median fell from 19.27 ms to 19.3 µs per cycle and p95 fell from 24.52 ms to 20.6 µs. Both versions peaked at 209 MiB reserved. v0.18.2 can use up to 224 MiB of cache with sufficient headroom. During pressure checks it reduces that budget and releases larger cached owners first. Active tensors and OpenCL commands retain their buffer references.

## Paired 0.18.1 and 0.18.2 results

The alternating run order was 0.18.1, 0.18.2, 0.18.2, 0.18.1. Values below are each run's seven-sample median. Both releases used the same synthetic inputs, seeds and optimizer mode for each row. The 13.9M GPT uses four microbatches of one sequence and 1,024 tokens per optimizer step. The 2.15M GPT uses one 128-token microbatch.

| Workload | 0.18.1, two medians | 0.18.2, two medians | Change from mean of run medians |
| --- | ---: | ---: | ---: |
| 13.9M FP32, standard AdamW | 423.8 and 426.2 ms | 401.3 and 402.4 ms | **5.8% more tokens/s**, 2,545–2,552 tokens/s |
| 13.9M FP32, fused AdamW | 380.9 and 390.2 ms | 353.4 and 359.5 ms | **8.2% more tokens/s**, 2,848–2,898 tokens/s |
| 2.15M FP16 AMP, fused AdamW | 27.63 and 30.06 ms | 26.90 and 27.42 ms | **6.2% more tokens/s**, 4,668–4,759 tokens/s |
| 256-token embedding backward, 32,000 × 768 | 4.885 and 4.899 ms | 4.632 and 4.768 ms | Preserved |
| Causal SDPA backward, 1 × 12 × 256 × 64 | 2.609 and 2.708 ms | 2.610 and 2.648 ms | Preserved |

The 13.9M standard path peaked at 344.5 MiB of Iris reserve versus 340.0 MiB in 0.18.1. The fused path remained at 340.0 MiB. Its paired 0.18.2 runs stayed above 1,779 MiB of available physical RAM. All measured pairs recorded zero CPU fallbacks and zero live or reserved Iris bytes after cleanup.

An 11-sample follow-up checked the slower 2.15M standard-AMP row in the four-release sweep. The two v0.18.1 medians were 46.62 and 36.19 ms, versus 48.99 and 39.51 ms on v0.18.2. The captured device commands still took 20.11–20.17 ms in aggregate on v0.18.2, compared with 20.41–21.39 ms on v0.18.1. Both submitted 819 recorded GPU commands. The observed wall slowdown remains in the host-call portion, with substantial variability between runs. The same follow-up measured 461.5 and 466.1 ms for 13.9M standard AMP on v0.18.2, versus 481.2 ms in the one accepted v0.18.1 run. The other baseline crossed the memory guard.

## Kernel timings and remaining training costs

The release's OpenCL events show why some isolated wall targets remain difficult. A 256 × 768 add used 17 µs on the GPU and a clone used 11 µs, compared with synchronized wall medians of 148 and 153 µs. LayerNorm used 26 µs on the GPU. Exact GELU used 374 µs. The attention transpose used 24 µs and the 16M-element FP16-to-FP32 conversion used 4.00 ms. Vocabulary cross-entropy used 4.97 ms in log-softmax and 11 µs in the following loss kernel. A large fused AdamW update used 4.44 ms of kernel time. In clipping, the parallel L2 pass used 0.99 ms in aggregate and in-place scaling used 1.74 ms.

Phase instrumentation adds a GPU synchronization at each boundary. The following results describe the 13.9M FP32 GPT. Medians aggregate each phase independently.

| Optimizer chosen by the workload | Forward | Loss | Backward | Optimizer | Whole phase-instrumented step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard AdamW | 120.4 ms | 6.2 ms | 219.1 ms | 56.6 ms | 403.4 ms |
| Fused AdamW | 122.5 ms | 6.0 ms | 217.8 ms | 17.4 ms | 365.9 ms |

The two largest GEMM kernel families accounted for about 150 ms of the event-capped standard FP32 profile. The synchronized 2.15M AMP trace retained 523 ATen dispatches and 127 `_to_copy` calls. The conversion sum fell from 21.75 to 14.65 ms. All casts stayed on Iris. The trace shows 68 FP32-to-FP16 and 59 FP16-to-FP32 calls, and nine of the widening casts changed strides. The three `_safe_softmax` calls took 1.33 ms in total, compared with 1.42 ms in the baseline trace. These timings include wall and dispatch overhead. The full-model target for conversion count and the 1,300-dispatch target remain unverified.

The 13.9M AMP case accepted 2,242 tokens/s with 348.5 MiB peak Iris reserve and 1,744 MiB minimum available system RAM. FP32 remained faster on the matched model. The 2.15M inference case processed 128 resident prompt tokens in 4.42 ms, about 28,900 prompt tokens/s. That case processes the prompt in parallel. Autoregressive decode throughput uses a different workload.

## 109.8M GPT and the memory guard

The full FP32 and AMP batch-one training runs, AMP batch two and four, and the full operator trace stopped at preflight. Available physical RAM before the release's full-model cases was 2,197–2,220 MiB. Weights, gradients, two Adam moments and the 1,536 MiB floor already require 3,212 MiB, with additional memory needed for kernels and activations. The largest model run with accepted measurements was 13.9M. Its AMP batch-four case crossed the guard during setup or execution and produced no latency sample. The requested 350–400 tokens/s and 500 tokens/s stretch target for 109.8M remain unverified on this 8 GiB host.

The historical figures supplied with the task were 108.8 to 232.0 tokens/s for batch-one AMP, 120.6 to 299.3 for batch-one FP32, 156.0 to 312.7 for batch-two AMP, and 172.7 to 301.1 for batch-four AMP from 0.18.0 to 0.18.1. The stated sustained throughput was 112.3 to 272.3 tokens/s. Those figures remain useful historical context. The matched release measurements above use smaller model configurations.

## Sustained training and telemetry

The 2.15M GPT used explicitly selected fused AdamW in both sustained runs. The optimizer advanced on every requested step. Live Iris allocations stayed constant throughout the samples and cleanup returned allocated and reserved memory to zero.

| Precision | Updates including warmup | Median / p95 step | Tokens/s | Minimum available RAM | Resolved GPU clocks, min / median / max |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1,203 | 24.02 / 30.82 ms | 5,329 | 1,978 MiB | 1,150 / 1,300 / 1,300 MHz |
| FP16 AMP | 1,003 | 37.48 / 44.82 ms | 3,415 | 1,900 MiB | 1,000 / 1,250 / 1,300 MHz |

The final FP32 and AMP losses were finite at 0.00377 and 0.00521 on the repeated synthetic inputs. Sysman reported current-limit throttling on 7 of 30 FP32 samples. In AMP it reported current-limit, thermal-limit, and burst-power throttling on 9, 5 and 1 of 37 samples, respectively. The energy counter averaged 22.0 W in the FP32 window and 23.7 W in AMP for the reported power domain. The driver exposed zero temperature sensors, so the thermal flags provide the available evidence of thermal limits. [Level Zero frequency and throttle flags](https://oneapi-src.github.io/level-zero-spec/level-zero/latest/sysman/api.html)

Windows page-file usage was 353 MiB at both snapshots. System-wide paging samples covered the AMP run and a separate 1,203-update FP32 replay. Both windows had a median of zero page reads and zero pages in per second. There were isolated bursts of up to 45 pages in per second in the FP32 replay and 561 in AMP. The operating-system counters also include unrelated processes.

## Numerical correctness and regression tests

The physical-driver suite passed **259 tests and 127 subtests**. With FP16, subgroup kernels and packed INT8 masked, **247 tests and 120 subtests** passed, with 21 feature-dependent skips. Standalone CPU-reference parity passed **14/14 forward**, **29/29 operator** and **12/12 training** cases. One operator case used existing on-device BF16 emulation. CUDA verification was hardware-blocked.

Coverage includes non-contiguous views and aliases, offset casts, broadcasting, in-place updates, repeated embedding indices, causal attention, optimizer parameter and moment parity over multiple steps, weight decay, checkpoint reload, GradScaler overflow, pinned transfers, and independent streams and host threads. The GPT worker also checks the representative optimizer step count against every requested update. The wheel used for the parity runs was verified against the installed extension and Python files. Its SHA-256 is `58154d690cb3e366771c9a86fa25720eaaed15de0070aa3d5ebcc23faa62bf1f`.

## Reproduce

Install each wheel into a distinct `pip --target` directory. Set `PYTHONPATH` to that directory, then run from the repository root using the matching Python and PyTorch. The [benchmark notebook](../parity/torch_iris_bottleneck_benchmark.ipynb) automates the serial comparisons.

```powershell
python -m parity.performance_device
python -m parity.performance --case allocation --case allocation-16 --case allocation-128 --case allocation-mixed --output allocation.json
python -m parity.performance --case clip-grad --case adamw-contiguous --case cast-to-fp32 --kernel-profile --output operators.json
python -m parity.performance --case gpt-mid-fp32 --case gpt-mid-fused-fp32 --case gpt-base-amp --output training.json
```

For a sustained run, use `--case gpt-small-fused-fp32 --warmup 3 --repeats 1200`. From a separate lightweight process, `python -m parity.performance_device --sample-frequency 65` records one Sysman sample per second. Windows `typeperf` can collect `\Memory\Page Reads/sec` and `\Memory\Pages Input/sec` concurrently.
