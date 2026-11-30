# Torch Iris 0.18.1 performance report

## Physical device

Testing used an Intel Core i5-1135G7 with the Tiger Lake Iris Xe-LP GPU (`8086:9A49`), Windows 11, Intel graphics driver `32.0.101.7092`, Python 3.12, and PyTorch `2.12.1+cpu`. Intel specifies 80 execution units and a maximum graphics clock of 1.30 GHz for this SKU. The execution units have 8 FP32 lanes, support 16 FP16 operations per clock, and provide packed INT8 DP4A. Each hardware thread has 128 general registers of 32 bytes. Xe-LP pairs execution units for SIMD16 and uses vector arithmetic for GEMM. BF16 storage operations in Iris use FP32 arithmetic. The Intel OpenCL capability bitfield advertises DP4A only. [Intel processor specifications](https://www.intel.com/content/www/us/en/products/sku/208658/intel-core-i51135g7-processor-8m-cache-up-to-4-20-ghz/specifications.html), [Intel Xe architecture guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-2/intel-xe-gpu-architecture.html), [Khronos Intel capability definitions](https://raw.githubusercontent.com/KhronosGroup/OpenCL-Headers/main/CL/cl_ext.h)

| Driver query | Value |
| --- | --- |
| API and default compiler | OpenCL 3.0 NEO, OpenCL C 1.2 |
| Intel topology | One slice, ten subslices of eight EUs, seven hardware threads per EU |
| Subgroup widths | 8, 16, 32 |
| Maximum workgroup size | 512 total work-items |
| Maximum work-item extent | 512 on each axis |
| Local memory | 64 KiB driver-reported limit |
| Global cache and cache line | 2,949,120 bytes and 64 bytes |
| Logical global memory and per-buffer limit | 3,456,643,072 and 1,728,321,536 bytes |
| Floating-point features | FP16 configuration mask `0x3f`, FP64 unavailable |
| OpenCL native vector-width hints | FP32 1, FP16 8, INT32 4 |
| Integer and subgroup features | Intel subgroup extensions and packed signed dot acceleration |
| Atomics | Local and global integer atomics, `cl_ext_float_atomics` with FP32 mask `0x70007` |
| Shared memory | Unified host flag set, coarse-grain buffer SVM, Intel USM extension |

The driver's 64 KiB local-memory limit governs kernel dispatch. Intel describes an instruction cache and 128 KiB of physical shared local memory per dual subslice, and a shared cache and memory fabric at slice level. The OpenCL global cache value is the exposed device property. Large workgroups can lose occupancy to subgroup count, register pressure, and barriers. Packed signed INT8 dot dispatch remains conditional on checked driver support and OpenCL C 3.0 compilation. The new embedding path uses OpenCL 1.2 integer atomics for row metadata and ordered FP32 accumulation. [Intel occupancy and shared-memory discussion](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-2/intel-xe-gpu-architecture.html), [Khronos floating-point atomic extension](https://registry.khronos.org/OpenCL/extensions/ext/cl_ext_float_atomics.html)

Multiplying 80 EUs by 1.30 GHz and counting each fused multiply-add as two operations gives estimated peak ceilings of 1.66 TFLOPS FP32 and 3.33 TFLOPS packed FP16. Those ceilings assume the maximum clock and fully occupied arithmetic pipelines. FP32 accumulation, shared DRAM traffic, launch and synchronization overhead, and sustained power reduce effective throughput. Windows reports two 4 GiB DDR4 devices at 2667 MT/s on channels A and B, implying a 42.7 GB/s nominal ceiling assuming both 64-bit channels are active. Unified physical memory still needs OpenCL ownership and synchronization. Iris currently uses `cl_mem` and explicit transfers, with pinned asynchronous copies and same-context DLPack already available. SVM support alone gives no measured basis for switching PyTorch tensor storage to zero-copy host memory.

## Method

The baseline was the installed 0.18.0 extension and source commit `2a6b930`. The original bottleneck notebook supplied the 256-token, 768-width, 32,000-vocabulary training shapes. It measured synchronized ATen op sums for the matmul and conversion traces, which may include multiple kernels, tensor allocation and host work. The cross-release operator rows below use synchronized wall time with independently prepared workloads. Kernel times are from a separate OpenCL profiling run. The runner reports the median and median absolute deviation (MAD) from seven samples after two warmups unless stated otherwise. PyTorch CPU fallback is disabled for the measured workloads.

Each workload runs in a separate process. The worker synchronizes the device, drops tensor and optimizer references, runs Python GC, clears the Iris cache, and exits before the next workload starts. Windows available physical memory is sampled during the run, with extra preflight room for model state or large tensor cases. The default guard preserves 1,536 MiB and discards measurements if sampled memory drops below it. Allocation is measured both with and without the final explicit synchronization. The cast workload moves 96 MiB of device data and the CPU download times `.cpu()` including destination allocation.

The tied 109,828,608-parameter GPT needs about 1,676 MiB just for FP32 parameters, gradients, and Adam moments. FP16 casts, logits, saved activations and the host runtime need additional room. The release comparison uses smaller same-architecture models where the full configurations exceed the physical memory guard. The historical 888.3 ms matmul trace, 322.1 ms conversion trace, and 108.8/172.7 tokens/s full-model references remain separate from the controlled operator and training measurements.

Run from the repository root to reproduce a case with the selected wheel on the Python import path.

```powershell
python -m parity.performance_device
python -m parity.performance --case embedding-backward --case broadcast-weight-backward --output performance.json
python -m parity.performance --case sdpa-backward --case adamw-strided --kernel-profile --output kernels.json
```

## Paired operator measurements

These rows come from the same notebook run on both wheels. FP32 is used unless the row specifies FP16. Peak reserve includes live tensors and pooled buffers. All 21 paired workloads reported zero CPU fallbacks and zero Iris allocation or reserve after cleanup.

| Workload | 0.18.0 median ± MAD | 0.18.1 median ± MAD | Peak reserved MiB, before → after |
| --- | ---: | ---: | ---: |
| Warm 1 MiB allocation and synchronization | 5.40 ± 0.20 µs | 3.20 ± 0.20 µs | 1.00 → 1.00 |
| Embedding backward, 256 tokens, 32,000 × 768 | 284.20 ± 0.09 ms | 4.64 ± 0.12 ms | 189.00 → 189.25 |
| Shared-weight matmul backward, 4 × 128 × 192 input | 28.02 ± 0.11 ms | 2.65 ± 0.02 ms | 34.75 → 22.75 |
| 2D vocabulary projection backward, 256 × 768 by 768 × 32,000 | 39.44 ± 0.16 ms | 27.46 ± 0.28 ms | 251.50 → 254.50 |
| Deep-K GEMM, 256 × 8,192 by 8,192 × 512 | 3.63 ± 0.03 ms | 2.72 ± 0.08 ms | 24.50 → 28.50 |
| Strided batched matmul backward | 1.72 ± 0.08 ms | 1.70 ± 0.13 ms | 9.00 → 9.00 |
| Contiguous singleton reduction, 786,432 outputs | 23.60 ± 0.14 ms | 0.237 ± 0.005 ms | 6.00 → 6.00 |
| Causal SDPA backward, 1 × 12 × 256 × 64 | 10.58 ± 0.04 ms | 2.68 ± 0.02 ms | 6.02 → 17.63 |
| Causal SDPA backward, same shape, FP16 | 10.63 ± 0.05 ms | 2.94 ± 0.04 ms | 3.77 → 19.88 |
| 16M-element contiguous FP32→FP16 cast | 4.21 ± 0.09 ms | 3.97 ± 0.02 ms | 96.00 → 96.00 |
| 16M-element dense transposed FP32→FP16 cast | 285.08 ± 3.65 ms | 3.99 ± 0.07 ms | 96.00 → 96.00 |
| 16M-element dense transposed `add_` | 536.28 ± 3.36 ms | 7.70 ± 0.03 ms | 128.00 → 128.00 |
| Fused AdamW, dense transposed 2,048 × 2,048 parameter | 31.77 ± 0.45 ms | 4.82 ± 0.02 ms | 128.00 → 64.00 |
| 128 MiB GPU-to-CPU download | 20.87 ± 0.31 ms | 23.18 ± 2.75 ms | 128.00 → 128.00 |
| Dense 2,048³ GEMM, FP32 | 23.00 ± 0.12 ms | 22.39 ± 0.11 ms | 48.00 → 48.00 |
| Dense 2,048³ GEMM, FP16 | 16.01 ± 0.13 ms | 16.27 ± 0.20 ms | 24.00 → 24.00 |

The controlled 2,048³ GEMM achieved 0.77 TFLOPS FP32 and 1.06 TFLOPS FP16. These are achieved rates for the measured shape. The dense transposed cast moved about 25 GB/s including its read and write. The GPU-to-CPU wall-clock figure includes host allocation and varied across runs. Two follow-up baseline/candidate rounds gave 11.80/11.82 ms and 10.31/10.26 ms for the download. The rounds gave 0.178/0.186 ms and 0.186/0.191 ms for 128³ GEMM. The small GEMM candidate was slightly slower in both rounds. The 2,048³ FP16 controls stayed within 0.11 ms across paired rounds.

## GPU command timings

The final profiling pass recorded OpenCL start and end events for kernels, fills and device copies. The following are separate single-pass command timings. Sums within a case can differ from its wall-clock median.

| Case | OpenCL commands from the 0.18.1 capture |
| --- | --- |
| Dense embedding backward | Driver fills 3.648 ms, indexed accumulation 0.112 ms, row bounds 0.006 ms |
| 2D vocabulary projection backward | Two subgroup GEMMs 26.356 ms combined, split workspace reduction 0.080 ms |
| FP32 SDPA backward | Tiled GEMMs 1.475 ms, aligned blocked GEMM 0.195 ms, softmax backward 0.172 ms, subgroup GEMM 0.159 ms |
| Dense transposed cast | Vectorized FP32→FP16 kernel 3.580 ms |

The first 2,048 commands of the 13.9M FP32 training capture included about 76 ms of aligned blocked GEMM, 76 ms of subgroup GEMM, and 60 ms of generic strided pointwise kernels. The event cap dropped another 485 commands from that pass. Direct adds on matching dense layouts now use vector storage traversal. Broadcasted and mismatched layouts still account for substantial strided work.

## End-to-end training and memory

Both GPT workloads use tied token embeddings, causal SDPA and synthetic resident data. The 13.9M configuration has six blocks, 384 hidden units, six heads, an 8,192-token vocabulary, and 256 context tokens. It uses four microbatches of one example and the original non-fused AdamW recipe. The timed step includes forward, cross-entropy, backward, optimizer updates and a final device synchronization.

| 13.9M FP32 GPT, 1,024 tokens per optimizer step | 0.18.0 | 0.18.1 |
| --- | ---: | ---: |
| Step median ± MAD | 1,113.80 ± 21.16 ms | 421.41 ± 7.35 ms |
| Throughput | 919.4 tokens/s | 2,430.0 tokens/s |
| Peak Iris allocated | 289.16 MiB | 294.25 MiB |
| Peak Iris reserved | 327.68 MiB | 340.03 MiB |
| Peak benchmark process working set | 727.95 MiB | 752.43 MiB |
| Minimum available Windows RAM | 1,782 MiB | 1,737 MiB |

The 2.64× throughput gain came with 3.8% more peak reserved memory. No end-to-end memory reduction was demonstrated for that model. The strided AdamW microbenchmark reduced peak reserved memory by 50%, and the shared-weight backward path avoids a batched gradient workspace. The faster SDPA path increases memory per selected attention layer, with scope bounded by the score limit. Windows page-file snapshots outside the timed runs showed 451 MiB before the last optimization trials and 444 MiB afterwards. The physical-memory guard controls acceptance per workload.

With the same non-fused optimizer, the 2.15M GPT rose from 2,189 to 4,054 tokens/s in FP32 and from 2,001 to 3,414 tokens/s in AMP. The paired step medians were 58.48 and 31.57 ms in FP32 and 63.96 and 37.50 ms in AMP.

Both 2.15M fused-AdamW stability runs completed 43 updates including warmup. The final loss was finite at 3.103 in FP32 and 3.094 in AMP. Live Iris allocation was constant throughout the 40 measured steps, and cleanup released all tracked bytes. FP32 took 21.84 ± 0.31 ms per step and AMP took 31.62 ± 1.30 ms, so this workload still favors FP32. Dense GEMM and casts benefit from FP16 vector support on their own, while model-level casts, FP32 loss and optimizer work, and scaler handling increase AMP step time.

The 13.9M AMP v0.18.1 comparison crossed the 1,536 MiB guard and produced no accepted latency sample. Both releases crossed the guard for the 13.9M batch-four run. Available RAM at the full-model preflight was about 2.1–2.2 GiB. The 109.8M batch-one, batch-four, and synchronized operator-trace configurations were skipped before allocating the model. Their throughput, full traces and peak training memory remain unverified on this host.

## Regression checks

The physical-driver suite passed 253 tests and 127 subtests. With optional GPU features masked, 241 tests and 120 subtests passed, with 21 feature-dependent skips. Standalone PyTorch CPU-reference parity passed 14/14 forward, 29/29 operator and 12/12 training cases. One operator case uses the existing GPU BF16 emulation. CUDA cross-device parity was unavailable on this machine.

The checks include FP32 and FP16 forward and gradients, shared and broadcast weights, transposed and padded layouts, storage offsets, in-place pointwise operations, embedding duplicates and padding, finite and nonfinite fused optimizer steps, async pinned transfers, independent OpenCL streams from two host threads, and allocator reuse and cleanup.

## Remaining limits

- The full-size GPT trace and training targets need more available shared RAM. This includes the 888.3 ms matmul trace and 322.1 ms conversion trace from the original notebook. The isolated improvements above establish gains for their specific shapes.
- Dense embedding gradients still write the entire output. At this size the driver fill is the largest cost. Longer and heavily duplicated index streams still need scalable bucketing and validation.
- GEMM dominates the verified FP32 model. Split-K currently covers eligible FP32 layouts, with a bounded workspace. FP16 needs a way to combine FP32 partial sums before rounding to preserve the current accumulation contract.
- The bounded math attention path uses extra temporary memory. Fused attention with comparable throughput, broader strided specialization, and fused cross-entropy remain candidates for reducing peak memory and bandwidth. The original full-model memory reduction target remains unverified.

See the [experiment log](experiments-0.18.1.md) and [measured samples](performance-0.18.1-data.json). Local raw artifacts from the notebook, training, and regression runs are under `capability-runs`.
