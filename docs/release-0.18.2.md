# Torch Iris 0.18.2 release notes

- The memory cache can retain up to 224 MiB when Windows has adequate headroom. Pressure sampling now covers hot reuse, and reclamation prioritizes larger cached buffers. Exact-size and same-queue reuse preserve ordering.
- Large dense FP32 L2 norms use a parallel reduction with at most 1 KiB of temporary storage. In-place gradient scaling reads its coefficient directly from the GPU.
- Eligible strided operators coalesce dimensions, use narrower logical indices and share indexing across contiguous row spans. Large dense FP32 GELU uses vector loads and stores with the existing exact `erf` formula.
- Wide contiguous FP32 softmax uses more threads per row. Eligible dense fused Adam and AdamW updates process four values per work-item and preserve GradScaler unscale and overflow behavior. Users still choose the optimizer mode.
- The benchmark notebook compares four releases and records cache hits, cold allocation, OpenCL events, training phases, conversion traces and memory. [Benchmark notebook](../parity/torch_iris_bottleneck_benchmark.ipynb), [Performance report](performance-0.18.2.md), [Hardware roofline](hardware-0.18.2.md), [Experiment log](experiments-0.18.2.md)

## Known limits

The 109.8M GPT throughput target remains unverified under the 1.5 GiB system-memory guard. A 2.15M standard-AdamW AMP case showed a variable host-side wall slowdown. The same case with fused AdamW improved in the paired comparison. Mixed precision remains slower than FP32 in the measured sustained workloads. [Performance report](performance-0.18.2.md)

## Next release

Capture a matched 109.8M trace on a host with enough available memory to keep the 1.5 GiB guard. The highest-priority follow-ups are the dense projection GEMMs, wide vocabulary loss, and AMP promotions in bounded math attention. Test fusion at the GPU-command level and verify full training gradients and optimizer state before using a new path by default.
