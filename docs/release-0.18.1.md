# Torch Iris 0.18.1 release notes

- Dense embedding gradients now index touched rows on the GPU. The implementation supports FP32 and FP16, repeated indices, padding, and frequency scaling.
- Shared-weight matmul backward folds batch rows into one GEMM. Contiguous reductions over singleton axes use a flat kernel, and eligible deep-K FP32 GEMMs can split the inner dimension across workgroups.
- FP32↔FP16 casts and pointwise operations use vectorized storage traversal for matching dense layouts and support nonzero storage offsets.
- Causal attention training can use the GPU math path within a bounded score budget on Iris Xe. The selected path trades temporary memory for lower latency.
- Warm synchronization skips idle queues. Under physical memory pressure, the allocator reduces pooled memory without synchronizing outstanding work.
- Fused Adam and AdamW operate directly on matching dense strided parameter, gradient and moment tensors. Fused SGD, Adam and AdamW divide by the GradScaler scale and write the unscaled gradients back in place.
- The repository includes a serial [benchmark notebook](../parity/torch_iris_bottleneck_benchmark.ipynb), a [hardware and performance report](performance-0.18.1.md), and an [experiment log](experiments-0.18.1.md).
