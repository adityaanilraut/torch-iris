# Torch Iris 0.18.2 experiment log

## 1. Reproduce the baseline

The installed 0.18.1 wheel was pinned on the Python import path. Each workload used a fresh worker, two warmups and seven timed samples unless noted. CPU fallback was disabled. The common 1,536 MiB guard discarded cases that crossed it. Existing 0.18.1 wins trace to ordered row-indexed embedding gradients, shared-weight GEMM, split-K FP32 GEMM, bounded math attention, same-layout casts and direct dense optimizer state updates. The release tests below recheck those paths. [0.18.1 experiment log](experiments-0.18.1.md)

The quoted warm-allocation regression did not reproduce in a cache-hit-controlled benchmark. The 1, 16 and 128 MiB cases each recorded seven hits and no cold allocations. Their medians were 3.3, 3.1 and 3.2 µs. Explicit cold calls at those sizes took 129 µs, 699 µs and 6.17 ms. This matches the order of magnitude of the reported regression. A mixed sequence of eight requests from four classes recreated expensive driver allocations as the 128 MiB cap rejected 128 MiB buffers while retaining smaller ones. The experiment identifies a plausible source for the original figures, whose cache-hit counts were unavailable.

## 2. Parallel L2 norm and gradient scaling

OpenCL events attributed 32.9 ms in the baseline clipping case to three single-workgroup L2 reductions. The accepted reduction partitions a large dense FP32 gradient across up to 256 workgroups, accumulates in FP32, and uses up to 1 KiB of partial sums. It can traverse dense transposes and nonzero offsets directly. A CPU comparison covered gradients, non-finite input and in-place clipping. The norm workload fell from 35.11 to 1.54 ms and total clipping from 38.95 to 6.54 ms.

The new profile made scaling the dominant clipping kernel. Its scalar was already resident on the device, and the default broadcast path reconstructed a logical offset for every element. Vectorizing in-place multiplication by a single device scalar reduced the isolated scaling time from 5.02 to 2.67 ms in successive candidates, and clipping from 6.54 to 4.12 ms. Offset and transposed aliases were tested against CPU PyTorch.

## 3. Mixed allocation reuse and cast tuning

The cold driver call dominated the mixed case. The accepted cache retains up to 224 MiB when Windows has headroom, samples pressure during hot reuse and prioritizes larger buffers for eviction. It preserves exact-size and same-queue reuse. The mixed cycle fell from 12.63 to 0.059 ms, with 56 reuses and zero timed cold allocations. Both runs peaked at 209 MiB reserved. The candidate could retain all four size classes across iterations. The maximum cache budget remains bounded and independent of live tensor memory.

An eight-wide contiguous cast passed offset and conversion parity but regressed FP16-to-FP32 from 5.04 to 6.55 ms. FP32-to-FP16 was comparable within variation. Both unchanged four-wide paths were retained. The widened candidate reduced the number of work-items and changed memory and instruction scheduling. Kernel timing showed a slowdown in the device command itself. There was no basis for expecting the wider vector to improve a bandwidth-limited conversion.

## 4. Strided indexing, wide softmax and fused AdamW

The small AMP trace performed 127 `_to_copy` calls in 523 dispatches. All observed conversions changed dtype on Iris. Nine FP16-to-FP32 casts also changed strides. The subgroup GEMMs consumed the largest part of the 13.9M model profile, followed by generic strided elementwise work. The experiment collapses adjacent dimensions only when the output and both operand strides agree. Inline kernels use 32-bit arithmetic for logical indices when the total extent fits in 32 bits, while retaining 64-bit storage offsets. The 2D transpose wall time fell from 0.379 to 0.234 ms in this trial. The 13.9M standard FP32 GPT measured 439.5 ms per step versus 594.9 ms in the initial baseline; the final report includes an interleaved comparison to account for host variability.

Wide FP32 softmax was the dominant command in cross-entropy. The 128-lane group reduced the initial softmax and cross-entropy medians from 6.79 and 6.64 ms to 6.16 and 6.17 ms. The accuracy checks include wide rows with negative infinity and NaNs. The experiment kept the existing exponential and reduction algorithms.

The large fused AdamW kernel amortizes step and bias-correction work over four elements per work-item. It keeps the scalar path for small or irregular sizes, aliases and AMSGrad. The 4.2M-parameter contiguous sample fell from 5.85 to 5.29 ms. Standard and foreach repeated the same tensor passes and stayed near 23 ms in the initial test. The large fused state check covers multiple groups, weight decay, checkpoint reload and GradScaler overflow skips. The 13.9M fused FP32 workload measured 405.1 ms, compared with 449.1 ms in the installed-wheel baseline.

## 5. Contiguous row spans and GELU

The previous candidate still spent about 61 ms in generic strided elementwise commands in one 13.9M FP32 capture. A row-span kernel now calculates the logical offset once for four contiguous outputs and handles an operand broadcast across that span. This brought the attention transpose's GPU command from 171 to 23 µs and wall time from 0.313 to 0.163 ms in the candidate pair. Generic plus row-span elementwise command time fell to 35 ms in the FP32 capture. The FP32 GELU specialization uses the existing `erf` formula and reduced that command from 446 to 329 µs. The checks cover a nonzero offset, a partial vector tail and backward accuracy. For non-finite GELU, scalar CPU evaluation matched both Iris paths. The CPU vector result at positive infinity depends on its vector implementation.

The first build of this candidate referenced a scoped OpenCL enum from the row-span kernel and failed driver compilation. Passing the copy mode explicitly fixed compilation. A trial that skipped the explicit OpenCL flush on a single queue produced variable synchronized timings, so the release retains the existing queue synchronization. The candidate pair showed a fused FP32 training improvement and mixed results for the other end-to-end recipes, so the release measurements repeat those cases in alternating version order.

## 6. Deferred approaches

- The default math SDPA intentionally promotes FP16 Q, K and V for accuracy. Altering that policy would change numerical semantics. The existing training path retains it. [PyTorch SDPA math implementation](https://raw.githubusercontent.com/pytorch/pytorch/v2.12.1/aten/src/ATen/native/transformers/attention.cpp)
- PyTorch reuses eligible leaf parameter casts in an autocast scope. A persistent cache across scopes would need to preserve mutation, storage alias and autograd lifetime semantics. The observed trace alone gives no correctness proof for that change. [PyTorch autocast implementation](https://raw.githubusercontent.com/pytorch/pytorch/v2.12.1/aten/src/ATen/autocast_mode.cpp)
- DPAS, BF16 arithmetic, FP8 and INT4 optimizations were excluded from the candidate set based on the physical Xe-LP capability query and the benchmark's FP32/FP16 training requirements.
- Full GPT tiling and operator autotuning were deferred. Existing GEMM is the largest component of verified training, but the full workload could not be profiled with the available memory. The measured streaming floor and observed variation justify bounded, representative trials over an exhaustive search.

The trial budget was four implementation rounds, including one driver-compile repair. Iterations prioritized clipping, allocation reuse, strided operations and fused optimization based on measured cost. Eligible kernels with repeatable device savings passed reference validation. Remaining work needs a guarded full-model profile or a new candidate with a measurable algorithmic advantage.
