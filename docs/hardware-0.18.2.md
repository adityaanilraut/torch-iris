# Torch Iris 0.18.2 hardware and roofline

## Processor, GPU and driver

The test host runs Windows 11 build 26300 with Intel graphics driver `32.0.101.7092`. Its Core i5-1135G7 has four cores and eight threads. The physical `8086:9A49` adapter is Tiger Lake Iris Xe-LP with 80 execution units. Windows reported two 4 GiB DDR4 modules at 2667 MT/s, each 64 bits wide, on separate controller channels. The nominal dual-channel DRAM limit is **42.7 GB/s**. The GPU, CPU and display share that bandwidth and the package power budget. The system used the Balanced power plan on AC power. [Intel processor specifications](https://www.intel.com/content/www/us/en/products/sku/208658/intel-core-i51135g7-processor-8m-cache-up-to-4-20-ghz/specifications.html), [Intel Xe-LP optimization guide](https://www.intel.com/content/www/us/en/developer/articles/guide/lp-api-developer-optimization-guide.html)

| Capability | Physical device or driver result |
| --- | --- |
| OpenCL driver and compiler | OpenCL 3.0 NEO, default OpenCL C 1.2 |
| Topology | One slice, ten Intel-reported subslices of eight EUs, seven hardware thread slots per EU |
| FP32 and FP16 | SIMD8 FP32 arithmetic, double-rate packed FP16 arithmetic. Driver FP16 configuration `0x3f`, FP64 configuration `0`. |
| BF16, integer and matrix math | Iris converts BF16 storage for FP32 arithmetic. Xe-LP supports native INT32 and packed INT16, and advertises signed packed INT8 DP4A. GEMM uses vector FMA. The runtime's Intel feature bits advertise DP4A, with no DPAS bit. |
| Subgroups and workgroups | Driver subgroup sizes 8, 16 and 32, up to 512 work-items per group and per axis |
| Registers | 128 × 32-byte registers per hardware thread, 4 KiB per thread slot |
| Shared local memory | OpenCL exposes 64 KiB per group. Intel documents 128 KiB per physical dual subslice and a shared instruction cache. |
| Global cache and memory | Exposed cache 2,949,120 bytes, 64-byte lines. OpenCL reports 3,456,643,072 bytes of global memory and a 1,728,321,536-byte per-buffer limit. |
| Atomics | Local/global INT32 and INT64 extensions, FP32 atomics capability `0x70007`, Intel subgroup extensions |
| Unified memory | `CL_DEVICE_HOST_UNIFIED_MEMORY` is set. Driver exposes coarse-grain buffer SVM and Intel USM. Iris uses `cl_mem`, explicit ownership and pinned transfers. |

At 1.30 GHz the theoretical FMA ceilings are **1.66 TFLOPS FP32** and **3.33 TFLOPS packed FP16**, counting two operations per FMA. FP16 storage with FP32 arithmetic or accumulation has a different instruction mix. Xe-LP can pair EUs for SIMD16. The advertised SIMD32 subgroup is a compiler and execution capability, with the launch constrained by available thread slots, register pressure, local memory and barriers. The hardware scheduler can place a group that uses shared local memory within one physical dual subslice. OpenCL reports the allocation limits and execution times. Exact kernel register spills and occupancy require additional driver performance counters. [Intel Xe architecture guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-2/intel-xe-gpu-architecture.html), [Intel register file diagram](https://www.intel.com/content/dam/develop/external/us/en/documents/pdf/july-gdc-2021-up-your-game-understand-gpu-architecture.pdf#page=7), [Khronos OpenCL feature definitions](https://github.com/KhronosGroup/OpenCL-Headers/blob/main/CL/cl_ext.h)

## Practical roofline

The nominal FP32 ridge point is 39 FLOP per byte and the packed FP16 point is 78 FLOP per byte. In the release measurements, a 64 MiB device-to-device copy and a 144 MiB three-stream add moved about 25 and 27 GB/s by synchronized wall time. An earlier sample reached about 23 and 26 GB/s. These achieved rates give a practical range for comparable streaming work. Cache reuse, operation mix, command submission, clocks and memory traffic from the rest of the system change the effective envelope.

| Workload | Minimum logical traffic or intensity | What the measurements imply |
| --- | --- | --- |
| Contiguous 16M-element FP16↔FP32 conversion | 96 MiB read plus write in total. A 4 ms result requires 25.2 GB/s. | Near observed streaming bandwidth. Eight-wide conversion reduced performance in the widening direction. |
| 2,048³ GEMM | 341 FLOP/byte FP32 and 683 FLOP/byte FP16 from one read of each input and one output write | Compute and kernel tiling dominate the best shapes. The measured rate depends on reuse, layout, SIMD and operating clock. |
| Large gradient clipping, FP32 | At least 12 bytes per element for a norm read and an in-place scaling read and write | The original norm was limited to one workgroup per gradient. The parallel reduction brings the remaining cost closer to streaming memory limits. At 25 GB/s the traffic floor for 109.8M parameters is about 53 ms. |
| Fused AdamW, FP32 without GradScaler | At least 28 bytes per parameter for parameter, gradient and moment streaming | A 109.8M model moves at least 3.08 GB per update, about 123 ms at 25 GB/s. The 120 ms target leaves little room for launches, correction arithmetic or scaler work. |
| GPT-109.8M training | A rough 6× parameter-count FLOP estimate gives about 0.66 GFLOP per token before attention and miscellaneous work | 350–400 tokens/s corresponds to roughly 0.23–0.26 TFLOPS of useful work, so arithmetic ceilings alone cannot rule it out. The memory floor blocks a measured end-to-end result under current host conditions. |
| Small adds, clones and LayerNorm | About 0.8–2.4 MiB per operator at the benchmark shape | The baseline add GPU event was 18 µs and the clone copy event 11 µs. Their synchronized wall times were around 175 µs, so driver submission and completion dominate those samples. |
| Vocabulary softmax and cross-entropy | Repeated reads of a 31.25 MiB logits tensor, followed by an output write and a loss reduction | The primary cost is the wide softmax or log-softmax command. Increasing the group to 128 trades more parallelism per row against more local reduction work. |

## Memory, thermal and measurement limits

The tied 109,828,608-parameter GPT uses **1,676 MiB** for FP32 weights, gradients and two Adam moments alone. Activations, logits, casts, workspaces and the Python process add to that floor. The original B1, B2 and B4 recipes and the full-model trace go through a memory preflight. The available headroom in the controlled runs did not fit those allocations while preserving 1,536 MiB for the host. [Benchmark runner](../parity/performance.py)

OpenCL provides the 1,300 MHz cap. The Intel Graphics Control Library returned `PLATFORM_NOT_SUPPORTED` on this system. Level Zero Sysman enumerated one frequency and one energy domain, so the sustained runs sampled the resolved GPU frequency and driver throttling flags through that API. It enumerated zero temperature sensors. The Windows memory probes distinguish available RAM, commit headroom and process faults. System paging samples are machine-wide and include activity from other processes. See the [sustained training results](performance-0.18.2.md#sustained-training-and-telemetry). [Level Zero Sysman specification](https://oneapi-src.github.io/level-zero-spec/level-zero/latest/sysman/api.html), [Intel Graphics Control Library](https://github.com/intel/drivers.gpu.control-library)
