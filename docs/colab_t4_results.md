# NVIDIA Tesla T4 (Google Colab) Live Verification & Benchmark Report (R2 Hardened)

- **Notebook**: [FULD_NVIDIA_CUDA_Colab.ipynb](../notebooks/FULD_NVIDIA_CUDA_Colab.ipynb)
- **Colab Link (Saved Outputs)**: https://colab.research.google.com/drive/1qh3q6O9UMzn-zb-Reqy_MH0oMW8UNrRa
- **Hardware**: NVIDIA Tesla T4 (15,360 MiB GDDR6, Compute Capability `7.5`, Driver `580.82.07`)
- **Software**: Python `3.13.16`, PyTorch `2.14.1+cu130`, CUDA `13.0` (`nvcc 13.0`), Triton `3.8.0`
- **Native BF16 (`sm_80+`)**: `False` (emulated BF16 skipped cleanly by `has_native_bf16()`)

## 1. Live GPU Test Suite (`pytest -v`) — 4/4 PASSED

- `test_cpu_contracts`: **PASSED** (incl. R2 weight/momentum-aliased grad safety, NaN momentum rejection, `state["global"]` rollback, pre-hook `fuld_meta` update, external frozen grad skip)
- `test_exact_quad_high_and_low_beta`: **PASSED**
- `test_cuda_cpp_live`: **PASSED** (`nvcc 13.0` build, `float4`, `total_elems=17` scalar fallback, byte-interval overlap rejection `buf[:16]` vs `buf[1:17]`, `Inf` int64 counter, dual-finite FMA overflow protection with `nf=0`, `CUDAGraph` vs eager equivalence)
- `test_triton_live`: **PASSED** (Triton `3.8.0` contracts + live `TRACK_NF=True` `Inf` detection + Triton `CUDAGraph` vs eager equivalence)

Direct numerical equivalence (`n = 4,099` odd elements):

| `alpha` | `mode` | `max\|CUDA - CPU\|` | `max\|Triton - CPU\|` | `max\|Triton - CUDA\|` |
|---:|---|---:|---:|---:|
| `1.0` | `author` | `1.19e-07` | `2.38e-07` | `2.38e-07` |
| `1.0` | `paper` | `1.19e-07` | `2.38e-07` | `2.38e-07` |
| `1.75` | `author` | `2.38e-07` | `2.38e-07` | `2.38e-07` |
| `1.75` | `paper` | `2.38e-07` | `2.38e-07` | `2.38e-07` |
| `2.0` | `author` | `0.00e+00` | `2.38e-07` | `2.38e-07` |
| `2.0` | `paper` | `0.00e+00` | `2.38e-07` | `2.38e-07` |

## 2. Exp 1 — Section 4.1 1D Quartic Potential Sampler (400M Steps)

| `alpha` | Batched NumPy (4k×2k) | CUDA Same-Scale (4k×2k) | Same-Scale Speedup | CUDA Full (200k×2k = 400M) | Peak Throughput | FULD L1 / fail% | Matched-Noise UD L1 / fail% | Eq.(7) UD L1 / fail% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.0` | 409.2 ms | **2.29 ms** | **178.7×** | **21.40 ms** | **18.69B steps/s** | `0.0311` / `0.00%` | `0.7803` / `0.92%` | `0.5163` / `0.40%` |
| `1.9` | 621.9 ms | **5.26 ms** | **118.3×** | **66.63 ms** | **6.00B steps/s** | `0.0172` / `0.00%` | `0.0521` / `0.00%` | `0.1811` / `0.00%` |
| `2.0` | 248.0 ms | **1.13 ms** | **219.4×** | **15.18 ms** | **26.35B steps/s** | `0.0166` / `0.00%` | `0.0154` / `0.00%` | `0.1574` / `0.00%` |

General-$\beta$ check ($\alpha = 1.0, \beta = 4.0$, Exact $E[x^2]=0.8327, E[x^4]=1.0827$):
- Paper Eq. (19) unscaled: $E[x^2] = 0.8427$, $E[x^4] = 1.1411$, `L1 = 0.0530`
- Corrected $\beta$-scaled: $E[x^2] = 0.8344$, $E[x^4] = 1.0743$, **`L1 = 0.0231`**

## 3. Exp 2 — MNIST Benchmarks on Tesla T4

### Part A: Controlled 100-Step Attribution (Identical Init, Momentum, and Batches)

| Implementation | 100-Step Time | Speedup vs Author | `Δw` vs Ref |
|---|---:|---:|---:|
| 1. Author `SGD_fm` (CPU `np.digitize`) | 4,940.9 ms | 1.0× | ref LUT |
| 2. Uniform direct-index LUT (CPU) | 1,032.5 ms | 4.8× | `0.00e+00` |
| 3. PyTorch CPU rational (FP32) | 895.5 ms | 5.5× | ref rational |
| 4. `FastFULDPyTorch` (CUDA unfused FP32) | 633.36 ms | 7.8× | `9.00e-05` |
| 5. `FastFULDCUDA` (Triton, eager FP32) | 147.62 ms | 33.5× | `9.00e-05` |
| 6. `FastFULDCUDA` (CUDA `float4`, eager FP32) | 150.26 ms | 32.9× | `9.00e-05` |
| **7. `FastFULDCUDA` + CUDA Graph (FP32)** | **56.29 ms** | **87.8×** | `9.00e-05` |
| 8. BF16 AMP | skipped | — | T4 (`sm_75`) lacks native BF16 Tensor Cores (`sm_80+`) |

### Part B: Pure Optimizer Step Microbenchmark (FP32, Shared `p/g/v`, `20 B/param` effective)

| Model Size | PyTorch `SGD(fused=True)` | `FastFULDCUDA` CUDA (`a=2.0`) | `FastFULDCUDA` CUDA (`a=1.75`) | `FastFULDCUDA` Triton (`a=2.0`) | `FastFULDCUDA` Triton (`a=1.75`) |
|---|---:|---:|---:|---:|---:|
| 335K params (8 tensors) | 0.083 ms (80.8 GB/s) | **0.068 ms (`1.22×`, 98.5 GB/s)** | 0.092 ms (`0.90×`, 73.1 GB/s) | 0.124 ms (`0.67×`, 54.1 GB/s) | 0.097 ms (`0.86×`, 69.3 GB/s) |
| 10.0M params (10 tensors) | 0.856 ms (232.7 GB/s) | 0.827 ms (`1.04×`, 241.0 GB/s) | **0.822 ms (`1.04×`, 242.3 GB/s)** | 0.835 ms (`1.02×`, 238.5 GB/s) | 0.829 ms (`1.03×`, 240.4 GB/s) |
| 100.7M params (16 tensors) | 8.764 ms (229.7 GB/s) | 8.364 ms (`1.05×`, 240.7 GB/s) | **8.304 ms (`1.06×`, 242.4 GB/s)** | 8.406 ms (`1.04×`, 239.5 GB/s) | 8.329 ms (`1.05×`, 241.7 GB/s) |

> Effective bandwidth (`242.4 GB/s`) is ~76% of Tesla T4's `320 GB/s` theoretical GDDR6 spec (`20 B/param` logical traffic; actual DRAM bytes require hardware counters).

### Part C: Fair 10,000-Step Full MNIST Training

| Configuration | 10k-Step Time | ms / step | Test Acc | Notes |
|---|---:|---:|---:|---|
| PyTorch `SGD(fused=True)` eager | 15.30 s | 1.53 ms | 97.50% | Starts from empty momentum buffer |
| PyTorch `SGD(fused=True)` + CUDA Graph | 3.03 s | 0.30 ms | 97.51% | Aligned initial `momentum_buffer = -v0/lr` |
| `FastFULDCUDA` (CUDA `float4`, eager, `a=1.75`) | 14.89 s | 1.49 ms | 98.10% | `1.03×` vs eager SGD |
| **`FastFULDCUDA` + CUDA Graph (FP32, `a=1.75`)** | **2.89 s** | **0.29 ms** | **98.10%** | **`5.15×` vs eager FULD, `1.05×` vs Graph SGD, `Δw=0.00e+00` vs eager** |
| BF16 AMP | skipped | — | — | T4 (`sm_75`) lacks native BF16 Tensor Cores (`sm_80+`) |

### Part D: Paper Fig. 5/6 Approx Sweep (56 Runs × 10,000 Steps on Reused CUDA Graphs, ~2 min total)

#### Width = 128 (`train_acc% / test_acc%`, last-two-100th avg, 1 seed)
| Depth | `a=1.00` | `a=1.25` | `a=1.50` | `a=1.75 (auth)` | `a=1.75 (paper)` | `Linear(0.51*v)` | `a=2.00 (SGDm)` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| D=2 | 99.34 / 97.18 | 100.00 / 97.84 | 100.00 / 98.02 | 100.00 / 97.92 | 99.23 / 96.83 | 100.00 / 97.87 | 99.45 / 97.15 |
| D=3 | 99.48 / 97.53 | 99.63 / 97.53 | 99.77 / 97.72 | 99.71 / 97.74 | 99.10 / 96.84 | **99.87 / 97.83** | 99.40 / 97.36 |
| D=4 | 99.48 / 97.62 | 99.74 / 97.66 | 99.73 / 97.67 | 99.49 / 97.60 | 99.12 / 97.05 | **99.73 / 97.71** | 99.48 / 97.57 |
| D=5 | 99.45 / 97.35 | 99.72 / 97.73 | 99.77 / 97.90 | 99.74 / 97.67 | 99.61 / 97.90 | **99.70 / 97.72** | 99.49 / 97.49 |

#### Width = 256 (`train_acc% / test_acc%`, last-two-100th avg, 1 seed)
| Depth | `a=1.00` | `a=1.25` | `a=1.50` | `a=1.75 (auth)` | `a=1.75 (paper)` | `Linear(0.51*v)` | `a=2.00 (SGDm)` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| D=2 | 99.73 / 97.75 | 100.00 / 98.32 | 100.00 / 98.37 | 100.00 / 98.16 | 99.62 / 97.69 | **100.00 / 98.27** | 99.82 / 97.98 |
| D=3 | 99.15 / 97.47 | 99.83 / 97.97 | 99.97 / 98.15 | 100.00 / 98.31 | 99.31 / 97.48 | **100.00 / 98.32** | 99.47 / 97.64 |
| D=4 | 99.73 / 97.94 | 99.69 / 97.86 | 99.91 / 98.25 | 99.87 / 98.05 | 99.54 / 97.56 | **99.94 / 98.14** | 99.75 / 97.74 |
| D=5 | 99.68 / 97.80 | 99.84 / 97.89 | 99.85 / 97.85 | 99.65 / 97.97 | 99.54 / 97.57 | **99.94 / 98.31** | 99.76 / 97.98 |

### Remaining Hardware-Unverified Paths (Single-T4 Colab)
- Multi-GPU (`cuda:1` on non-default stream while active device is `cuda:0`).
- Ampere+ (`sm_80+`) native BF16 Tensor Core execution (`has_native_bf16() == True`).
