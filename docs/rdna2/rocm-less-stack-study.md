# ROCm-Less / Direct AMD Stack Study for `gfx1030` (`vllm-rdna`)

## 1. Purpose & Opt-In Contract

This study prototypes and benchmarks three progressive tiers for removing PyTorch/ROCm userspace intermediaries on AMD RDNA2 (`gfx1030`, Radeon PRO V620) in `vllm-rdna:rdna_extras`, while keeping the existing `rdna_extras` `_rocm_C` execution path **100% default and unmodified**.

| Mode (`VLLM_RDNA_DIRECT_BACKEND`) | Dispatch Layer | Loaded Shared Libraries | Pointer / VM Model | Default? |
|---|---|---|---|---|
| `off` | Standard `vllm._custom_ops` -> `_rocm_C.abi3.so` | Full ROCm + PyTorch (`libtorch`, `libamdhip64`, `librocblas`, `librccl`, etc.) | PyTorch HIP caching allocator | **Yes** |
| `hsaco` (Track 1) | `csrc/rocm_less/hip_direct.c` (`libhip_direct.so`) | `libc.so.6`, `ld-linux-x86-64.so.2` (dlopens process's already-loaded `libamdhip64.so.7` via `RTLD_NOLOAD`) | Zero-copy over PyTorch `data_ptr()` | Opt-in |
| `hsa` (Track 2) | `csrc/rocm_less/hsa_aql_runner.c` (`libhsa_aql_runner.so`) | `libc.so.6`, `ld-linux-x86-64.so.2` (dlopens `libhsa-runtime64.so.1` via `RTLD_NOLOAD`) | Zero-copy over PyTorch `data_ptr()`, bypasses `libamdhip64` | Opt-in |
| `kfd` (Track 3) | `rust/src/rdna-kfd/` (`libvllm_rdna_kfd.so` / `rdna-kfd-bench`) | `libgcc_s.so.1`, `libc.so.6`, `ld-linux-x86-64.so.2` (**zero ROCm userspace**) | Standalone `/dev/kfd` + `/dev/dri/renderD*` GPUVM + user-mode AQL ring/doorbell | Opt-in |

Environment variables (`vllm/envs.py`):

- `VLLM_RDNA_DIRECT_BACKEND`: `"off"` (default), `"hsaco"`, `"hsa"`, `"kfd"`.
- `VLLM_RDNA_DIRECT_HSACO_DIR`: Optional override directory for compiled `.hsaco` objects.
- `VLLM_RDNA_DIRECT_LIB_DIR`: Optional override directory for `libhip_direct.so`, `libhsa_aql_runner.so`, `libvllm_rdna_kfd.so`.
- `VLLM_RDNA_DIRECT_VARIANT`: `"raw"` (default, verified) or `"opt"` (experimental `asm-opt` pass).

When `VLLM_RDNA_DIRECT_BACKEND` is unset (`"off"`), `vllm.rdna_direct` is never imported and none of the direct `.so` libraries appear in `/proc/self/maps`.

---

## 2. Dynamic Library (`ldd`) Dependency Audit

Verified on `par1-cs25` (Linux `7.1.7-100.p2p_post7.fc43.x86_64`, ROCm `7.14.0` + PyTorch `2.12.0+rocm7.14.0`):

| Artifact | Linked Dependencies (`ldd`) | Notes |
|---|---|---|
| `_rocm_C.abi3.so` (default `rdna_extras`) | **66 entries** (`libc10`, `libtorch`, `libtorch_hip`, `libamdhip64`, `libhipblas`, `libMIOpen`, `libaotriton_v2`, `librocsolver`, etc.) | Full PyTorch + ROCm userspace dependency tree |
| `csrc/rocm_less/build/lib/libhip_direct.so` | `linux-vdso.so.1`, `libc.so.6`, `ld-linux-x86-64.so.2` (3 entries) | Zero `libtorch`, `librocblas`, `librccl`, `libhipblaslt`; reuses process `libamdhip64.so.7` via `RTLD_NOLOAD` |
| `csrc/rocm_less/build/lib/libhsa_aql_runner.so` | `linux-vdso.so.1`, `libc.so.6`, `ld-linux-x86-64.so.2` (3 entries) | Bypasses `libamdhip64.so` completely; writes 64-byte AQL packets & rings doorbell directly on `libhsa-runtime64.so` |
| `csrc/rocm_less/build/lib/libvllm_rdna_kfd.so` | `linux-vdso.so.1`, `libgcc_s.so.1`, `libc.so.6`, `ld-linux-x86-64.so.2` (4 entries) | **Zero ROCm userspace**: talks directly to `/dev/kfd` and `/dev/dri/renderD*` ioctls |
| `csrc/rocm_less/build/lib/rdna-kfd-bench` | `linux-vdso.so.1`, `libgcc_s.so.1`, `libc.so.6`, `ld-linux-x86-64.so.2` (4 entries) | Verified running cleanly under `env -i PATH=/usr/bin:/bin` |

---

## 3. Offline `.hip` -> `.s` -> `asm-opt` -> `.hsaco` Audit Metrics

Compiled offline via `tools/rdna/rocm_less/build_hsaco.py` using `/opt/rocm/core-7.14/lib/llvm/bin/clang++` (`amdgcn-amd-amdhsa`, `-mcpu=gfx1030`, COV5) + `ld.lld -shared`, audited by `rdna-kernel-factory/factory/ir/isa_audit.py` and optionally transformed by `asm_opt.py`:

| Code Object & Variant | Kernel | VGPR | SGPR | Spill | LDS (B) | Bank Conflicts | `sdot4` | Notes |
|---|---|---|---|---|---|---|---|---|
| `smoke_vdot4_asm.s` (pure `.s`) | `smoke_vdot4_asm` | 16 | 18 | 0 | 0 | **0** | 1 | Hand-written Wave32 COV5 `.s`; `isa_score=75.0` |
| `gemm_w8a8_i8_direct.hsaco` (`raw`) | `w8a8_act_quant_per_token_direct` | 28 | 23 | 0 | 64 | — | — | Verified (`relL2 < 0.008`) |
| `gemm_w8a8_i8_direct.hsaco` (`raw`) | `gemm_w8a8_i8_d1` | 229 | 36 | 0 | 32768 | 568 | 1024 | Verified (`relL2 = 0.0029–0.0079`) |
| `gemm_w8a8_i8_direct.hsaco` (`raw`) | `gemm_w8a8_i8_d6` / `d7` | 139 / 149 | 34 / 36 | 0 | 24576 / 16384 | (module total 568) | (module total 1024) | 0 spills |
| `gemm_w8a8_i8_direct_opt.hsaco` (`asm_opt`) | module | 229 | 36 | 0 | 32768 | 568 (`+0` recolored) | 1024 | `hoisted_loads=3, sunk_waitcnts=5`; **waitcnt sinking caused numerical corruption (`relL2 = 0.057..inf`)** — keep `raw` default |
| `moe_w4a8_bm8_direct.hsaco` (`raw`) | `w4a8_act_quant_pergroup_direct` / `moe_w4a8_bm8_g32_direct` | 27 / 119 | 23 / 66 | 0 | 0 / 64 | 185 | 256 | Baseline `BLOCK_M=8, NPT=4`; `isa_score=56.7` |
| `moe_w4a8_bm16_direct.hsaco` (`raw`) | `moe_w4a8_bm16_g32_direct` | **121** | 69 | 0 | 128 (+dyn `16*K`) | 152 | 256 | `BLOCK_M=16, NPT=2` breaks 170-VGPR cliff (`<=128` -> 2 waves/SIMD); `isa_score=59.59` |
| `moe_w4a8_bm16_direct_opt.hsaco` (`asm_opt`) | `moe_w4a8_bm16_g32_direct` | **122** | 69 | 0 | 128 (+dyn `16*K`) | **150** | 256 | `hoisted_loads=36, recolored_chains=1`, `0 sunk_waitcnts`; `isa_score=59.98`, `relL2=0.0` |

**`asm_opt.py` empirical findings**:

1. On `gemm_w8a8_i8_direct`, `v_dot4c_i32_i8` accumulators span the entire K-loop basic-block boundary so register recoloring saw 0 safe chains (`568 -> 568` bank conflicts), while `sunk_waitcnts=5` introduced hazardous `s_waitcnt` movement (`relL2 = 0.7295` on `256^3`, `0.0568–inf` on `M=2048`).
2. On `moe_w4a8_bm16_direct`, designing `NPT=2` + `__launch_bounds__(256, 2)` kept VGPRs at `121` (`122` after `asm_opt`), cleanly fitting 2 waves/SIMD (`<= 128`), and `asm_opt` ran with `0` sunk waitcnts and `0.0` numerical diff.

---

## 4. Live Hardware Results (`0000:d2:00.0`, Radeon PRO V620 `gfx1030`)

All tests verified `HIP_VISIBLE_DEVICES=1 -> 0000:d2:00.0 (gfx1030)` idle (`16 MiB` VRAM, `0%` busy) before launch.

### 4.1 Pure `.s` `v_dot4c_i32_i8` Smoke Test (`n = 4096`)

- Track 1 (`libhip_direct.so`): `hip_mismatches = 0`
- Track 2 (`libhsa_aql_runner.so`): `hsa_mismatches = 0`
- Track 3 (`rdna-kfd-bench`, `env -i PATH=/usr/bin:/bin`): `mismatches = 0`

### 4.2 Dense W8A8 Prefill GEMM (`D1_I8`, `[M x K] * [N x K]^T`)

| Shape | `_rocm_C` (ms) | Track 1 `hip_raw` (ms / TFLOP/s) | Track 2 `hsa_raw` (ms / TFLOP/s) | `relL2` (`hip_raw`) | `max_diff` vs `_rocm_C` | `max_diff` (`hsa` vs `hip`) | Track 1 `hip_opt` (`relL2` — broken) |
|---|---|---|---|---|---|---|---|
| `gdn_in_proj_qkvz` `[2048x2560x4096]` | 0.6213 | **0.6214** (69.11) | 0.7238 (59.34) | 0.007933 | 0.03125 | **0.0** | 0.056773 |
| `qsa_qkv_proj` `[2048x2560x2048]` | 0.3536 | **0.3535** (60.75) | 0.3958 (54.25) | 0.007928 | 0.03125 | **0.0** | 0.074336 |
| `qsa_o_proj` `[2048x1536x2560]` | 0.2521 | 0.2633 (61.17) | 0.3143 (51.25) | 0.007641 | 0.015625 | **0.0** | `inf` |

Track 3 standalone (`/dev/kfd` via `rdna-kfd-bench`): `[256x256]x[256x256]` `gemm_w8a8_i8_d1` verified `relL2 = 0.002876`.

*Note on Track 2 W8A8 GEMM timing*: `HsaAqlBackend.gemm_w8a8_i8` synchronizes the PyTorch HIP stream before enqueue and waits synchronously on completion signal after each call (`hsa_direct_submit_and_wait`), whereas Track 1 (`libhip_direct.so`) enqueues directly onto PyTorch's async `hipStream_t`, explaining the `0.04–0.10 ms` synchronous roundtrip delta.

### 4.3 MoE W4A8 (`M=2048, E=128, K=2560, topk=10, g=32`)

| Shape | `_rocm_C bm=8` (ms) | Track 1 `bm=8` (ms / TMAC/s) | Track 1 `bm=16 raw` (ms / TMAC/s) | Track 1 `bm=16 opt` (ms / TMAC/s) | `relL2` vs `_rocm_C bm=8` |
|---|---|---|---|---|---|
| `flashnext_w13` (`N=1280`) | 3.568 | 3.855 (17.41) | 4.964 (13.52, 0.72x) | 4.982 (13.47, 0.72x) | **0.0** (all variants) |
| `flashnext_w2_640` (`N=640`) | 2.382 | **2.381** (14.09) | 3.050 (11.00, 0.78x) | 3.056 (10.98, 0.78x) | **0.0** (all variants) |
| `flashnext_w2_2560` (`N=2560`) | 6.707 | 6.817 (19.69) | 9.101 (14.75, 0.74x) | 9.109 (14.73, 0.74x) | **0.0** (all variants) |

`moe_w4a8_bm16_direct` is numerically bit-identical (`relL2 = 0.0`, `max_diff = 0.0`) to `_rocm_C` `bm=8`. On densely populated `M=2048` prefill, `bm=8` (`N_TILE=1024`, `LDS = 20 KiB`) remains faster than `bm=16` (`N_TILE=512`, `LDS = 40 KiB`) because doubling dynamic LDS cuts workgroups-per-CU residency and halves N-tile reuse.

### 4.4 `rdna_ops._rdna_dense_gemm` Parity & Default-Mode Check

- `VLLM_RDNA_DIRECT_BACKEND=off` vs `hsaco`: `max_diff = 1.907e-6` (`[128x256]`)
- `VLLM_RDNA_DIRECT_BACKEND=off` vs `hsa`: `max_diff = 1.907e-6` (`[128x256]`)
- **Default mode (`VLLM_RDNA_DIRECT_BACKEND` unset)**:
    - `envs.VLLM_RDNA_DIRECT_BACKEND == "off"`
    - `vllm.rdna_direct` not in `sys.modules`; zero direct `.so` libraries in `/proc/self/maps`
    - `_rdna_dense_gemm` matches `_rocm_C.gemm_w8a8_i8_rdna2` with `max_diff = 0.0`.

### 4.5 5-Way Kernel Dispatch Latency (`1,000` tiny launches on V620 `0000:d2:00.0`)

| Dispatch Path | Mode | Latency (µs / launch) | Relative to Eager | Notes |
|---|---|---|---|---|
| PyTorch -> `torch.ops._rocm_C` | Batched async | **11.880 µs** | 1.00x | Dispatcher + ATen wrapper + HIP stream launch |
| PyTorch -> `hipGraph` replay (`100` ops/graph) | Batched replay | **8.909 µs** | 1.33x faster | Graph launch overhead amortized across 100 ops |
| **Track 1 (`libhip_direct.so`)** | Batched async (`hipModuleLaunchKernel`) | **3.764 µs** | **3.16x faster** | C `ctypes` directly onto PyTorch `hipStream_t` |
| **Track 2 (`libhsa_aql_runner.so`)** | Batched AQL ring + 1 doorbell | **6.998 µs** | 1.70x faster | `ctypes` + Python `struct.pack` per op |
| **Track 2 (`libhsa_aql_runner.so`)** | Per-dispatch doorbell + active signal wait | **18.250 µs** | — | Full host-GPU-host roundtrip per op |
| **Track 3 (`rdna-kfd-bench`, zero ROCm)** | Batched `/dev/kfd` AQL ring + 1 doorbell | **4.205 µs** | **2.83x faster** | Pure Rust userspace writing ring + MMIO doorbell |
| **Track 3 (`rdna-kfd-bench`, zero ROCm)** | Per-dispatch MMIO doorbell + spin wait | **12.577 µs** | — | Full host-GPU-host roundtrip without ROCr (`-31%` vs Track 2 per-sync!) |

### 4.6 Decode GEMV, Layernorm, GatedNorm, mRoPE & MoE W4A8 (`g=128`) Parity (`tools/rdna/rocm_less/test_direct_kernels.py`)

All standalone torch-free `.hsaco` kernels in `csrc/rocm_less/kernels/{gemv_i8_direct,norm_rope_direct,moe_w4a8_g128_direct}.hip` match `torch.ops._rocm_C` **bit-for-bit (`max_abs_diff = 0.0`, `rel_l2 = 0.0`)** on `0000:d2:00.0` via both Track 1 (`libhip_direct.so`, including `torch.cuda.CUDAGraph` capture & replay) and Track 2 (`libhsa_aql_runner.so`, both single-op and `batch_scope()` multi-op AQL chaining):

- `gemv_i8_w{1,2,4,8}_m{1..8}` & `gemv_i8_w{1,2,4,8}_m{12,16,24,32}_g` across `M={1,4,8,12,24}` and `N={256,512,1024,2048,6144}`: `max_abs_diff = 0.0`
- `gemv_f16_w{1,2,4,8}_m{1..8}` & `gemv_f16_w8_m{16,24,32}_g`: `max_abs_diff = 0.0`
- `rms_norm`, `gemma_rms_norm` (contiguous & row-strided views), `fused_add_rms_norm` (in-place residual+norm), `gated_rms_norm` (silu/sigmoid + 3D strided `z` view): `max_abs_diff = 0.0`
- `mrope_forward_rdna2_direct` (interleaved & split/NeoX/GPT-J): `max_abs_diff = 0.0`
- `moe_w4a8_bm{4,8}_g{32,64,128}_direct` (`use_v2_format=False` GPTQv1 & `True` AWQ): `max_abs_diff = 0.0`
- `CUDAGraph` capture & replay of `hsaco` (`fused_add_rms_norm -> gemv_i8`) and Track 2 `hsa.batch_scope()` multi-op chain: `max_abs_diff = 0.0`

### 4.7 40-Layer Decode-Step AQL Microbenchmark (`tools/rdna/rocm_less/bench_decode_step_aql.py`)

Measured on `0000:d2:00.0` across 40 hybrid layers (30 GDN + 10 Full-Attn Qwen3.6-35B-A3B TP=2 shapes + `lm_head`, ~220 kernel launches/step; `max_diff = 0.0` across all modes):

| Dispatch Mode | M=1 Step (ms) | M=4 Step (ms) | Notes |
|---|---|---|---|
| PyTorch Eager (`torch.ops._rocm_C`) | 2.469 | 2.646 | C++ pybind11 dispatcher |
| PyTorch `CUDAGraph` (`_rocm_C`) | 1.951 | 2.243 | HIP graph replay |
| **Track 1 (`hsaco`) Eager (`ctypes`)** | 4.039 | 4.283 | ~12 µs/op Python `ctypes` call boundary (~2.6 ms CPU overhead) |
| **Track 1 (`hsaco`) `CUDAGraph` Replay** | **1.799** (**-7.8%**) | **2.092** (**-6.7%**) | Zero Python/`ctypes` overhead + lighter `.hsaco` module dispatch; fastest decode |
| **Track 2 (`hsa`) Batched AQL (`ctypes`)** | 4.271 | 4.689 | Single doorbell/wait, but Python `ctypes` per-op enqueue dominates |
| **Track 2 (`hsa`) Recorded AQL Plan Replay (`C`)** | **2.178** (**-11.7% vs eager**) | **2.471** (**-6.6% vs eager**) | `hsa_direct_plan_replay()` writes all AQL packets in C with `HSA_FENCE_SCOPE_AGENT`, 1 doorbell, 1 wait (zero HIP runtime) |

### 4.8 End-to-End OpenAI Serving (`Qwen3.6-35B-A3B-GPTQ-Int4`, TP=2 `card2,card3` on `par1-cs25`)

Model served via OpenAI `/v1/completions` SSE (`dtype=float16`, `--attention-backend RDNA_ATTN`, `--mamba-ssm-cache-dtype float16`, `VLLM_RDNA_DENSE_INT8=1`, `VLLM_RDNA_DENSE_INT8_ONLY=1`, `VLLM_RDNA_DENSE_W8A8_PREFILL=1`, `VLLM_RDNA2_W4A8_SDOT4=1`, `VLLM_RDNA_GEMMA_RESIDUAL_DIRECT=1`, `input_len=1024`, `output_len=128`, all runs verified `coherent_ok=True`):

| Configuration (`VLLM_RDNA_DIRECT_BACKEND`) | Mode | Conc | TTFT p50 / Mean (ms) | ITL Mean / p50 / p99 (ms) | Req Prefill / Decode (tok/s) | Agg Decode (tok/s) | Peak VRAM / Host RSS (MiB) |
|---|---|---|---|---|---|---|---|
| `off` (default baseline) | Eager | c=1 | 246.8 / 247.2 | 47.97 / 46.39 / 61.22 | 4144.3 / 20.8 | 20.2 | 56,026 / 9,449 |
| `hsaco` (baseline: W8A8 prefill only) | Eager | c=1 | 245.8 / 246.5 | 46.37 / 45.87 / 55.70 | 4154.5 / 21.6 | 20.9 | 56,061 / 9,436 |
| `hsaco` (**full wired: GEMV+Norm+mRoPE+MoE+W8A8**) | Eager | c=1 | **243.3 / 244.4** | 55.57 / 55.26 / 59.80 | **4190.3** / 18.0 | 17.5 | 55,906 / **9,266** |
| `hsa` (full wired, AQL stream sync/op) | Eager | c=1 | 408.7 / 410.1 | 66.70 / 66.53 / 84.59 | 2499.4 / 15.0 | 14.4 | 56,026 / 9,342 |
| `off` (default baseline) | `FULL_AND_PIECEWISE` CG | c=1 | 250.1 / 250.3 | 10.01 / 9.90 / 14.40 | 4091.9 / 99.9 | 84.1 | 54,685 / 9,637 |
| `hsaco` (baseline: W8A8 prefill only) | `FULL_AND_PIECEWISE` CG | c=1 | 248.8 / 249.3 | **9.98** / **9.88** / 13.22 | 4108.0 / **100.2** | **84.4** | 54,693 / 9,630 |
| `hsaco` (**full wired: all direct ops in CG**) | `FULL_AND_PIECEWISE` CG | c=1 | **245.8 / 246.5** | 10.19 / 10.13 / **10.59** | **4154.1** / 98.2 | 83.1 | 54,961 / **9,421** |
| `off` (default baseline) | Eager | c=4 | **687.2** / 667.0 | 61.95 / 59.01 / 97.11 | 1552.9 / 16.2 | 59.7 | 56,055 / 9,449 |
| `hsaco` (baseline: W8A8 prefill only) | Eager | c=4 | 730.6 / 697.6 | **48.07 / 47.43** / 63.18 | 1494.7 / **20.8** | **75.1** | 56,133 / 9,437 |
| `hsaco` (**full wired**) | Eager | c=4 | 691.4 / **657.6** | 57.40 / 56.70 / **60.58** | **1584.0** / 17.4 | 64.3 | 55,978 / **9,267** |
| `hsa` (full wired, AQL stream sync/op) | Eager | c=4 | 1004.9 / 939.3 | 69.45 / 68.92 / 80.44 | 1113.7 / 14.4 | 52.4 | 56,098 / 9,342 |
| `off` (default baseline) | `FULL_AND_PIECEWISE` CG | c=4 | 727.0 / 703.3 | **13.41 / 12.87** / 16.44 | 1493.8 / **74.8** | 212.4 | 54,762 / 9,640 |
| `hsaco` (baseline: W8A8 prefill only) | `FULL_AND_PIECEWISE` CG | c=4 | 730.3 / 716.2 | **13.32 / 12.86 / 15.73** | 1467.8 / 75.3 | 212.2 | 54,769 / 9,634 |
| `hsaco` (**full wired: all direct ops in CG**) | `FULL_AND_PIECEWISE` CG | c=4 | **693.6 / 648.0** | 13.47 / 13.07 / 16.17 | **1620.1** / 74.4 | **216.6** | 55,033 / **9,426** |

**Key End-to-End Architectural Conclusions**:

1. **80% of eager decode latency is host Python/PyTorch dispatch (`48–62 ms` eager -> `10.0–13.4 ms` CUDAGraph)**. Replacing individual PyTorch custom ops with Python `ctypes` -> `libhip_direct.so` inside eager mode adds ~12 µs/op (`ctypes` FFI cost), which raises eager decode ITL (`47.97 -> 55.57 ms` at c=1) unless wrapped by graph/plan replay.
2. **Capturing direct `.hsaco` kernels inside `FULL_AND_PIECEWISE` CUDAGraph (`wired_hsaco_cg`) eliminates Python/`ctypes` dispatch completely**, improving **c=1 warmup TTFT (`512.1 -> 187.6 ms`)**, **c=1 p99 ITL jitter (`14.40 -> 10.59 ms`, -26.5%)**, **c=4 mean TTFT (`703.3 -> 648.0 ms`, -7.9%, +8.5% prefill tok/s)**, **c=4 aggregate decode throughput (`212.4 -> 216.6 tok/s`, +2.0%)**, and **Host RSS (`9,640 -> 9,426 MiB`, -214 MiB)**. `VLLM_RDNA_DIRECT_STATS=1` confirmed all 8 wired op families executed identically across both TP ranks (`95,610 gemv_i8`, `23,670 gemv_f16`, `64,720 fused_add_rms_norm`, `24,270 gated_rms_norm`, `16,989 gemma_rms_norm`, `8,093 mrope_forward`, `2,160 gemm_w8a8_i8`, `960 moe_w4a8_gemm`).
3. **True ROCm-less `HSA`/`KFD` ITL path**: Track 2 (`hsa`) running interleaved inside PyTorch eager suffers mandatory HIP-stream <-> AQL-queue synchronization (`66.70 ms` c=1 ITL), whereas compiling/recording the whole decode step in C (`hsa_direct_plan_replay`) drops the 40-layer kernel sequence from `4.27 ms` (`ctypes`) to `2.18 ms` (beating `torch_eager` `2.47 ms` by `11.7%`). Unlocking sub-`2 ms` whole-step decode **without any HIP/CUDAGraph runtime** therefore requires either a native C/Rust whole-step loop (e.g., `vllm-rs` / C++ runner) or wrapping FlashAttention + GDN + RCCL into `.hsaco` so PyTorch never interleaves mid-step.

---

## 5. Low-Level AMD/KFD/HSA/HIP Engineering Findings

1. **`libamdhip64.so.7` vs `libamdhip64.so` in `rocm-sdk` (`venv-7.14.0`)**: PyTorch bundles `_rocm_sdk_core/lib/libamdhip64.so.7` with no unversioned `.so` symlink. Opening `"libamdhip64.so"` with `RTLD_NOLOAD` fails and falls back to `/opt/rocm/core-7.14/lib/libamdhip64.so`, loading a second uninitialized HIP runtime (`hipModuleGetFunction=500` / segfaults). Always try `"libamdhip64.so.7"` with `RTLD_NOLOAD` first.
2. **`gfx1030` uses `HSA_PROFILE_BASE`**: Passing `HSA_PROFILE_FULL` to `hsa_executable_create_alt` rejects all `gfx1030` `.hsaco` code objects. Query `HSA_AGENT_INFO_PROFILE` (`0` = `HSA_PROFILE_BASE`) dynamically.
3. **`hsa_code_object_reader` memory lifetime**: `hsa_code_object_reader_create_from_memory` does not copy the ELF buffer; freeing `buf` before `hsa_executable_load_agent_code_object` / `hsa_executable_freeze` / `hsa_code_object_reader_destroy` causes use-after-free failures.
4. **Linux `/dev/kfd` (kernel `7.1.7`) UAPI & `amd_queue_t` MEC requirements**:
   - `AMDKFD_IOC_GET_PROCESS_APERTURES_NEW` rejects `num_of_nodes > topology_nodes`; query with `num_of_nodes = 0` first to obtain exact count (`8` on `par1-cs25`).
   - `AMDKFD_IOC_CREATE_QUEUE` requires unified CPU==GPU VAs (`mmap(PROT_NONE)` reservation inside `gpuvm_base..gpuvm_limit` before `ALLOC_MEMORY_OF_GPU` + `MAP_MEMORY_TO_GPU` + `mmap(MAP_FIXED)`), AND **`cwsr` (`0x17ef000`) MUST be GPU-mapped via 2 MiB-aligned `USERPTR`** (`USERPTR | WRITABLE | EXECUTABLE | NO_SUBSTITUTE | COHERENT | UNCACHED = 0xd6000004`).
   - MEC locates the `amd_queue_t` header via `read_pointer_address - read_dispatch_id_field_base_byte_offset`: `ctrl_buf` MUST populate `hsa_queue` header (`+0x00`), `ring_base_address` (`+0x08`), `size` (`+0x18`), **`write_dispatch_id` at `+0x38`** (NOT `+0x40`, which is `group_segment_aperture_base_hi = lds_base >> 32`!), `private_segment_aperture_base_hi` (`+0x44`), `max_cu_id=71` (`+0x48`), `max_wave_id=31` (`+0x4c`), `read_dispatch_id` (`+0x80`), **`read_dispatch_id_field_base_byte_offset = 0x80` at `+0x88`**, `scratch_resource_descriptor[4]` (`+0x90`), and `queue_properties = 2` (`IS_PTR64`, `+0xb4`). Without `+0x88 = 0x80` and `AMDKFD_IOC_SET_MEMORY_POLICY`, both `BARRIER_AND` and `KERNEL_DISPATCH` stall at `rptr=0`.
   - Before dispatching shaders on `/dev/kfd`, also configure `AMDKFD_IOC_SET_SCRATCH_BACKING_VA` (`0xc0104b11`) and `AMDKFD_IOC_SET_TRAP_HANDLER` (`0x40184b13`, minimal `s_endpgm` `0xbf810000`).
5. **`amdkfd` `kfd_process` isolation vs HSA zero-copy**: Linux `amdkfd` binds one `kfd_process` per `struct mm_struct`. When PyTorch/ROCr already owns the KFD VM on the target GPU inside a Python process, a separate `libvllm_rdna_kfd.so` instance cannot call `ACQUIRE_VM` on that same GPU from the same process, so **Track 2 (`libhsa_aql_runner.so`) is the practical ROCm-runtime-bypass path inside PyTorch (zero-copy over `data_ptr()`)**, while **Track 3 (`/dev/kfd` Rust) is the true ROCm-free standalone engine** (ideal for pure C++/Rust workers/daemons that own their own GPU context).
6. **Cold-start `/dev/kfd` doorbell behavior**: After >5s GPU idle on `0000:d2:00.0`, the first standalone `/dev/kfd` queue-create process missed its initial MMIO doorbell on `BARRIER_AND` / `KERNEL_DISPATCH` (even with `RUNTIME_ENABLE` or `MMIO_REMAP`), whereas subsequent processes completed immediately (`0.05 ms`).

---

## 6. Reproduction Commands (`par1-cs25`, idle GPU `0000:d2:00.0`)

Build Track 1 + Track 2 + `.hsaco` objects:

```bash
python3 tools/rdna/rocm_less/build_hsaco.py \
  --kernel-dir csrc/rocm_less/kernels \
  --out-dir csrc/rocm_less/build/hsaco \
  --asm-opt /home/chenco_adm/w4a8_runs/rocm_less/factory/factory/ir/asm_opt.py \
  --isa-audit /home/chenco_adm/w4a8_runs/rocm_less/factory/factory/ir/isa_audit.py

gcc -O3 -shared -fPIC csrc/rocm_less/hip_direct.c -ldl -o csrc/rocm_less/build/lib/libhip_direct.so
gcc -O3 -shared -fPIC -I/opt/rocm/core-7.14/include csrc/rocm_less/hsa_aql_runner.c -ldl -o csrc/rocm_less/build/lib/libhsa_aql_runner.so
```

Build & run Track 3 (`rdna-kfd`) with zero ROCm environment:

```bash
cargo build --release --manifest-path rust/Cargo.toml -p vllm-rdna-kfd
env -i PATH=/usr/bin:/bin rust/target/release/rdna-kfd-bench \
  --bdf 0000:d2:00.0 --hsaco-dir csrc/rocm_less/build/hsaco --iters 1000
```

Run Track 1/2 Python verification, parity, 40-layer AQL decode microbenchmark, and OpenAI serving benchmark:

```bash
HIP_VISIBLE_DEVICES=1 PYTHONPATH=/home/chenco_adm/w4a8_runs/rocm_less/vllm_tree \
  python tools/rdna/rocm_less/bench_rocm_less.py \
  --bdf 0000:d2:00.0 \
  --lib-dir csrc/rocm_less/build/lib \
  --hsaco-dir csrc/rocm_less/build/hsaco \
  --iters 1000

HIP_VISIBLE_DEVICES=1 PYTHONPATH=/home/chenco_adm/w4a8_runs/rocm_less/vllm_tree \
  python tools/rdna/rocm_less/test_direct_kernels.py \
  --bdf 0000:d2:00.0 \
  --lib-dir csrc/rocm_less/build/lib \
  --hsaco-dir csrc/rocm_less/build/hsaco

HIP_VISIBLE_DEVICES=1 PYTHONPATH=/home/chenco_adm/w4a8_runs/rocm_less/vllm_tree \
  python tools/rdna/rocm_less/bench_decode_step_aql.py \
  --bdf 0000:d2:00.0 \
  --lib-dir csrc/rocm_less/build/lib \
  --hsaco-dir csrc/rocm_less/build/hsaco

python tools/rdna/rocm_less/bench_serve_rocm_less.py \
  --host 127.0.0.1 --port 18825 \
  --model-path /home/chenco_adm/models/Qwen3.6-35B-A3B-GPTQ-Int4 \
  --input-len 1024 --output-len 128 --concurrencies 1,4 --cards card2,card3
```
