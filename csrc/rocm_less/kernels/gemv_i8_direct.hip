// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Torch-free standalone HIP kernels for RDNA2 (gfx1030) decode skinny GEMV:
//   - gemv_i8_*  : int8 weight-only + per-channel fp16 scale (+ optional bias)
//   - gemv_f16_* : fp16 skinny GEMV (+ optional bias)
// Mirrors csrc/rocm/skinny_gemms_rdna2.cu with pure extern "C" ABI.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ half2 rdna_i8x2_to_h2(int lo, int hi) {
  return __floats2half2_rn(static_cast<float>(lo), static_cast<float>(hi));
}

template <int WAVES, int MT, bool GUARD>
__device__ __forceinline__ void gemv_i8_impl(const half* __restrict__ x,
                                             const int8_t* __restrict__ w,
                                             const half* __restrict__ scale,
                                             const half* __restrict__ bias,
                                             half* __restrict__ y, const int N,
                                             const int K, const int M) {
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int n = blockIdx.x * WAVES + wave;
  if (n >= N) return;
  const int K16 = K / 16;
  const uint4* __restrict__ wrow =
      reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K);
  const uint4* __restrict__ xr = reinterpret_cast<const uint4*>(x);
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
  constexpr int UNROLL = (MT > 8) ? 1 : 4;
  for (int i = lane; i < K16; i += 32 * UNROLL) {
    uint4 wq[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int idx = i + 32 * u;
      wq[u] = (idx < K16) ? wrow[idx] : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int idx = i + 32 * u;
      if (idx < K16) {
        const int32_t* q = reinterpret_cast<const int32_t*>(&wq[u]);
        half2 wh[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int32_t v = q[j];
          wh[2 * j] = rdna_i8x2_to_h2(static_cast<int8_t>(v & 0xff),
                                      static_cast<int8_t>((v >> 8) & 0xff));
          wh[2 * j + 1] = rdna_i8x2_to_h2(static_cast<int8_t>((v >> 16) & 0xff),
                                          static_cast<int8_t>((v >> 24) & 0xff));
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (GUARD && m >= M) continue;
          const uint4 xa = xr[(static_cast<size_t>(m) * K16 + idx) * 2];
          const uint4 xb = xr[(static_cast<size_t>(m) * K16 + idx) * 2 + 1];
          const half2* xh0 = reinterpret_cast<const half2*>(&xa);
          const half2* xh1 = reinterpret_cast<const half2*>(&xb);
          float a = acc[m];
          a = __builtin_amdgcn_fdot2(wh[0], xh0[0], a, false);
          a = __builtin_amdgcn_fdot2(wh[1], xh0[1], a, false);
          a = __builtin_amdgcn_fdot2(wh[2], xh0[2], a, false);
          a = __builtin_amdgcn_fdot2(wh[3], xh0[3], a, false);
          a = __builtin_amdgcn_fdot2(wh[4], xh1[0], a, false);
          a = __builtin_amdgcn_fdot2(wh[5], xh1[1], a, false);
          a = __builtin_amdgcn_fdot2(wh[6], xh1[2], a, false);
          a = __builtin_amdgcn_fdot2(wh[7], xh1[3], a, false);
          acc[m] = a;
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    if (GUARD && m >= M) continue;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc[m] += __shfl_xor(acc[m], off);
  }
  if (lane == 0) {
    const float sc = __half2float(scale[n]);
    const float b = bias ? __half2float(bias[n]) : 0.0f;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (GUARD && m >= M) continue;
      y[static_cast<size_t>(m) * N + n] = __float2half(acc[m] * sc + b);
    }
  }
}

template <int WAVES, int MT, bool GUARD>
__device__ __forceinline__ void gemv_f16_impl(const half* __restrict__ x,
                                              const half* __restrict__ w,
                                              const half* __restrict__ bias,
                                              half* __restrict__ y, const int N,
                                              const int K, const int M) {
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int n = blockIdx.x * WAVES + wave;
  if (n >= N) return;
  const int K8 = K / 8;
  const uint4* __restrict__ wrow =
      reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K);
  const uint4* __restrict__ xr = reinterpret_cast<const uint4*>(x);
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
  for (int i = lane; i < K8; i += 32 * 4) {
    uint4 wq[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int idx = i + 32 * u;
      wq[u] = (idx < K8) ? wrow[idx] : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int idx = i + 32 * u;
      if (idx < K8) {
        const half2* wh = reinterpret_cast<const half2*>(&wq[u]);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (GUARD && m >= M) continue;
          const uint4 xq = xr[static_cast<size_t>(m) * K8 + idx];
          const half2* xh = reinterpret_cast<const half2*>(&xq);
          float a = acc[m];
          a = __builtin_amdgcn_fdot2(wh[0], xh[0], a, false);
          a = __builtin_amdgcn_fdot2(wh[1], xh[1], a, false);
          a = __builtin_amdgcn_fdot2(wh[2], xh[2], a, false);
          a = __builtin_amdgcn_fdot2(wh[3], xh[3], a, false);
          acc[m] = a;
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc[m] += __shfl_xor(acc[m], off);
  }
  if (lane == 0) {
    const float b = bias ? __half2float(bias[n]) : 0.0f;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (GUARD && m >= M) continue;
      y[static_cast<size_t>(m) * N + n] = __float2half(acc[m] + b);
    }
  }
}

}  // namespace

#define DEF_GEMV_I8(WAVES, MT, GUARD, SUFFIX)                                \
  extern "C" __global__ __launch_bounds__((WAVES) * 32) void                 \
      gemv_i8_w##WAVES##_m##MT##SUFFIX(                                      \
          const half* __restrict__ x, const int8_t* __restrict__ w,          \
          const half* __restrict__ scale, const half* __restrict__ bias,     \
          half* __restrict__ y, int N, int K, int M) {                       \
    gemv_i8_impl<WAVES, MT, GUARD>(x, w, scale, bias, y, N, K, M);           \
  }

#define DEF_GEMV_I8_ALL_WAVES(MT, GUARD, SUFFIX) \
  DEF_GEMV_I8(1, MT, GUARD, SUFFIX)              \
  DEF_GEMV_I8(2, MT, GUARD, SUFFIX)              \
  DEF_GEMV_I8(4, MT, GUARD, SUFFIX)              \
  DEF_GEMV_I8(8, MT, GUARD, SUFFIX)

DEF_GEMV_I8_ALL_WAVES(1, false, )
DEF_GEMV_I8_ALL_WAVES(2, false, )
DEF_GEMV_I8_ALL_WAVES(3, false, )
DEF_GEMV_I8_ALL_WAVES(4, false, )
DEF_GEMV_I8_ALL_WAVES(5, false, )
DEF_GEMV_I8_ALL_WAVES(6, false, )
DEF_GEMV_I8_ALL_WAVES(7, false, )
DEF_GEMV_I8_ALL_WAVES(8, false, )
DEF_GEMV_I8_ALL_WAVES(12, true, _g)
DEF_GEMV_I8_ALL_WAVES(16, true, _g)
DEF_GEMV_I8_ALL_WAVES(24, true, _g)
DEF_GEMV_I8_ALL_WAVES(32, true, _g)

#define DEF_GEMV_F16(WAVES, MT, GUARD, SUFFIX)                              \
  extern "C" __global__ __launch_bounds__((WAVES) * 32) void                \
      gemv_f16_w##WAVES##_m##MT##SUFFIX(                                    \
          const half* __restrict__ x, const half* __restrict__ w,           \
          const half* __restrict__ bias, half* __restrict__ y, int N,       \
          int K, int M) {                                                   \
    gemv_f16_impl<WAVES, MT, GUARD>(x, w, bias, y, N, K, M);                \
  }

#define DEF_GEMV_F16_ALL_WAVES(MT, GUARD, SUFFIX) \
  DEF_GEMV_F16(1, MT, GUARD, SUFFIX)              \
  DEF_GEMV_F16(2, MT, GUARD, SUFFIX)              \
  DEF_GEMV_F16(4, MT, GUARD, SUFFIX)              \
  DEF_GEMV_F16(8, MT, GUARD, SUFFIX)

DEF_GEMV_F16_ALL_WAVES(1, false, )
DEF_GEMV_F16_ALL_WAVES(2, false, )
DEF_GEMV_F16_ALL_WAVES(3, false, )
DEF_GEMV_F16_ALL_WAVES(4, false, )
DEF_GEMV_F16_ALL_WAVES(5, false, )
DEF_GEMV_F16_ALL_WAVES(6, false, )
DEF_GEMV_F16_ALL_WAVES(7, false, )
DEF_GEMV_F16_ALL_WAVES(8, false, )
DEF_GEMV_F16(8, 16, true, _g)
DEF_GEMV_F16(8, 24, true, _g)
DEF_GEMV_F16(8, 32, true, _g)
