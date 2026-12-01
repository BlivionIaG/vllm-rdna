// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Torch-free standalone HIP kernels for W8A8 INT8 prefill GEMM on gfx1030.
// Compiled offline into .s -> asm-opt -> .hsaco with zero libtorch dependency.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

template <int BM_, int BN_, int BK_, int TM_, int TN_, int RAST_>
struct DesignI8 {
  static constexpr int BM = BM_, BN = BN_, BK = BK_, TM = TM_, TN = TN_;
  static constexpr int RAST = RAST_;
  static constexpr int NBUF = 2;
  static constexpr int LW = 8;
  static constexpr int ND = 2;
  static constexpr int KS = 8;
  static constexpr int CH = 16;
  static constexpr int CPR = BK / CH;
  static constexpr int TX = BN / TN, TY = BM / TM, T = TX * TY;
  static constexpr int A_CHUNKS = BM * CPR, B_CHUNKS = BN * CPR;
  static constexpr int A_PER_T = (A_CHUNKS + T - 1) / T;
  static constexpr int B_PER_T = (B_CHUNKS + T - 1) / T;
  static constexpr int A_LDS = BM * BK, B_LDS = BN * BK;
  static constexpr int STAGE = A_LDS + B_LDS;
  static constexpr int SRP = CPR <= 8 ? 8 / CPR : 1;
  static constexpr int LDS_BYTES = NBUF * STAGE;
};

using D1_I8 = DesignI8<128, 128, 64, 8, 16, 8>;
using D6_I8 = DesignI8<64, 128, 64, 8, 8, 0>;
using D7_I8 = DesignI8<64, 64, 64, 8, 8, 4>;

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using u32x2 = unsigned int __attribute__((ext_vector_type(2)));

__device__ __forceinline__ int32_t sdot4u(uint32_t a, uint32_t b, int32_t c) {
  return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), c,
                                false);
}

template <class P>
__device__ __forceinline__ void gemm_w8a8_i8_impl(
    const char* __restrict__ A, const char* __restrict__ W,
    const float* __restrict__ a_scale, const float* __restrict__ a_base,
    const int32_t* __restrict__ w_colsum, const _Float16* __restrict__ w_scale,
    const _Float16* __restrict__ bias, _Float16* __restrict__ Cout, int M,
    int N, int K) {
  using Chunk = u32x4;
  using Frag = u32x2;
  constexpr int BM = P::BM, BN = P::BN, BK = P::BK, TM = P::TM, TN = P::TN;
  constexpr int TX = P::TX, TY = P::TY, T = P::T, CH = P::CH, CPR = P::CPR;
  constexpr int A_PER_T = P::A_PER_T, B_PER_T = P::B_PER_T;

  __shared__ __attribute__((aligned(16))) char lds[P::LDS_BYTES];

  const int tid = threadIdx.x;
  const int tx = tid % TX, ty = tid / TX;
  const int swa = (ty / P::SRP) & (CPR - 1);
  const int swb = (tx / P::SRP) & (CPR - 1);

  auto store_off = [](int r, int kcc) {
    return r * BK + ((kcc ^ ((r / P::SRP) & (CPR - 1))) << 4);
  };
  auto frag_off = [](int kk, int sw) {
    return (((kk >> 4) ^ sw) << 4) + (kk & 15);
  };

  const int ntm = (M + BM - 1) / BM, ntn = (N + BN - 1) / BN;
  int tm, tn;
  const int bid = blockIdx.x;
  if constexpr (P::RAST == 0) {
    tn = bid % ntn;
    tm = bid / ntn;
  } else {
    constexpr int GM = P::RAST;
    const int per_group = GM * ntn;
    const int group = bid / per_group;
    const int first_m = group * GM;
    const int gsz = min(ntm - first_m, GM);
    tm = first_m + (bid % per_group) % gsz;
    tn = (bid % per_group) / gsz;
  }
  const int m0 = tm * BM, n0 = tn * BN;
  const int nk = K / BK;

  const int w0 = __builtin_amdgcn_readfirstlane(tid) & ~31;
  const bool wave_live =
      (m0 + w0 / TX < M) && (n0 + (TX >= 32 ? w0 % TX : 0) < N);

  uint32_t aoff[A_PER_T], boff[B_PER_T];
#pragma unroll
  for (int v = 0; v < A_PER_T; ++v) {
    const int c = tid + v * T;
    const int row = min(c / CPR, BM - 1);
    const int kc = (c % CPR) * CH;
    const int grow = min(m0 + row, M - 1);
    aoff[v] = static_cast<uint32_t>(grow * K + kc);
  }
#pragma unroll
  for (int v = 0; v < B_PER_T; ++v) {
    const int c = tid + v * T;
    const int row = min(c / CPR, BN - 1);
    const int kc = (c % CPR) * CH;
    const int grow = min(n0 + row, N - 1);
    boff[v] = static_cast<uint32_t>(grow * K + kc);
  }

  Chunk ra[A_PER_T], rb[B_PER_T];
  const __amdgpu_buffer_rsrc_t rsa = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<char*>(A), static_cast<short>(0),
      static_cast<int>(static_cast<uint32_t>(M) * static_cast<uint32_t>(K)),
      0x31014000);
  const __amdgpu_buffer_rsrc_t rsw = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<char*>(W), static_cast<short>(0),
      static_cast<int>(static_cast<uint32_t>(N) * static_cast<uint32_t>(K)),
      0x31014000);

  auto gload = [&](int kt) {
    const uint32_t kb = static_cast<uint32_t>(kt * BK);
#pragma unroll
    for (int v = 0; v < A_PER_T; ++v)
      if (A_PER_T * T == P::A_CHUNKS || tid + v * T < P::A_CHUNKS)
        ra[v] = __builtin_amdgcn_raw_buffer_load_b128(rsa, aoff[v], kb, 0);
#pragma unroll
    for (int v = 0; v < B_PER_T; ++v)
      if (B_PER_T * T == P::B_CHUNKS || tid + v * T < P::B_CHUNKS)
        rb[v] = __builtin_amdgcn_raw_buffer_load_b128(rsw, boff[v], kb, 0);
  };

  auto lstore = [&](int buf) {
    char* as = lds + buf * P::STAGE;
    char* bs = as + P::A_LDS;
#pragma unroll
    for (int v = 0; v < A_PER_T; ++v) {
      const int c = tid + v * T;
      if (A_PER_T * T == P::A_CHUNKS || c < P::A_CHUNKS)
        *reinterpret_cast<Chunk*>(as + store_off(c / CPR, c % CPR)) = ra[v];
    }
#pragma unroll
    for (int v = 0; v < B_PER_T; ++v) {
      const int c = tid + v * T;
      if (B_PER_T * T == P::B_CHUNKS || c < P::B_CHUNKS) {
        const Chunk q = rb[v];
        *reinterpret_cast<Chunk*>(bs + store_off(c / CPR, c % CPR)) =
            Chunk{q.y, q.x, q.w, q.z};
      }
    }
  };

  int32_t acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0;

  auto compute = [&](int buf) {
    if (!wave_live) return;
    const char* as = lds + buf * P::STAGE;
    const char* bs = as + P::A_LDS;
#pragma unroll 1
    for (int kk = 0; kk < BK; kk += P::KS) {
      Frag af[TM], bf[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
        af[i] = *reinterpret_cast<const Frag*>(as + (ty + TY * i) * BK +
                                               frag_off(kk, swa));
#pragma unroll
      for (int j = 0; j < TN; ++j)
        bf[j] = *reinterpret_cast<const Frag*>(bs + (tx + TX * j) * BK +
                                               frag_off(kk, swb));
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = sdot4u(af[i][0], bf[j][1], acc[i][j]);
          acc[i][j] = sdot4u(af[i][1], bf[j][0], acc[i][j]);
        }
    }
  };

  gload(0);
  lstore(0);
  __syncthreads();
  int buf = 0;
  for (int kt = 1; kt < nk; ++kt) {
    gload(kt);
    compute(buf);
    buf ^= 1;
    lstore(buf);
    __syncthreads();
  }
  compute(buf);

  if (!wave_live) return;
  float asc[TM], ab[TM], wsc[TN], bi[TN], cs[TN];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + TY * i;
    asc[i] = (row < M) ? a_scale[row] : 0.0f;
    ab[i] = (row < M && a_base) ? a_base[row] : 0.0f;
  }
#pragma unroll
  for (int j = 0; j < TN; ++j) {
    const int col = n0 + tx + TX * j;
    wsc[j] = (col < N) ? static_cast<float>(w_scale[col]) : 0.0f;
    bi[j] = (bias && col < N) ? static_cast<float>(bias[col]) : 0.0f;
    cs[j] = (w_colsum && col < N) ? static_cast<float>(w_colsum[col]) : 0.0f;
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + TY * i;
    if (row >= M) continue;
    _Float16* out_r = Cout + (int64_t)row * N;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = n0 + tx + TX * j;
      if (col < N) {
        float val = static_cast<float>(acc[i][j]) * asc[i] + ab[i] * cs[j];
        val = val * wsc[j] + bi[j];
        out_r[col] = static_cast<_Float16>(val);
      }
    }
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256)
    w8a8_act_quant_per_token_direct(const _Float16* __restrict__ x,
                                    int8_t* __restrict__ a_i8,
                                    float* __restrict__ a_scale,
                                    float* __restrict__ a_base,
                                    const float* __restrict__ chan_shift,
                                    int M, int K, int asym) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int nvec = K >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
  uint2* out_row = reinterpret_cast<uint2*>(a_i8 + (int64_t)m * K);

  float local_lo = 1e30f;
  float local_hi = -1e30f;
  auto scan = [&](const uint4& v, int kc) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(h2[j]);
      float x0 = f.x, x1 = f.y;
      if (chan_shift) {
        x0 -= chan_shift[kc + 2 * j];
        x1 -= chan_shift[kc + 2 * j + 1];
      }
      local_lo = fminf(local_lo, fminf(x0, x1));
      local_hi = fmaxf(local_hi, fmaxf(x0, x1));
    }
  };
  uint4 reg_v[2];
  const bool single_pass = (nvec <= 512);
  if (single_pass) {
    if (tid < nvec) {
      reg_v[0] = x_row[tid];
      scan(reg_v[0], tid << 3);
    }
    if (tid + 256 < nvec) {
      reg_v[1] = x_row[tid + 256];
      scan(reg_v[1], (tid + 256) << 3);
    }
  } else {
    for (int i = tid; i < nvec; i += 256) {
      uint4 v = x_row[i];
      scan(v, i << 3);
    }
  }

  const int lane = tid & 31;
  const int wave = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_lo = fminf(local_lo, __shfl_xor(local_lo, off, 32));
    local_hi = fmaxf(local_hi, __shfl_xor(local_hi, off, 32));
  }

  __shared__ float smin[8];
  __shared__ float smax[8];
  if (lane == 0) {
    smin[wave] = local_lo;
    smax[wave] = local_hi;
  }
  __syncthreads();

  float row_lo = (tid < 8) ? smin[tid] : 1e30f;
  float row_hi = (tid < 8) ? smax[tid] : -1e30f;
  if (wave == 0) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      row_lo = fminf(row_lo, __shfl_xor(row_lo, off, 32));
      row_hi = fmaxf(row_hi, __shfl_xor(row_hi, off, 32));
    }
    if (lane == 0) {
      smin[0] = row_lo;
      smax[0] = row_hi;
    }
  }
  __syncthreads();

  row_lo = smin[0];
  row_hi = smax[0];
  float scale, inv_scale, shift, base;
  if (asym) {
    const float range = row_hi - row_lo;
    scale = (range > 0.0f) ? (range * (1.0f / 255.0f)) : 0.0f;
    inv_scale = (range > 0.0f) ? (255.0f / range) : 0.0f;
    shift = -row_lo * inv_scale - 128.0f;
    base = scale * 128.0f + row_lo;
  } else {
    const float amax = fmaxf(row_hi, -row_lo);
    scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    shift = 0.0f;
    base = 0.0f;
  }
  if (tid == 0) {
    a_scale[m] = scale;
    a_base[m] = base;
  }

  auto quant_store = [&](int idx, const uint4& v) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    uint32_t p[2] = {0u, 0u};
    const int kc = idx << 3;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(h2[j]);
      float x0 = f.x, x1 = f.y;
      if (chan_shift) {
        x0 -= chan_shift[kc + 2 * j];
        x1 -= chan_shift[kc + 2 * j + 1];
      }
      uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(
          max(-128, min(127, __float2int_rn(x0 * inv_scale + shift)))));
      uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(
          max(-128, min(127, __float2int_rn(x1 * inv_scale + shift)))));
      p[j >> 1] |= (q0 | (q1 << 8)) << ((j & 1) * 16);
    }
    out_row[idx] = make_uint2(p[0], p[1]);
  };

  if (single_pass) {
    if (tid < nvec) quant_store(tid, reg_v[0]);
    if (tid + 256 < nvec) quant_store(tid + 256, reg_v[1]);
  } else {
    for (int i = tid; i < nvec; i += 256) {
      quant_store(i, x_row[i]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(D1_I8::T)
    gemm_w8a8_i8_d1(const char* __restrict__ A, const char* __restrict__ W,
                    const float* __restrict__ a_scale,
                    const float* __restrict__ a_base,
                    const int32_t* __restrict__ w_colsum,
                    const _Float16* __restrict__ w_scale,
                    const _Float16* __restrict__ bias,
                    _Float16* __restrict__ Cout, int M, int N, int K) {
  gemm_w8a8_i8_impl<D1_I8>(A, W, a_scale, a_base, w_colsum, w_scale, bias, Cout,
                           M, N, K);
}

extern "C" __global__ void __launch_bounds__(D6_I8::T)
    gemm_w8a8_i8_d6(const char* __restrict__ A, const char* __restrict__ W,
                    const float* __restrict__ a_scale,
                    const float* __restrict__ a_base,
                    const int32_t* __restrict__ w_colsum,
                    const _Float16* __restrict__ w_scale,
                    const _Float16* __restrict__ bias,
                    _Float16* __restrict__ Cout, int M, int N, int K) {
  gemm_w8a8_i8_impl<D6_I8>(A, W, a_scale, a_base, w_colsum, w_scale, bias, Cout,
                           M, N, K);
}

extern "C" __global__ void __launch_bounds__(D7_I8::T)
    gemm_w8a8_i8_d7(const char* __restrict__ A, const char* __restrict__ W,
                    const float* __restrict__ a_scale,
                    const float* __restrict__ a_base,
                    const int32_t* __restrict__ w_colsum,
                    const _Float16* __restrict__ w_scale,
                    const _Float16* __restrict__ bias,
                    _Float16* __restrict__ Cout, int M, int N, int K) {
  gemm_w8a8_i8_impl<D7_I8>(A, W, a_scale, a_base, w_colsum, w_scale, bias, Cout,
                           M, N, K);
}
