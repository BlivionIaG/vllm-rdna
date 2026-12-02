// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Torch-free standalone HIP kernels for RDNA2 (gfx1030):
//   - rms_norm_b{128,256,512,1024}
//   - gemma_rms_norm_b{128,256,512,1024}
//   - fused_add_rms_norm_b{128,256,512,1024}
//   - gated_rms_norm_b{128,256,512,1024}
//   - mrope_forward_rdna2_direct
// Mirrors csrc/rocm/layernorm.cu and csrc/rocm/mrope_rdna2.cu.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int kQBatch = 4;
constexpr int kKVBatch = 2;

template <int BLOCK_DIM>
__device__ __forceinline__ float block_reduce_sum(float local) {
  static_assert(BLOCK_DIM % WARP_SIZE == 0,
                "BLOCK_DIM must be a multiple of warp size");
  constexpr int NUM_WARPS = BLOCK_DIM / WARP_SIZE;

#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    local += __shfl_xor(local, offset);
  }

  __shared__ float s_partial[NUM_WARPS];
  const int lane = threadIdx.x & (WARP_SIZE - 1);
  const int wid = threadIdx.x / WARP_SIZE;
  if (lane == 0) s_partial[wid] = local;
  __syncthreads();

  if (wid == 0) {
    float v = (threadIdx.x < NUM_WARPS) ? s_partial[threadIdx.x] : 0.0f;
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
      v += __shfl_xor(v, offset);
    }
    if (threadIdx.x == 0) s_partial[0] = v;
  }
  __syncthreads();
  return s_partial[0];
}

template <int BLOCK_DIM, bool kGemma>
__device__ __forceinline__ void rms_norm_impl(const __half* __restrict__ input,
                                              const __half* __restrict__ weight,
                                              __half* __restrict__ output,
                                              int N, long in_stride,
                                              float epsilon) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;

  const __half* x_row = input + static_cast<size_t>(row) * in_stride;
  __half* y_row = output + static_cast<size_t>(row) * N;

  float ssq = 0.0f;
  for (int i = tid; i < N; i += BLOCK_DIM) {
    const float v = __half2float(x_row[i]);
    ssq += v * v;
  }
  ssq = block_reduce_sum<BLOCK_DIM>(ssq);
  const float rstd = rsqrtf(ssq / static_cast<float>(N) + epsilon);

  for (int i = tid; i < N; i += BLOCK_DIM) {
    const float v = __half2float(x_row[i]);
    float w = __half2float(weight[i]);
    if constexpr (kGemma) w = __half2float(__float2half(w + 1.0f));
    y_row[i] = __float2half(v * rstd * w);
  }
}

template <int BLOCK_DIM>
__device__ __forceinline__ void fused_add_rms_norm_impl(
    const __half* __restrict__ input, __half* __restrict__ residual,
    const __half* __restrict__ weight, __half* __restrict__ output, int N,
    float epsilon) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;

  const __half* x_row = input + static_cast<size_t>(row) * N;
  __half* r_row = residual + static_cast<size_t>(row) * N;
  __half* y_row = output + static_cast<size_t>(row) * N;

  float ssq = 0.0f;
  for (int i = tid; i < N; i += BLOCK_DIM) {
    const float v = __half2float(x_row[i]);
    const float r = __half2float(r_row[i]);
    const float s = v + r;
    r_row[i] = __float2half(s);
    ssq += s * s;
  }
  ssq = block_reduce_sum<BLOCK_DIM>(ssq);
  const float rstd = rsqrtf(ssq / static_cast<float>(N) + epsilon);

  for (int i = tid; i < N; i += BLOCK_DIM) {
    const float v = __half2float(r_row[i]);
    const float w = __half2float(weight[i]);
    y_row[i] = __float2half(v * rstd * w);
  }
}

template <int BLOCK_DIM>
__device__ __forceinline__ void gated_rms_norm_impl(
    const __half* __restrict__ input, const __half* __restrict__ z,
    const __half* __restrict__ weight, __half* __restrict__ output, int N,
    float epsilon, int act_is_sigmoid, long z_tok_stride, int heads) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;

  const __half* x_row = input + static_cast<size_t>(row) * N;
  const __half* z_row =
      z + static_cast<size_t>(row / heads) * z_tok_stride +
      static_cast<size_t>(row % heads) * N;
  __half* y_row = output + static_cast<size_t>(row) * N;

  float ssq = 0.0f;
  for (int i = tid; i < N; i += BLOCK_DIM) {
    const float v = __half2float(x_row[i]);
    ssq += v * v;
  }
  ssq = block_reduce_sum<BLOCK_DIM>(ssq);
  const float rstd = rsqrtf(ssq / static_cast<float>(N) + epsilon);

  for (int i = tid; i < N; i += BLOCK_DIM) {
    const float v = __half2float(x_row[i]);
    const float w = __half2float(weight[i]);
    const float zv = __half2float(z_row[i]);
    const float sig = 1.0f / (1.0f + expf(-zv));
    const float gate = act_is_sigmoid ? sig : zv * sig;
    y_row[i] = __float2half(v * rstd * w * gate);
  }
}

template <int B>
__device__ __forceinline__ void rotate_pair_heads(__half* __restrict__ p,
                                                  int col, int pair, int hd,
                                                  int nh, float c, float s) {
  int h = 0;
  for (; h + B <= nh; h += B) {
    float a[B], b[B];
#pragma unroll
    for (int u = 0; u < B; ++u) {
      a[u] = __half2float(p[static_cast<long>(h + u) * hd + col]);
      b[u] = __half2float(p[static_cast<long>(h + u) * hd + col + pair]);
    }
#pragma unroll
    for (int u = 0; u < B; ++u) {
      p[static_cast<long>(h + u) * hd + col] = __float2half(a[u] * c - b[u] * s);
      p[static_cast<long>(h + u) * hd + col + pair] =
          __float2half(b[u] * c + a[u] * s);
    }
  }
  for (; h < nh; ++h) {
    const float a = __half2float(p[static_cast<long>(h) * hd + col]);
    const float b = __half2float(p[static_cast<long>(h) * hd + col + pair]);
    p[static_cast<long>(h) * hd + col] = __float2half(a * c - b * s);
    p[static_cast<long>(h) * hd + col + pair] = __float2half(b * c + a * s);
  }
}

}  // namespace

#define DEF_NORMS(BD)                                                          \
  extern "C" __global__ __launch_bounds__(BD) void rms_norm_b##BD(             \
      const __half* __restrict__ input, const __half* __restrict__ weight,     \
      __half* __restrict__ output, int N, long in_stride, float epsilon) {     \
    rms_norm_impl<BD, false>(input, weight, output, N, in_stride, epsilon);    \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(BD) void gemma_rms_norm_b##BD(       \
      const __half* __restrict__ input, const __half* __restrict__ weight,     \
      __half* __restrict__ output, int N, long in_stride, float epsilon) {     \
    rms_norm_impl<BD, true>(input, weight, output, N, in_stride, epsilon);     \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(BD) void fused_add_rms_norm_b##BD(   \
      const __half* __restrict__ input, __half* __restrict__ residual,         \
      const __half* __restrict__ weight, __half* __restrict__ output, int N,   \
      float epsilon) {                                                         \
    fused_add_rms_norm_impl<BD>(input, residual, weight, output, N, epsilon);  \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(BD) void gated_rms_norm_b##BD(       \
      const __half* __restrict__ input, const __half* __restrict__ z,          \
      const __half* __restrict__ weight, __half* __restrict__ output, int N,   \
      float epsilon, int act_is_sigmoid, long z_tok_stride, int heads) {       \
    gated_rms_norm_impl<BD>(input, z, weight, output, N, epsilon,              \
                            act_is_sigmoid, z_tok_stride, heads);              \
  }

DEF_NORMS(128)
DEF_NORMS(256)
DEF_NORMS(512)
DEF_NORMS(1024)

extern "C" __global__ void mrope_forward_rdna2_direct(
    __half* __restrict__ q, __half* __restrict__ k,
    const __half* __restrict__ cos, const __half* __restrict__ sin,
    int num_tokens, int n_qh, int n_kh, int hd, int rd, int sec_t, int sec_h,
    int sec_w, int is_interleaved, int is_neox_style) {
  const int pid = blockIdx.x;
  if (pid >= num_tokens) return;
  const int half_rd = rd >> 1;

  __half* q_ptr = q + static_cast<long>(pid) * n_qh * hd;
  __half* k_ptr = k + static_cast<long>(pid) * n_kh * hd;

  const __half* t_cos = cos + static_cast<long>(pid) * half_rd;
  const __half* h_cos = t_cos + static_cast<long>(num_tokens) * half_rd;
  const __half* w_cos = h_cos + static_cast<long>(num_tokens) * half_rd;
  const __half* t_sin = sin + static_cast<long>(pid) * half_rd;
  const __half* h_sin = t_sin + static_cast<long>(num_tokens) * half_rd;
  const __half* w_sin = h_sin + static_cast<long>(num_tokens) * half_rd;

  const int t_end = sec_t;
  const int h_end = t_end + sec_h;

  for (int i = threadIdx.x; i < half_rd; i += blockDim.x) {
    bool h_mask = false;
    bool w_mask = false;
    if (is_interleaved) {
      h_mask = (i % 3 == 1) && (i <= 3 * sec_h);
      w_mask = (i % 3 == 2) && (i <= 3 * sec_w);
    } else {
      h_mask = (t_end <= i) && (i < h_end);
      w_mask = (h_end <= i) && (i < half_rd);
    }
    const bool t_mask = !(h_mask || w_mask);
    const float c = (t_mask ? __half2float(t_cos[i]) : 0.0f) +
                    (h_mask ? __half2float(h_cos[i]) : 0.0f) +
                    (w_mask ? __half2float(w_cos[i]) : 0.0f);
    const float s = (t_mask ? __half2float(t_sin[i]) : 0.0f) +
                    (h_mask ? __half2float(h_sin[i]) : 0.0f) +
                    (w_mask ? __half2float(w_sin[i]) : 0.0f);

    if (is_neox_style) {
      rotate_pair_heads<kQBatch>(q_ptr, i, half_rd, hd, n_qh, c, s);
      rotate_pair_heads<kKVBatch>(k_ptr, i, half_rd, hd, n_kh, c, s);
    } else {
      rotate_pair_heads<kQBatch>(q_ptr, 2 * i, 1, hd, n_qh, c, s);
      rotate_pair_heads<kKVBatch>(k_ptr, 2 * i, 1, hd, n_kh, c, s);
    }
  }
}
