// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Torch-free standalone HIP kernels for RDNA2 (gfx1030) MoE W4A8 v2:
//   - w4a8_act_quant_g_direct (or reuses w4a8_act_quant_pergroup_direct)
//   - moe_w4a8_bm{4,8}_g{32,64,128}_direct
// Mirrors csrc/rocm/moe_w4a8_rdna2.cu (moe_w4a8_gemm_kernel_v2) with pure
// extern "C" ABI (all int flags, zero bool/torch dependencies).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

typedef _Float16 f16_t;
typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));
typedef _Float16 f16x4_t __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2_t __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));

constexpr uint32_t kLoMask = 0x0F0F0F0Fu;
constexpr int kNPerThread = 4;
constexpr int kKStep = 32;
constexpr int kDW = kKStep / 8;
constexpr int kMTile = 8;
constexpr int kChunkBytes = kMTile * 8;
constexpr int kAPerm[8] = {0, 4, 1, 5, 2, 6, 3, 7};
constexpr int kQuantThreads = 256;

__device__ __forceinline__ int32_t sdot4(uint32_t a, uint32_t b, int32_t acc) {
  return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), acc,
                                false);
}

__device__ __forceinline__ int32_t as_i24(int32_t x) {
  return static_cast<int32_t>(static_cast<uint32_t>(x) << 8) >> 8;
}

__device__ __forceinline__ void load_w4(const uint32_t* p, uint32_t (&w)[4]) {
  const u32x4_t v = *reinterpret_cast<const u32x4_t*>(p);
  w[0] = v.x;
  w[1] = v.y;
  w[2] = v.z;
  w[3] = v.w;
}

__device__ __forceinline__ void load_group4(const uint32_t* __restrict__ qzeros,
                                            const f16_t* __restrict__ scales,
                                            int g, int n, int size_n,
                                            int zero_offset, int16_t (&nz)[4],
                                            float (&s)[4]) {
  const uint32_t zw =
      qzeros[static_cast<size_t>(g) * (size_n / 8) + n / 8] >> ((n & 7) * 4);
  const f16_t* srow = scales + static_cast<size_t>(g) * size_n + n;
  const f16x4_t v = *reinterpret_cast<const f16x4_t*>(srow);
  const f16_t sh[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    nz[c] = static_cast<int16_t>(
        -static_cast<int32_t>(((zw >> (4 * c)) & 0xFu) + zero_offset));
    s[c] = static_cast<float>(sh[c]);
  }
}

__device__ __forceinline__ void moe_store_row4(const float (&vals)[4],
                                               f16_t* __restrict__ out) {
  union {
    half2 h2[2];
    unsigned long long u;
  } pk;
  pk.h2[0] = __halves2half2(__float2half_rn(vals[0]), __float2half_rn(vals[1]));
  pk.h2[1] = __halves2half2(__float2half_rn(vals[2]), __float2half_rn(vals[3]));
  *reinterpret_cast<unsigned long long*>(out) = pk.u;
}

template <int R>
__device__ __forceinline__ void moe_accum_rows4(const float (&vals)[R][4],
                                                f16_t* const (&out)[R],
                                                const bool (&live)[R]) {
  union Pk {
    half2 h2[2];
    unsigned long long u;
  };
  unsigned long long* addr[R];
  unsigned long long old[R];
  unsigned long long prev[R];
  Pk add[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    addr[r] = reinterpret_cast<unsigned long long*>(out[r]);
    add[r].h2[0] =
        __halves2half2(__float2half_rn(vals[r][0]), __float2half_rn(vals[r][1]));
    add[r].h2[1] =
        __halves2half2(__float2half_rn(vals[r][2]), __float2half_rn(vals[r][3]));
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (live[r]) old[r] = *addr[r];
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (live[r]) {
      Pk cur, sum;
      cur.u = old[r];
      sum.h2[0] = __hadd2(cur.h2[0], add[r].h2[0]);
      sum.h2[1] = __hadd2(cur.h2[1], add[r].h2[1]);
      prev[r] = atomicCAS(addr[r], old[r], sum.u);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (live[r]) {
      while (prev[r] != old[r]) {
        old[r] = prev[r];
        Pk cur, sum;
        cur.u = old[r];
        sum.h2[0] = __hadd2(cur.h2[0], add[r].h2[0]);
        sum.h2[1] = __hadd2(cur.h2[1], add[r].h2[1]);
        prev[r] = atomicCAS(addr[r], old[r], sum.u);
      }
    }
  }
}

__device__ __forceinline__ float chunk_absmax(const f16_t* p, float amax) {
  const u32x4_t raw = *reinterpret_cast<const u32x4_t*>(p);
  const f16x2_t* h = reinterpret_cast<const f16x2_t*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    amax = __builtin_fmaxf(amax, __builtin_fabsf(static_cast<float>(h[i].x)));
    amax = __builtin_fmaxf(amax, __builtin_fabsf(static_cast<float>(h[i].y)));
  }
  return amax;
}

template <int BLOCK_M, int GROUP>
__device__ __forceinline__ void moe_w4a8_v2_impl(
    const int8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum, const uint32_t* __restrict__ b_q_weight,
    const uint32_t* __restrict__ b_qzeros, const f16_t* __restrict__ b_scales,
    f16_t* __restrict__ c, const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded, int size_m, int size_n,
    int size_k, int top_k, int zero_offset, int mul_topk_weight,
    int output_topk, int k_block, int n_tile) {
  constexpr int NPT = kNPerThread;
  constexpr int DW = kDW;
  constexpr int STEPS_PER_GROUP = GROUP / kKStep;
  static_assert(GROUP == 32 || GROUP == 64 || GROUP == 128, "supported group");
  static_assert(GROUP % kKStep == 0, "a K step never straddles a group");

  extern __shared__ __attribute__((aligned(16))) int8_t lds_a[];

  const int t = threadIdx.x;
  const int token_block = blockIdx.x;
  const int n = blockIdx.y * n_tile + t * NPT;
  const int offset_k = blockIdx.z * k_block;
  const int end_k = min(offset_k + k_block, size_k);
  const int groups_in_block = (end_k - offset_k) / GROUP;
  const int g_begin = offset_k / GROUP;

  if (token_block * BLOCK_M >= num_tokens_post_padded[0]) return;
  const int expert_id = expert_ids[token_block];
  if (expert_id == -1) return;

  const int groups = size_k / GROUP;
  const uint32_t* expert_weights =
      b_q_weight + static_cast<int64_t>(expert_id) * ((size_k / 8) * size_n);
  const f16_t* expert_scales =
      b_scales + static_cast<int64_t>(expert_id) * (groups * size_n);
  const uint32_t* expert_qzeros =
      b_qzeros + static_cast<int64_t>(expert_id) * (groups * (size_n / 8));

  const int offset_m_base = token_block * BLOCK_M;
  const int chunk0 = offset_k / 8;
  const int chunks = k_block / 8;
  const int valid_chunks = (end_k - offset_k) / 8;
  __shared__ int sh_s_off[BLOCK_M];
  __shared__ int sh_src[BLOCK_M];
  if (t < BLOCK_M) {
    const int token_id = sorted_token_ids[offset_m_base + t];
    const int token_row = token_id / top_k;
    const int tr = token_row < size_m ? (token_row >> 3) : 0;
    const int mr = token_row < size_m ? (token_row & 7) : 0;
    sh_s_off[t] = tr * groups * kMTile + mr;
    sh_src[t] = tr * (size_k / 8) * kChunkBytes + mr * 8;
  }
  __syncthreads();
  const uint8_t* a_bytes = reinterpret_cast<const uint8_t*>(a);
  for (int idx = t; idx < BLOCK_M * chunks; idx += n_tile / NPT) {
    const int m = idx % BLOCK_M;
    const int cc = idx / BLOCK_M;
    u32x2_t v = {0u, 0u};
    if (cc < valid_chunks) {
      v = *reinterpret_cast<const u32x2_t*>(
          a_bytes + sh_src[m] + static_cast<size_t>(chunk0 + cc) * kChunkBytes);
    }
    *reinterpret_cast<u32x2_t*>(lds_a + idx * 8) = v;
  }
  __syncthreads();

  if (n >= size_n) return;

  float cf[BLOCK_M][NPT];
#pragma unroll
  for (int m = 0; m < BLOCK_M; ++m)
#pragma unroll
    for (int cc = 0; cc < NPT; ++cc) cf[m][cc] = 0.0f;

  int16_t nz[NPT];
  float s[NPT];
  load_group4(expert_qzeros, expert_scales, g_begin, n, size_n, zero_offset, nz,
              s);

  const uint32_t* wp = expert_weights + static_cast<size_t>(chunk0) * size_n + n;

  for (int gi = 0; gi < groups_in_block; ++gi) {
    const int g = g_begin + gi;
    int32_t acc[BLOCK_M][NPT];
#pragma unroll
    for (int m = 0; m < BLOCK_M; ++m) {
      const int32_t as = as_i24(a_sum[sh_s_off[m] + g * kMTile]);
#pragma unroll
      for (int cc = 0; cc < NPT; ++cc) {
        acc[m][cc] = static_cast<int32_t>(nz[cc]) * as;
      }
    }

    int16_t nz_next[NPT];
    float s_next[NPT];
    const int g_next = gi + 1 < groups_in_block ? gi + 1 : gi;
    load_group4(expert_qzeros, expert_scales, g_begin + g_next, n, size_n,
                zero_offset, nz_next, s_next);

#pragma unroll
    for (int st = 0; st < STEPS_PER_GROUP; ++st) {
      uint32_t wv[DW][NPT];
#pragma unroll
      for (int j = 0; j < DW; ++j) {
        load_w4(wp + static_cast<size_t>(j) * size_n, wv[j]);
      }
      wp += static_cast<size_t>(DW) * size_n;
      const int8_t* a_step =
          lds_a + (gi * (GROUP / 8) + st * DW) * (BLOCK_M * 8);
#pragma unroll
      for (int j = 0; j < DW; ++j) {
        uint32_t lo[NPT], hi[NPT];
#pragma unroll
        for (int cc = 0; cc < NPT; ++cc) {
          lo[cc] = wv[j][cc] & kLoMask;
          hi[cc] = (wv[j][cc] >> 4) & kLoMask;
        }
#pragma unroll
        for (int m = 0; m < BLOCK_M; ++m) {
          const u32x2_t a8 = *reinterpret_cast<const u32x2_t*>(
              a_step + (j * BLOCK_M + m) * 8);
#pragma unroll
          for (int cc = 0; cc < NPT; ++cc) {
            acc[m][cc] = sdot4(a8.x, lo[cc], acc[m][cc]);
            acc[m][cc] = sdot4(a8.y, hi[cc], acc[m][cc]);
          }
        }
      }
    }

#pragma unroll
    for (int m = 0; m < BLOCK_M; ++m) {
      const float sa = a_scale[sh_s_off[m] + g * kMTile];
#pragma unroll
      for (int cc = 0; cc < NPT; ++cc) {
        const float v = static_cast<float>(acc[m][cc]) * sa;
        cf[m][cc] = __builtin_fmaf(v, s[cc], cf[m][cc]);
      }
    }
#pragma unroll
    for (int cc = 0; cc < NPT; ++cc) {
      nz[cc] = nz_next[cc];
      s[cc] = s_next[cc];
    }
  }

  const bool direct = k_block >= size_k && output_topk == 0;
  const bool use_tw = (mul_topk_weight != 0) && topk_weights != nullptr;
  f16_t* outp[BLOCK_M];
  bool live[BLOCK_M];
  float vals[BLOCK_M][NPT];
#pragma unroll
  for (int r = 0; r < BLOCK_M; ++r) {
    const int32_t token_id = sorted_token_ids[offset_m_base + r];
    live[r] = token_id / top_k < size_m;
    const float tw = (use_tw && live[r]) ? topk_weights[token_id] : 1.0f;
#pragma unroll
    for (int cc = 0; cc < NPT; ++cc) {
      vals[r][cc] = use_tw ? cf[r][cc] * tw : cf[r][cc];
    }
    const int64_t out_row = (output_topk > 0)
                                ? static_cast<int64_t>(token_id / output_topk)
                                : static_cast<int64_t>(token_id);
    outp[r] = c + out_row * size_n + n;
  }
  if (direct) {
#pragma unroll
    for (int r = 0; r < BLOCK_M; ++r) {
      if (live[r]) moe_store_row4(vals[r], outp[r]);
    }
  } else {
    moe_accum_rows4<BLOCK_M>(vals, outp, live);
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(kQuantThreads) void w4a8_act_quant_g_direct(
    const f16_t* __restrict__ x, int64_t x_row_stride, int8_t* __restrict__ a,
    float* __restrict__ a_scale, int32_t* __restrict__ asum, int size_m,
    int size_k, int group_size) {
  const int tile = blockIdx.x;
  const int t = threadIdx.x;
  const int m = t % kMTile;
  const int row = tile * kMTile + m;
  const bool valid = row < size_m;
  const int groups = size_k / group_size;
  const int chunks_per_group = group_size / 8;
  const f16_t* xr = x + (valid ? row : 0) * x_row_stride;
  int8_t* a_tile = a + static_cast<size_t>(tile) * size_k * kMTile;
  int32_t* asum_tile = asum + static_cast<size_t>(tile) * groups * kMTile;

  for (int g = t / kMTile; g < groups; g += kQuantThreads / kMTile) {
    float gmax = 0.0f;
    if (valid) {
      for (int i = 0; i < chunks_per_group; ++i) {
        gmax = chunk_absmax(xr + 8 * (g * chunks_per_group + i), gmax);
      }
    }
    const float inv = gmax == 0.0f ? 0.0f : 127.0f / gmax;
    a_scale[(static_cast<size_t>(tile) * groups + g) * kMTile + m] =
        gmax / 127.0f;
    int32_t sum = 0;
    for (int i = 0; i < chunks_per_group; ++i) {
      const int c = g * chunks_per_group + i;
      u32x2_t packed = {0u, 0u};
      if (valid) {
        const u32x4_t raw = *reinterpret_cast<const u32x4_t*>(xr + 8 * c);
        const f16x2_t* h = reinterpret_cast<const f16x2_t*>(&raw);
        int32_t q[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float v = __builtin_rintf(static_cast<float>(h[p][e]) * inv);
            v = __builtin_fminf(__builtin_fmaxf(v, -128.0f), 127.0f);
            q[2 * p + e] = static_cast<int32_t>(v);
            sum += q[2 * p + e];
          }
        }
        packed.x = (static_cast<uint32_t>(q[kAPerm[0]]) & 0xFFu) |
                   (static_cast<uint32_t>(q[kAPerm[1]]) & 0xFFu) << 8 |
                   (static_cast<uint32_t>(q[kAPerm[2]]) & 0xFFu) << 16 |
                   (static_cast<uint32_t>(q[kAPerm[3]]) & 0xFFu) << 24;
        packed.y = (static_cast<uint32_t>(q[kAPerm[4]]) & 0xFFu) |
                   (static_cast<uint32_t>(q[kAPerm[5]]) & 0xFFu) << 8 |
                   (static_cast<uint32_t>(q[kAPerm[6]]) & 0xFFu) << 16 |
                   (static_cast<uint32_t>(q[kAPerm[7]]) & 0xFFu) << 24;
      }
      *reinterpret_cast<u32x2_t*>(
          a_tile + (static_cast<size_t>(c) * kMTile + m) * 8) = packed;
    }
    asum_tile[g * kMTile + m] = sum;
  }
}

#define DEF_MOE_V2(BM, GRP)                                                    \
  extern "C" __global__ __launch_bounds__(256) void                            \
      moe_w4a8_bm##BM##_g##GRP##_direct(                                       \
          const int8_t* __restrict__ a, const float* __restrict__ a_scale,     \
          const int32_t* __restrict__ a_sum,                                   \
          const uint32_t* __restrict__ b_q_weight,                             \
          const uint32_t* __restrict__ b_qzeros,                               \
          const f16_t* __restrict__ b_scales, f16_t* __restrict__ c,           \
          const float* __restrict__ topk_weights,                              \
          const int32_t* __restrict__ sorted_token_ids,                        \
          const int32_t* __restrict__ expert_ids,                              \
          const int32_t* __restrict__ num_tokens_post_padded, int size_m,      \
          int size_n, int size_k, int top_k, int zero_offset,                  \
          int mul_topk_weight, int output_topk, int k_block, int n_tile) {     \
    moe_w4a8_v2_impl<BM, GRP>(a, a_scale, a_sum, b_q_weight, b_qzeros,         \
                              b_scales, c, topk_weights, sorted_token_ids,     \
                              expert_ids, num_tokens_post_padded, size_m,      \
                              size_n, size_k, top_k, zero_offset,              \
                              mul_topk_weight, output_topk, k_block, n_tile);  \
  }

DEF_MOE_V2(4, 32)
DEF_MOE_V2(4, 64)
DEF_MOE_V2(4, 128)
DEF_MOE_V2(8, 32)
DEF_MOE_V2(8, 64)
DEF_MOE_V2(8, 128)
