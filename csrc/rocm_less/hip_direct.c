// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Track 1: Torch-free HIP .hsaco module loader & launcher (dlopen libamdhip64).
// Zero libtorch / rocBLAS / RCCL dependencies.

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int hipError_t;
typedef void* hipModule_t;
typedef void* hipFunction_t;
typedef void* hipStream_t;

typedef hipError_t (*fn_hipInit_t)(unsigned int);
typedef hipError_t (*fn_hipModuleLoad_t)(hipModule_t*, const char*);
typedef hipError_t (*fn_hipModuleGetFunction_t)(hipFunction_t*, hipModule_t,
                                                const char*);
typedef hipError_t (*fn_hipModuleLaunchKernel_t)(
    hipFunction_t, unsigned int, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int, hipStream_t, void**, void**);
typedef hipError_t (*fn_hipDeviceSynchronize_t)(void);
typedef hipError_t (*fn_hipMalloc_t)(void**, size_t);
typedef hipError_t (*fn_hipFree_t)(void*);
typedef hipError_t (*fn_hipMemcpy_t)(void*, const void*, size_t, int);

static void* g_hip_dl = NULL;
static fn_hipInit_t p_hipInit = NULL;
static fn_hipModuleLoad_t p_hipModuleLoad = NULL;
static fn_hipModuleGetFunction_t p_hipModuleGetFunction = NULL;
static fn_hipModuleLaunchKernel_t p_hipModuleLaunchKernel = NULL;
static fn_hipDeviceSynchronize_t p_hipDeviceSynchronize = NULL;
static fn_hipMalloc_t p_hipMalloc = NULL;
static fn_hipFree_t p_hipFree = NULL;
static fn_hipMemcpy_t p_hipMemcpy = NULL;

typedef struct {
  hipModule_t mod;
  hipFunction_t fn;
} HipDirectKernel;

typedef struct {
  char* path;
  hipModule_t mod;
} HipModuleEntry;

#define MAX_CACHED_MODS 64
static HipModuleEntry g_mods[MAX_CACHED_MODS];
static int g_num_mods = 0;

static hipModule_t get_or_load_module(const char* hsaco_path) {
  for (int i = 0; i < g_num_mods; ++i) {
    if (strcmp(g_mods[i].path, hsaco_path) == 0) {
      return g_mods[i].mod;
    }
  }
  hipModule_t mod = NULL;
  if (p_hipModuleLoad(&mod, hsaco_path) != 0) {
    return NULL;
  }
  if (g_num_mods < MAX_CACHED_MODS) {
    g_mods[g_num_mods].path = strdup(hsaco_path);
    g_mods[g_num_mods].mod = mod;
    ++g_num_mods;
  }
  return mod;
}

int hip_direct_init(void) {
  if (p_hipModuleLaunchKernel) return 0;
  // Prefer already-loaded libamdhip64 in process (e.g. inside PyTorch, which
  // loads libamdhip64.so.7) so we share the exact same HIP context without
  // loading a second copy!
  g_hip_dl = dlopen("libamdhip64.so.7", RTLD_NOW | RTLD_NOLOAD);
  if (!g_hip_dl) g_hip_dl = dlopen("libamdhip64.so", RTLD_NOW | RTLD_NOLOAD);
  if (!g_hip_dl) g_hip_dl = dlopen("libamdhip64.so.7", RTLD_NOW | RTLD_GLOBAL);
  if (!g_hip_dl) g_hip_dl = dlopen("libamdhip64.so", RTLD_NOW | RTLD_GLOBAL);
  if (!g_hip_dl) {
    g_hip_dl = dlopen("/opt/rocm/core-7.14/lib/libamdhip64.so",
                      RTLD_NOW | RTLD_GLOBAL);
  }
  if (!g_hip_dl) return -1;

  p_hipInit = (fn_hipInit_t)dlsym(g_hip_dl, "hipInit");
  p_hipModuleLoad = (fn_hipModuleLoad_t)dlsym(g_hip_dl, "hipModuleLoad");
  p_hipModuleGetFunction =
      (fn_hipModuleGetFunction_t)dlsym(g_hip_dl, "hipModuleGetFunction");
  p_hipModuleLaunchKernel =
      (fn_hipModuleLaunchKernel_t)dlsym(g_hip_dl, "hipModuleLaunchKernel");
  p_hipDeviceSynchronize =
      (fn_hipDeviceSynchronize_t)dlsym(g_hip_dl, "hipDeviceSynchronize");
  p_hipMalloc = (fn_hipMalloc_t)dlsym(g_hip_dl, "hipMalloc");
  p_hipFree = (fn_hipFree_t)dlsym(g_hip_dl, "hipFree");
  p_hipMemcpy = (fn_hipMemcpy_t)dlsym(g_hip_dl, "hipMemcpy");

  if (!p_hipModuleLoad || !p_hipModuleGetFunction || !p_hipModuleLaunchKernel)
    return -2;
  if (p_hipInit) p_hipInit(0);
  return 0;
}

void* hip_direct_load_hsaco(const char* hsaco_path, const char* kernel_name) {
  if (!p_hipModuleLoad && hip_direct_init() != 0) return NULL;
  hipModule_t mod = get_or_load_module(hsaco_path);
  if (!mod) return NULL;
  HipDirectKernel* k = (HipDirectKernel*)calloc(1, sizeof(HipDirectKernel));
  if (!k) return NULL;
  k->mod = mod;
  if (p_hipModuleGetFunction(&k->fn, k->mod, kernel_name) != 0) {
    free(k);
    return NULL;
  }
  return k;
}

int hip_direct_launch_smoke(void* kh, uint32_t n, uint64_t a_ptr,
                            uint64_t b_ptr, uint64_t out_ptr,
                            uint64_t stream_ptr) {
  HipDirectKernel* k = (HipDirectKernel*)kh;
  const void* a = (const void*)(uintptr_t)a_ptr;
  const void* b = (const void*)(uintptr_t)b_ptr;
  void* out = (void*)(uintptr_t)out_ptr;
  void* args[] = {&a, &b, &out, &n};
  uint32_t grid_x = (n + 63u) / 64u;
  return p_hipModuleLaunchKernel(k->fn, grid_x, 1, 1, 64, 1, 1, 0,
                                 (hipStream_t)(uintptr_t)stream_ptr, args, NULL);
}

int hip_direct_launch_w8a8_quant(void* kh, uint64_t x_ptr, uint64_t a_i8_ptr,
                                 uint64_t a_scale_ptr, uint64_t a_base_ptr,
                                 uint64_t chan_shift_ptr, int M, int K,
                                 int asym, uint64_t stream_ptr) {
  HipDirectKernel* k = (HipDirectKernel*)kh;
  const void* x = (const void*)(uintptr_t)x_ptr;
  void* a_i8 = (void*)(uintptr_t)a_i8_ptr;
  void* a_scale = (void*)(uintptr_t)a_scale_ptr;
  void* a_base = (void*)(uintptr_t)a_base_ptr;
  const void* shift = (const void*)(uintptr_t)chan_shift_ptr;
  void* args[] = {&x, &a_i8, &a_scale, &a_base, &shift, &M, &K, &asym};
  return p_hipModuleLaunchKernel(k->fn, (unsigned)M, 1, 1, 256, 1, 1, 0,
                                 (hipStream_t)(uintptr_t)stream_ptr, args, NULL);
}

int hip_direct_launch_w8a8_gemm(void* kh, uint32_t grid_x, uint32_t block_x,
                                uint64_t A_ptr, uint64_t W_ptr,
                                uint64_t a_scale_ptr, uint64_t a_base_ptr,
                                uint64_t w_colsum_ptr, uint64_t w_scale_ptr,
                                uint64_t bias_ptr, uint64_t Cout_ptr, int M,
                                int N, int K, uint64_t stream_ptr) {
  HipDirectKernel* k = (HipDirectKernel*)kh;
  const void* A = (const void*)(uintptr_t)A_ptr;
  const void* W = (const void*)(uintptr_t)W_ptr;
  const void* asc = (const void*)(uintptr_t)a_scale_ptr;
  const void* ab = (const void*)(uintptr_t)a_base_ptr;
  const void* cs = (const void*)(uintptr_t)w_colsum_ptr;
  const void* wsc = (const void*)(uintptr_t)w_scale_ptr;
  const void* bi = (const void*)(uintptr_t)bias_ptr;
  void* Cout = (void*)(uintptr_t)Cout_ptr;
  void* args[] = {&A, &W, &asc, &ab, &cs, &wsc, &bi, &Cout, &M, &N, &K};
  return p_hipModuleLaunchKernel(k->fn, grid_x, 1, 1, block_x, 1, 1, 0,
                                 (hipStream_t)(uintptr_t)stream_ptr, args, NULL);
}

int hip_direct_launch_moe_quant(void* kh, uint32_t grid_x, uint64_t x_ptr,
                                int64_t x_stride, uint64_t a_ptr,
                                uint64_t a_scale_ptr, uint64_t asum_ptr,
                                int size_m, int size_k, int group_size,
                                uint64_t stream_ptr) {
  HipDirectKernel* k = (HipDirectKernel*)kh;
  const void* x = (const void*)(uintptr_t)x_ptr;
  void* a = (void*)(uintptr_t)a_ptr;
  void* asc = (void*)(uintptr_t)a_scale_ptr;
  void* asum = (void*)(uintptr_t)asum_ptr;
  void* args[] = {&x,    &x_stride, &a,      &asc,
                  &asum, &size_m,   &size_k, &group_size};
  return p_hipModuleLaunchKernel(k->fn, grid_x, 1, 1, 256, 1, 1, 0,
                                 (hipStream_t)(uintptr_t)stream_ptr, args, NULL);
}

int hip_direct_launch_moe_gemm(
    void* kh, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t block_x,
    uint32_t lds_bytes, uint64_t a_ptr, uint64_t a_scale_ptr,
    uint64_t a_sum_ptr, uint64_t w_ptr, uint64_t qzeros_ptr,
    uint64_t scales_ptr, uint64_t c_ptr, uint64_t topk_weights_ptr,
    uint64_t sorted_token_ids_ptr, uint64_t expert_ids_ptr,
    uint64_t num_tokens_post_padded_ptr, int size_m, int size_n, int size_k,
    int top_k, int zero_offset, int mul_topk_weight, int output_topk,
    int k_block, int n_tile, uint64_t stream_ptr) {
  HipDirectKernel* k = (HipDirectKernel*)kh;
  const void* a = (const void*)(uintptr_t)a_ptr;
  const void* asc = (const void*)(uintptr_t)a_scale_ptr;
  const void* asum = (const void*)(uintptr_t)a_sum_ptr;
  const void* w = (const void*)(uintptr_t)w_ptr;
  const void* qz = (const void*)(uintptr_t)qzeros_ptr;
  const void* sc = (const void*)(uintptr_t)scales_ptr;
  void* c = (void*)(uintptr_t)c_ptr;
  const void* tw = (const void*)(uintptr_t)topk_weights_ptr;
  const void* st = (const void*)(uintptr_t)sorted_token_ids_ptr;
  const void* ex = (const void*)(uintptr_t)expert_ids_ptr;
  const void* np = (const void*)(uintptr_t)num_tokens_post_padded_ptr;
  void* args[] = {&a,       &asc,    &asum,   &w,           &qz,
                  &sc,      &c,      &tw,     &st,          &ex,
                  &np,      &size_m, &size_n, &size_k,      &top_k,
                  &zero_offset, &mul_topk_weight, &output_topk, &k_block,
                  &n_tile};
  return p_hipModuleLaunchKernel(k->fn, gx, gy, gz, block_x, 1, 1, lds_bytes,
                                 (hipStream_t)(uintptr_t)stream_ptr, args, NULL);
}

int hip_direct_launch_gemv_i8(void* kh, uint32_t grid_x, uint32_t block_x,
                              uint64_t x_ptr, uint64_t w_ptr,
                              uint64_t scale_ptr, uint64_t bias_ptr,
                              uint64_t y_ptr, int N, int K, int M,
                              uint64_t stream_ptr) {
  HipDirectKernel* k = (HipDirectKernel*)kh;
  const void* x = (const void*)(uintptr_t)x_ptr;
  const void* w = (const void*)(uintptr_t)w_ptr;
  const void* sc = (const void*)(uintptr_t)scale_ptr;
  const void* b = (const void*)(uintptr_t)bias_ptr;
  void* y = (void*)(uintptr_t)y_ptr;
  void* args[] = {&x, &w, &sc, &b, &y, &N, &K, &M};
  return p_hipModuleLaunchKernel(k->fn, grid_x, 1, 1, block_x, 1, 1, 0,
                                 (hipStream_t)(uintptr_t)stream_ptr, args, NULL);
}

int hip_direct_launch_gemv_f16(void* kh, uint32_t grid_x, uint32_t block_x,
                               uint64_t x_ptr, uint64_t w_ptr,
                               uint64_t bias_ptr, uint64_t y_ptr, int N, int K,
                               int M, uint64_t stream_ptr) {
  HipDirectKernel* k = (HipDirectKernel*)kh;
  const void* x = (const void*)(uintptr_t)x_ptr;
  const void* w = (const void*)(uintptr_t)w_ptr;
  const void* b = (const void*)(uintptr_t)bias_ptr;
  void* y = (void*)(uintptr_t)y_ptr;
  void* args[] = {&x, &w, &b, &y, &N, &K, &M};
  return p_hipModuleLaunchKernel(k->fn, grid_x, 1, 1, block_x, 1, 1, 0,
                                 (hipStream_t)(uintptr_t)stream_ptr, args, NULL);
}

int hip_direct_launch_rms_norm(void* kh, uint32_t grid_x, uint32_t block_x,
                               uint64_t input_ptr, uint64_t weight_ptr,
                               uint64_t output_ptr, int N, int64_t in_stride,
                               float eps, uint64_t stream_ptr) {
  HipDirectKernel* k = (HipDirectKernel*)kh;
  const void* in = (const void*)(uintptr_t)input_ptr;
  const void* w = (const void*)(uintptr_t)weight_ptr;
  void* out = (void*)(uintptr_t)output_ptr;
  long stride = (long)in_stride;
  void* args[] = {&in, &w, &out, &N, &stride, &eps};
  return p_hipModuleLaunchKernel(k->fn, grid_x, 1, 1, block_x, 1, 1, 0,
                                 (hipStream_t)(uintptr_t)stream_ptr, args, NULL);
}

int hip_direct_launch_fused_add_rms_norm(void* kh, uint32_t grid_x,
                                         uint32_t block_x, uint64_t input_ptr,
                                         uint64_t residual_ptr,
                                         uint64_t weight_ptr,
                                         uint64_t output_ptr, int N, float eps,
                                         uint64_t stream_ptr) {
  HipDirectKernel* k = (HipDirectKernel*)kh;
  const void* in = (const void*)(uintptr_t)input_ptr;
  void* res = (void*)(uintptr_t)residual_ptr;
  const void* w = (const void*)(uintptr_t)weight_ptr;
  void* out = (void*)(uintptr_t)output_ptr;
  void* args[] = {&in, &res, &w, &out, &N, &eps};
  return p_hipModuleLaunchKernel(k->fn, grid_x, 1, 1, block_x, 1, 1, 0,
                                 (hipStream_t)(uintptr_t)stream_ptr, args, NULL);
}

int hip_direct_launch_gated_rms_norm(void* kh, uint32_t grid_x,
                                     uint32_t block_x, uint64_t input_ptr,
                                     uint64_t z_ptr, uint64_t weight_ptr,
                                     uint64_t output_ptr, int N, float eps,
                                     int act_is_sigmoid, int64_t z_tok_stride,
                                     int heads, uint64_t stream_ptr) {
  HipDirectKernel* k = (HipDirectKernel*)kh;
  const void* in = (const void*)(uintptr_t)input_ptr;
  const void* z = (const void*)(uintptr_t)z_ptr;
  const void* w = (const void*)(uintptr_t)weight_ptr;
  void* out = (void*)(uintptr_t)output_ptr;
  long zstride = (long)z_tok_stride;
  void* args[] = {&in, &z, &w, &out, &N, &eps, &act_is_sigmoid, &zstride, &heads};
  return p_hipModuleLaunchKernel(k->fn, grid_x, 1, 1, block_x, 1, 1, 0,
                                 (hipStream_t)(uintptr_t)stream_ptr, args, NULL);
}

int hip_direct_launch_mrope(void* kh, uint32_t grid_x, uint32_t block_x,
                            uint64_t q_ptr, uint64_t k_ptr, uint64_t cos_ptr,
                            uint64_t sin_ptr, int num_tokens, int n_qh,
                            int n_kh, int hd, int rd, int sec_t, int sec_h,
                            int sec_w, int is_interleaved, int is_neox_style,
                            uint64_t stream_ptr) {
  HipDirectKernel* k = (HipDirectKernel*)kh;
  void* q = (void*)(uintptr_t)q_ptr;
  void* kk = (void*)(uintptr_t)k_ptr;
  const void* cs = (const void*)(uintptr_t)cos_ptr;
  const void* sn = (const void*)(uintptr_t)sin_ptr;
  void* args[] = {&q,     &kk,    &cs,    &sn,           &num_tokens,
                  &n_qh,  &n_kh,  &hd,    &rd,           &sec_t,
                  &sec_h, &sec_w, &is_interleaved, &is_neox_style};
  return p_hipModuleLaunchKernel(k->fn, grid_x, 1, 1, block_x, 1, 1, 0,
                                 (hipStream_t)(uintptr_t)stream_ptr, args, NULL);
}

int hip_direct_sync(void) {
  return p_hipDeviceSynchronize ? p_hipDeviceSynchronize() : -1;
}
