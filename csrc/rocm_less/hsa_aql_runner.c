// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Track 2 (Plan item 3): Direct HSA AQL Queue Step Dispatcher + Batched Queue.
// Dynamically opens libhsa-runtime64.so via dlopen (zero libamdhip64, zero
// librocblas, zero librccl, zero libtorch linked).
//
// Important: AQL dispatch packets specify grid_size in TOTAL WORK-ITEMS
// (grid_blocks * block_dim), unlike hipModuleLaunchKernel which takes blocks!

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

typedef hsa_status_t (*fn_hsa_init_t)(void);
typedef hsa_status_t (*fn_hsa_iterate_agents_t)(
    hsa_status_t (*)(hsa_agent_t, void*), void*);
typedef hsa_status_t (*fn_hsa_agent_get_info_t)(hsa_agent_t, hsa_agent_info_t,
                                                void*);
typedef hsa_status_t (*fn_hsa_queue_create_t)(
    hsa_agent_t, uint32_t, hsa_queue_type32_t,
    void (*)(hsa_status_t, hsa_queue_t*, void*), void*, uint32_t, uint32_t,
    hsa_queue_t**);
typedef uint64_t (*fn_hsa_queue_add_write_index_relaxed_t)(const hsa_queue_t*,
                                                           uint64_t);
typedef uint64_t (*fn_hsa_queue_load_read_index_scacquire_t)(
    const hsa_queue_t*);
typedef hsa_status_t (*fn_hsa_signal_create_t)(hsa_signal_value_t, uint32_t,
                                               const hsa_agent_t*,
                                               hsa_signal_t*);
typedef void (*fn_hsa_signal_store_screlease_t)(hsa_signal_t,
                                                hsa_signal_value_t);
typedef hsa_signal_value_t (*fn_hsa_signal_wait_scacquire_t)(
    hsa_signal_t, hsa_signal_condition_t, hsa_signal_value_t, uint64_t,
    hsa_wait_state_t);
typedef hsa_status_t (*fn_hsa_code_object_reader_create_from_memory_t)(
    const void*, size_t, hsa_code_object_reader_t*);
typedef hsa_status_t (*fn_hsa_code_object_reader_destroy_t)(
    hsa_code_object_reader_t);
typedef hsa_status_t (*fn_hsa_executable_create_alt_t)(
    hsa_profile_t, hsa_default_float_rounding_mode_t, const char*,
    hsa_executable_t*);
typedef hsa_status_t (*fn_hsa_executable_load_agent_code_object_t)(
    hsa_executable_t, hsa_agent_t, hsa_code_object_reader_t, const char*,
    hsa_loaded_code_object_t*);
typedef hsa_status_t (*fn_hsa_executable_freeze_t)(hsa_executable_t,
                                                   const char*);
typedef hsa_status_t (*fn_hsa_executable_get_symbol_by_name_t)(
    hsa_executable_t, const char*, const hsa_agent_t*,
    hsa_executable_symbol_t*);
typedef hsa_status_t (*fn_hsa_executable_symbol_get_info_t)(
    hsa_executable_symbol_t, hsa_executable_symbol_info_t, void*);
typedef hsa_status_t (*fn_hsa_amd_agent_iterate_memory_pools_t)(
    hsa_agent_t, hsa_status_t (*)(hsa_amd_memory_pool_t, void*), void*);
typedef hsa_status_t (*fn_hsa_amd_memory_pool_get_info_t)(
    hsa_amd_memory_pool_t, hsa_amd_memory_pool_info_t, void*);
typedef hsa_status_t (*fn_hsa_amd_memory_pool_allocate_t)(
    hsa_amd_memory_pool_t, size_t, uint32_t, void**);
typedef hsa_status_t (*fn_hsa_amd_agents_allow_access_t)(uint32_t,
                                                         const hsa_agent_t*,
                                                         const uint32_t*,
                                                         const void*);

typedef struct {
  char* path;
  hsa_executable_t exec;
} HsaExecEntry;

typedef struct {
  hsa_kernel_dispatch_packet_t pkt;
  uint16_t header;
} HsaRecordedPkt;

typedef struct {
  HsaRecordedPkt* pkts;
  int count;
  int cap;
} HsaAqlPlan;

#define MAX_CACHED_EXECS 64

static struct {
  void* dl;
  fn_hsa_init_t init;
  fn_hsa_iterate_agents_t iterate_agents;
  fn_hsa_agent_get_info_t agent_get_info;
  fn_hsa_queue_create_t queue_create;
  fn_hsa_queue_add_write_index_relaxed_t add_write_idx;
  fn_hsa_queue_load_read_index_scacquire_t load_read_idx;
  fn_hsa_signal_create_t signal_create;
  fn_hsa_signal_store_screlease_t signal_store_screlease;
  fn_hsa_signal_wait_scacquire_t signal_wait_scacquire;
  fn_hsa_code_object_reader_create_from_memory_t reader_from_mem;
  fn_hsa_code_object_reader_destroy_t reader_destroy;
  fn_hsa_executable_create_alt_t exec_create_alt;
  fn_hsa_executable_load_agent_code_object_t exec_load_agent_co;
  fn_hsa_executable_freeze_t exec_freeze;
  fn_hsa_executable_get_symbol_by_name_t exec_get_sym;
  fn_hsa_executable_symbol_get_info_t sym_get_info;
  fn_hsa_amd_agent_iterate_memory_pools_t iterate_pools;
  fn_hsa_amd_memory_pool_get_info_t pool_get_info;
  fn_hsa_amd_memory_pool_allocate_t pool_alloc;
  fn_hsa_amd_agents_allow_access_t allow_access;

  int initialized;
  hsa_agent_t gpu_agent;
  hsa_agent_t cpu_agent;
  hsa_queue_t* queue;
  hsa_signal_t comp_signal;
  uint8_t* kernarg_ring;
  size_t kernarg_ring_size;
  size_t kernarg_ring_pos;
  hsa_amd_memory_pool_t kernarg_pool;
  uint8_t* plan_kernarg_pool;
  size_t plan_kernarg_size;
  size_t plan_kernarg_pos;
  hsa_amd_memory_pool_t vram_pool;
  int has_vram_pool;

  // Batched AQL queue state & recorded plan
  int in_batch;
  int batch_count;
  HsaAqlPlan* recording_plan;

  HsaExecEntry execs[MAX_CACHED_EXECS];
  int num_execs;
} g_hsa = {0};

typedef struct {
  uint64_t kernel_object;
  uint32_t kernarg_size;
  uint32_t group_segment_size;
  uint32_t private_segment_size;
} HsaDirectKernel;

static hsa_status_t find_agents_cb(hsa_agent_t agent, void* data) {
  const char* target_bdf = (const char*)data;
  hsa_device_type_t dtype = (hsa_device_type_t)-1;
  g_hsa.agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dtype);
  if (dtype == HSA_DEVICE_TYPE_CPU && g_hsa.cpu_agent.handle == 0) {
    g_hsa.cpu_agent = agent;
  } else if (dtype == HSA_DEVICE_TYPE_GPU) {
    if (target_bdf && *target_bdf) {
      uint32_t bdfid = 0;
      uint32_t dom = 0;
      g_hsa.agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID,
                           &bdfid);
      g_hsa.agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN,
                           &dom);
      char buf[32];
      snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%u", dom & 0xffff,
               (bdfid >> 8) & 0xff, (bdfid >> 3) & 0x1f, bdfid & 7);
      if (strcasecmp(buf, target_bdf) == 0) {
        g_hsa.gpu_agent = agent;
      }
    } else if (g_hsa.gpu_agent.handle == 0) {
      char name[64] = {0};
      g_hsa.agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
      if (strncmp(name, "gfx1030", 7) == 0) {
        g_hsa.gpu_agent = agent;
      }
    }
  }
  return HSA_STATUS_SUCCESS;
}

typedef struct {
  hsa_amd_memory_pool_t pool;
  int found;
  uint32_t want_flag;
} PoolSearch;

static hsa_status_t find_pool_cb(hsa_amd_memory_pool_t pool, void* data) {
  PoolSearch* ps = (PoolSearch*)data;
  hsa_amd_segment_t seg = (hsa_amd_segment_t)0;
  bool allow = false;
  uint32_t flags = 0;
  g_hsa.pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  g_hsa.pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                      &allow);
  g_hsa.pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  if (seg == HSA_AMD_SEGMENT_GLOBAL && allow && (flags & ps->want_flag)) {
    ps->pool = pool;
    ps->found = 1;
    return HSA_STATUS_INFO_BREAK;
  }
  return HSA_STATUS_SUCCESS;
}

#define LOAD_SYM(field, symname)                          \
  do {                                                    \
    g_hsa.field = dlsym(g_hsa.dl, symname);               \
    if (!g_hsa.field) {                                   \
      fprintf(stderr, "hsa_direct: missing %s\n", symname); \
      return -2;                                          \
    }                                                     \
  } while (0)

int hsa_direct_init(const char* pci_bdf_or_null) {
  if (g_hsa.initialized) return 0;

  g_hsa.dl = dlopen("libhsa-runtime64.so", RTLD_NOW | RTLD_NOLOAD);
  if (!g_hsa.dl) g_hsa.dl = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
  if (!g_hsa.dl) g_hsa.dl = dlopen("libhsa-runtime64.so", RTLD_NOW | RTLD_GLOBAL);
  if (!g_hsa.dl) {
    g_hsa.dl = dlopen("/opt/rocm/core-7.14/lib/libhsa-runtime64.so",
                      RTLD_NOW | RTLD_GLOBAL);
  }
  if (!g_hsa.dl) {
    fprintf(stderr, "hsa_direct: dlopen libhsa-runtime64.so failed: %s\n",
            dlerror());
    return -1;
  }

  LOAD_SYM(init, "hsa_init");
  LOAD_SYM(iterate_agents, "hsa_iterate_agents");
  LOAD_SYM(agent_get_info, "hsa_agent_get_info");
  LOAD_SYM(queue_create, "hsa_queue_create");
  LOAD_SYM(add_write_idx, "hsa_queue_add_write_index_relaxed");
  LOAD_SYM(load_read_idx, "hsa_queue_load_read_index_scacquire");
  LOAD_SYM(signal_create, "hsa_signal_create");
  LOAD_SYM(signal_store_screlease, "hsa_signal_store_screlease");
  LOAD_SYM(signal_wait_scacquire, "hsa_signal_wait_scacquire");
  LOAD_SYM(reader_from_mem, "hsa_code_object_reader_create_from_memory");
  LOAD_SYM(reader_destroy, "hsa_code_object_reader_destroy");
  LOAD_SYM(exec_create_alt, "hsa_executable_create_alt");
  LOAD_SYM(exec_load_agent_co, "hsa_executable_load_agent_code_object");
  LOAD_SYM(exec_freeze, "hsa_executable_freeze");
  LOAD_SYM(exec_get_sym, "hsa_executable_get_symbol_by_name");
  LOAD_SYM(sym_get_info, "hsa_executable_symbol_get_info");
  LOAD_SYM(iterate_pools, "hsa_amd_agent_iterate_memory_pools");
  LOAD_SYM(pool_get_info, "hsa_amd_memory_pool_get_info");
  LOAD_SYM(pool_alloc, "hsa_amd_memory_pool_allocate");
  LOAD_SYM(allow_access, "hsa_amd_agents_allow_access");

  if (g_hsa.init() != HSA_STATUS_SUCCESS) return -3;
  g_hsa.iterate_agents(find_agents_cb, (void*)pci_bdf_or_null);
  if (g_hsa.gpu_agent.handle == 0 || g_hsa.cpu_agent.handle == 0) {
    fprintf(stderr, "hsa_direct: GPU/CPU agent not found (bdf=%s)\n",
            pci_bdf_or_null ? pci_bdf_or_null : "auto");
    return -4;
  }

  uint32_t qsize = 4096;
  if (g_hsa.queue_create(g_hsa.gpu_agent, qsize, HSA_QUEUE_TYPE_MULTI, NULL,
                         NULL, UINT32_MAX, UINT32_MAX,
                         &g_hsa.queue) != HSA_STATUS_SUCCESS) {
    return -5;
  }
  if (g_hsa.signal_create(1, 0, NULL, &g_hsa.comp_signal) !=
      HSA_STATUS_SUCCESS) {
    return -6;
  }

  PoolSearch kernarg_search = {{0}, 0, HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT};
  g_hsa.iterate_pools(g_hsa.cpu_agent, find_pool_cb, &kernarg_search);
  if (!kernarg_search.found) {
    kernarg_search.want_flag = HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED;
    g_hsa.iterate_pools(g_hsa.cpu_agent, find_pool_cb, &kernarg_search);
  }
  if (!kernarg_search.found) return -7;

  g_hsa.kernarg_pool = kernarg_search.pool;
  g_hsa.kernarg_ring_size = 16u * 1024u * 1024u;
  void* ring_ptr = NULL;
  if (g_hsa.pool_alloc(kernarg_search.pool, g_hsa.kernarg_ring_size, 0,
                       &ring_ptr) != HSA_STATUS_SUCCESS) {
    return -8;
  }
  g_hsa.allow_access(1, &g_hsa.gpu_agent, NULL, ring_ptr);
  g_hsa.kernarg_ring = (uint8_t*)ring_ptr;
  g_hsa.kernarg_ring_pos = 0;

  PoolSearch vram_search = {{0}, 0, HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED};
  g_hsa.iterate_pools(g_hsa.gpu_agent, find_pool_cb, &vram_search);
  if (vram_search.found) {
    g_hsa.vram_pool = vram_search.pool;
    g_hsa.has_vram_pool = 1;
  }

  g_hsa.in_batch = 0;
  g_hsa.batch_count = 0;
  g_hsa.initialized = 1;
  return 0;
}

static int get_or_load_executable(const char* hsaco_path,
                                  hsa_executable_t* out_exec) {
  for (int i = 0; i < g_hsa.num_execs; ++i) {
    if (strcmp(g_hsa.execs[i].path, hsaco_path) == 0) {
      *out_exec = g_hsa.execs[i].exec;
      return 0;
    }
  }
  FILE* f = fopen(hsaco_path, "rb");
  if (!f) return -1;
  fseek(f, 0, SEEK_END);
  long fsize = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (fsize <= 0) {
    fclose(f);
    return -1;
  }
  void* buf = malloc((size_t)fsize);
  if (!buf || fread(buf, 1, (size_t)fsize, f) != (size_t)fsize) {
    free(buf);
    fclose(f);
    return -1;
  }
  fclose(f);

  hsa_code_object_reader_t reader = {0};
  hsa_status_t st = g_hsa.reader_from_mem(buf, (size_t)fsize, &reader);
  if (st != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "hsa_direct: reader_from_mem failed (%d) for %s\n", (int)st,
            hsaco_path);
    free(buf);
    return -1;
  }

  hsa_profile_t profile = HSA_PROFILE_BASE;
  g_hsa.agent_get_info(g_hsa.gpu_agent, HSA_AGENT_INFO_PROFILE, &profile);
  hsa_executable_t exec = {0};
  st = g_hsa.exec_create_alt(profile,
                             HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL,
                             &exec);
  if (st != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "hsa_direct: exec_create_alt(profile=%d) failed (%d)\n",
            (int)profile, (int)st);
    g_hsa.reader_destroy(reader);
    free(buf);
    return -1;
  }
  st = g_hsa.exec_load_agent_co(exec, g_hsa.gpu_agent, reader, NULL, NULL);
  if (st != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "hsa_direct: exec_load_agent_co failed (%d) for %s\n",
            (int)st, hsaco_path);
    g_hsa.reader_destroy(reader);
    free(buf);
    return -1;
  }
  st = g_hsa.exec_freeze(exec, NULL);
  g_hsa.reader_destroy(reader);
  free(buf);
  if (st != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "hsa_direct: exec_freeze failed (%d) for %s\n", (int)st,
            hsaco_path);
    return -1;
  }

  if (g_hsa.num_execs < MAX_CACHED_EXECS) {
    g_hsa.execs[g_hsa.num_execs].path = strdup(hsaco_path);
    g_hsa.execs[g_hsa.num_execs].exec = exec;
    ++g_hsa.num_execs;
  }
  *out_exec = exec;
  return 0;
}

void* hsa_direct_load_hsaco(const char* hsaco_path, const char* kernel_name) {
  if (!g_hsa.initialized && hsa_direct_init(NULL) != 0) return NULL;
  hsa_executable_t exec = {0};
  if (get_or_load_executable(hsaco_path, &exec) != 0) return NULL;

  hsa_executable_symbol_t sym = {0};
  char kd_name[256];
  snprintf(kd_name, sizeof(kd_name), "%s.kd", kernel_name);
  if (g_hsa.exec_get_sym(exec, kd_name, &g_hsa.gpu_agent, &sym) !=
      HSA_STATUS_SUCCESS) {
    if (g_hsa.exec_get_sym(exec, kernel_name, &g_hsa.gpu_agent, &sym) !=
        HSA_STATUS_SUCCESS) {
      fprintf(stderr, "hsa_direct: exec_get_sym failed for %s (%s)\n",
              kernel_name, hsaco_path);
      return NULL;
    }
  }

  HsaDirectKernel* k = (HsaDirectKernel*)calloc(1, sizeof(HsaDirectKernel));
  g_hsa.sym_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                     &k->kernel_object);
  g_hsa.sym_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,
                     &k->kernarg_size);
  g_hsa.sym_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,
                     &k->group_segment_size);
  g_hsa.sym_get_info(sym,
                     HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,
                     &k->private_segment_size);
  return k;
}

static void* alloc_kernarg_slot(size_t size) {
  size_t aligned = (size + 63u) & ~(size_t)63u;
  if (g_hsa.recording_plan != NULL && g_hsa.plan_kernarg_pool != NULL) {
    if (g_hsa.plan_kernarg_pos + aligned <= g_hsa.plan_kernarg_size) {
      void* p = g_hsa.plan_kernarg_pool + g_hsa.plan_kernarg_pos;
      g_hsa.plan_kernarg_pos += aligned;
      return p;
    }
  }
  if (g_hsa.kernarg_ring_pos + aligned > g_hsa.kernarg_ring_size) {
    g_hsa.kernarg_ring_pos = 0;
  }
  void* p = g_hsa.kernarg_ring + g_hsa.kernarg_ring_pos;
  g_hsa.kernarg_ring_pos += aligned;
  return p;
}

int hsa_direct_enqueue(void* kh, uint32_t grid_blocks_x,
                       uint32_t grid_blocks_y, uint32_t grid_blocks_z,
                       uint32_t block_dim_x, uint32_t block_dim_y,
                       uint32_t block_dim_z, uint32_t dynamic_lds_bytes,
                       const void* kernarg_bytes, uint32_t kernarg_len,
                       int ring_doorbell, int barrier_bit,
                       int attach_completion_signal) {
  HsaDirectKernel* k = (HsaDirectKernel*)kh;
  if (!k || !g_hsa.initialized) return -1;

  size_t alloc_sz = k->kernarg_size > kernarg_len ? k->kernarg_size : kernarg_len;
  if (alloc_sz < 256) alloc_sz = 256;
  uint8_t* ka = (uint8_t*)alloc_kernarg_slot(alloc_sz);
  memset(ka, 0, alloc_sz);
  if (kernarg_bytes && kernarg_len > 0) {
    memcpy(ka, kernarg_bytes, kernarg_len);
  }

  // Populate COV5 hidden kernarg fields right after 8-byte aligned explicit args.
  size_t hid = ((size_t)kernarg_len + 7u) & ~(size_t)7u;
  if (hid + 66 <= alloc_sz) {
    uint32_t* bc = (uint32_t*)(ka + hid);
    bc[0] = grid_blocks_x;
    bc[1] = grid_blocks_y;
    bc[2] = grid_blocks_z;
    uint16_t* gs = (uint16_t*)(ka + hid + 12);
    gs[0] = (uint16_t)block_dim_x;
    gs[1] = (uint16_t)block_dim_y;
    gs[2] = (uint16_t)block_dim_z;
    uint16_t dims = 1;
    if (grid_blocks_z > 1 || block_dim_z > 1)
      dims = 3;
    else if (grid_blocks_y > 1 || block_dim_y > 1)
      dims = 2;
    *(uint16_t*)(ka + hid + 64) = dims;
  }

  uint16_t dims = 1;
  if (grid_blocks_z > 1 || block_dim_z > 1)
    dims = 3;
  else if (grid_blocks_y > 1 || block_dim_y > 1)
    dims = 2;

  uint16_t header = (uint16_t)HSA_PACKET_TYPE_KERNEL_DISPATCH;
  if (barrier_bit) header |= (1u << HSA_PACKET_HEADER_BARRIER);
  header |= (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE);
  header |= (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);

  if (g_hsa.recording_plan != NULL) {
    HsaAqlPlan* plan = g_hsa.recording_plan;
    if (plan->count >= plan->cap) {
      int new_cap = plan->cap ? plan->cap * 2 : 512;
      HsaRecordedPkt* np =
          (HsaRecordedPkt*)realloc(plan->pkts, (size_t)new_cap * sizeof(*np));
      if (!np) return -9;
      plan->pkts = np;
      plan->cap = new_cap;
    }
    hsa_kernel_dispatch_packet_t* rp = &plan->pkts[plan->count].pkt;
    memset(rp, 0, sizeof(*rp));
    rp->setup = dims;
    rp->workgroup_size_x = (uint16_t)block_dim_x;
    rp->workgroup_size_y = (uint16_t)block_dim_y;
    rp->workgroup_size_z = (uint16_t)block_dim_z;
    rp->grid_size_x = grid_blocks_x * block_dim_x;
    rp->grid_size_y = grid_blocks_y * block_dim_y;
    rp->grid_size_z = grid_blocks_z * block_dim_z;
    rp->private_segment_size = k->private_segment_size;
    rp->group_segment_size = k->group_segment_size + dynamic_lds_bytes;
    rp->kernel_object = k->kernel_object;
    rp->kernarg_address = ka;
    rp->completion_signal.handle = 0;
    plan->pkts[plan->count].header = header;
    plan->count++;
    return 0;
  }

  const uint64_t qmask = (uint64_t)g_hsa.queue->size - 1u;
  const uint64_t idx = g_hsa.add_write_idx(g_hsa.queue, 1);
  // Wait if queue ring is full
  while ((idx - g_hsa.load_read_idx(g_hsa.queue)) >= g_hsa.queue->size) {
    __asm__ volatile("pause" ::: "memory");
  }

  hsa_kernel_dispatch_packet_t* pkt =
      (hsa_kernel_dispatch_packet_t*)g_hsa.queue->base_address + (idx & qmask);

  pkt->setup = dims;
  pkt->workgroup_size_x = (uint16_t)block_dim_x;
  pkt->workgroup_size_y = (uint16_t)block_dim_y;
  pkt->workgroup_size_z = (uint16_t)block_dim_z;
  pkt->reserved0 = 0;
  pkt->grid_size_x = grid_blocks_x * block_dim_x;
  pkt->grid_size_y = grid_blocks_y * block_dim_y;
  pkt->grid_size_z = grid_blocks_z * block_dim_z;
  pkt->private_segment_size = k->private_segment_size;
  pkt->group_segment_size = k->group_segment_size + dynamic_lds_bytes;
  pkt->kernel_object = k->kernel_object;
  pkt->kernarg_address = ka;
  pkt->reserved2 = 0;
  if (attach_completion_signal) {
    g_hsa.signal_store_screlease(g_hsa.comp_signal, 1);
    pkt->completion_signal = g_hsa.comp_signal;
  } else {
    pkt->completion_signal.handle = 0;
  }

  __atomic_store_n(&pkt->header, header, __ATOMIC_RELEASE);

  if (ring_doorbell) {
    g_hsa.signal_store_screlease(g_hsa.queue->doorbell_signal,
                                 (hsa_signal_value_t)idx);
  }
  return 0;
}

int hsa_direct_submit_and_wait(void) {
  if (!g_hsa.initialized) return -1;
  uint64_t idx = g_hsa.add_write_idx(g_hsa.queue, 0);
  if (idx == 0) return 0;
  g_hsa.signal_store_screlease(g_hsa.queue->doorbell_signal,
                               (hsa_signal_value_t)(idx - 1u));
  hsa_signal_value_t v = g_hsa.signal_wait_scacquire(
      g_hsa.comp_signal, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX,
      HSA_WAIT_STATE_ACTIVE);
  return (v == 0) ? 0 : -2;
}

// ---------------------------------------------------------------------------
// Whole-step / multi-op Batched AQL Queue API
// ---------------------------------------------------------------------------

int hsa_direct_batch_begin(void) {
  if (!g_hsa.initialized) return -1;
  g_hsa.in_batch = 1;
  g_hsa.batch_count = 0;
  return 0;
}

int hsa_direct_batch_pending(void) { return g_hsa.batch_count; }

int hsa_direct_batch_flush(void) {
  if (!g_hsa.initialized) return -1;
  if (g_hsa.batch_count <= 0) {
    g_hsa.in_batch = 0;
    return 0;
  }

  const uint64_t qmask = (uint64_t)g_hsa.queue->size - 1u;
  const uint64_t idx = g_hsa.add_write_idx(g_hsa.queue, 1);
  while ((idx - g_hsa.load_read_idx(g_hsa.queue)) >= g_hsa.queue->size) {
    __asm__ volatile("pause" ::: "memory");
  }

  hsa_barrier_and_packet_t* bp =
      (hsa_barrier_and_packet_t*)g_hsa.queue->base_address + (idx & qmask);
  memset(bp, 0, sizeof(*bp));
  g_hsa.signal_store_screlease(g_hsa.comp_signal, 1);
  bp->completion_signal = g_hsa.comp_signal;

  uint16_t header = (uint16_t)HSA_PACKET_TYPE_BARRIER_AND;
  header |= (1u << HSA_PACKET_HEADER_BARRIER);
  header |= (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE);
  header |= (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  __atomic_store_n(&bp->header, header, __ATOMIC_RELEASE);

  g_hsa.signal_store_screlease(g_hsa.queue->doorbell_signal,
                               (hsa_signal_value_t)idx);
  hsa_signal_value_t v = g_hsa.signal_wait_scacquire(
      g_hsa.comp_signal, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX,
      HSA_WAIT_STATE_ACTIVE);

  g_hsa.batch_count = 0;
  g_hsa.in_batch = 0;
  return (v == 0) ? 0 : -2;
}

int hsa_direct_batch_enqueue(void* kh, uint32_t gx, uint32_t gy, uint32_t gz,
                             uint32_t bx, uint32_t by, uint32_t bz,
                             uint32_t lds_bytes, const void* ka,
                             uint32_t ka_len, int barrier_bit) {
  if (!g_hsa.initialized) return -1;
  // Auto-flush before filling the ring + kernarg buffer
  if (g_hsa.batch_count >= (int)(g_hsa.queue->size - 64)) {
    int rc = hsa_direct_batch_flush();
    if (rc != 0) return rc;
    g_hsa.in_batch = 1;
  }
  int rc = hsa_direct_enqueue(kh, gx, gy, gz, bx, by, bz, lds_bytes, ka, ka_len,
                              0, barrier_bit, 0);
  if (rc == 0) g_hsa.batch_count++;
  return rc;
}

static int dispatch_respecting_batch(void* kh, uint32_t gx, uint32_t gy,
                                     uint32_t gz, uint32_t bx, uint32_t by,
                                     uint32_t bz, uint32_t lds_bytes,
                                     const void* ka, uint32_t ka_len,
                                     int barrier_bit) {
  if (g_hsa.recording_plan != NULL) {
    int bar = (g_hsa.recording_plan->count > 0) ? barrier_bit : 0;
    return hsa_direct_enqueue(kh, gx, gy, gz, bx, by, bz, lds_bytes, ka, ka_len,
                              0, bar, 0);
  }
  if (g_hsa.in_batch) {
    int bar = (g_hsa.batch_count > 0) ? barrier_bit : 0;
    return hsa_direct_batch_enqueue(kh, gx, gy, gz, bx, by, bz, lds_bytes, ka,
                                    ka_len, bar);
  }
  int rc = hsa_direct_enqueue(kh, gx, gy, gz, bx, by, bz, lds_bytes, ka, ka_len,
                              0, 0, 1);
  if (rc != 0) return rc;
  return hsa_direct_submit_and_wait();
}

void* hsa_direct_plan_begin(void) {
  if (!g_hsa.initialized) return NULL;
  if (g_hsa.plan_kernarg_pool == NULL) {
    size_t psz = 8u * 1024u * 1024u;
    void* p = NULL;
    if (g_hsa.pool_alloc(g_hsa.kernarg_pool, psz, 0, &p) != HSA_STATUS_SUCCESS) {
      return NULL;
    }
    g_hsa.allow_access(1, &g_hsa.gpu_agent, NULL, p);
    g_hsa.plan_kernarg_pool = (uint8_t*)p;
    g_hsa.plan_kernarg_size = psz;
    g_hsa.plan_kernarg_pos = 0;
  }
  HsaAqlPlan* plan = (HsaAqlPlan*)calloc(1, sizeof(HsaAqlPlan));
  if (!plan) return NULL;
  g_hsa.recording_plan = plan;
  return plan;
}

int hsa_direct_plan_end(void) {
  if (!g_hsa.recording_plan) return -1;
  int cnt = g_hsa.recording_plan->count;
  g_hsa.recording_plan = NULL;
  return cnt;
}

int hsa_direct_plan_replay(void* ph) {
  HsaAqlPlan* plan = (HsaAqlPlan*)ph;
  if (!plan || !g_hsa.initialized) return -1;
  if (plan->count <= 0) return 0;

  const uint64_t qsize = (uint64_t)g_hsa.queue->size;
  const uint64_t qmask = qsize - 1u;
  const int n = plan->count;
  const uint64_t base_idx = g_hsa.add_write_idx(g_hsa.queue, (uint64_t)n + 1u);
  while (((base_idx + (uint64_t)n) - g_hsa.load_read_idx(g_hsa.queue)) >=
         qsize) {
    __asm__ volatile("pause" ::: "memory");
  }

  for (int i = 0; i < n; ++i) {
    hsa_kernel_dispatch_packet_t* dst =
        (hsa_kernel_dispatch_packet_t*)g_hsa.queue->base_address +
        ((base_idx + (uint64_t)i) & qmask);
    const HsaRecordedPkt* src = &plan->pkts[i];
    // Copy packet body (after 2-byte header) then release-store header
    memcpy((uint8_t*)dst + 2, (const uint8_t*)&src->pkt + 2, sizeof(*dst) - 2);
    __atomic_store_n(&dst->header, src->header, __ATOMIC_RELEASE);
  }

  const uint64_t bidx = base_idx + (uint64_t)n;
  hsa_barrier_and_packet_t* bp =
      (hsa_barrier_and_packet_t*)g_hsa.queue->base_address + (bidx & qmask);
  memset(bp, 0, sizeof(*bp));
  g_hsa.signal_store_screlease(g_hsa.comp_signal, 1);
  bp->completion_signal = g_hsa.comp_signal;
  uint16_t bhdr = (uint16_t)HSA_PACKET_TYPE_BARRIER_AND;
  bhdr |= (1u << HSA_PACKET_HEADER_BARRIER);
  bhdr |= (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE);
  bhdr |= (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  __atomic_store_n(&bp->header, bhdr, __ATOMIC_RELEASE);

  g_hsa.signal_store_screlease(g_hsa.queue->doorbell_signal,
                               (hsa_signal_value_t)bidx);
  hsa_signal_value_t v = g_hsa.signal_wait_scacquire(
      g_hsa.comp_signal, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX,
      HSA_WAIT_STATE_ACTIVE);
  return (v == 0) ? 0 : -2;
}

void hsa_direct_plan_destroy(void* ph) {
  HsaAqlPlan* plan = (HsaAqlPlan*)ph;
  if (!plan) return;
  free(plan->pkts);
  free(plan);
}

// ---------------------------------------------------------------------------
// Fast C-side kernarg packing + enqueue helpers (avoid Python struct.pack)
// ---------------------------------------------------------------------------

int hsa_direct_enqueue_gemv_i8(void* kh, uint32_t grid_x, uint32_t block_x,
                               uint64_t x_ptr, uint64_t w_ptr,
                               uint64_t scale_ptr, uint64_t bias_ptr,
                               uint64_t y_ptr, int N, int K, int M) {
  struct {
    uint64_t x, w, scale, bias, y;
    int32_t N, K, M;
  } ka = {x_ptr, w_ptr, scale_ptr, bias_ptr, y_ptr, N, K, M};
  return dispatch_respecting_batch(kh, grid_x, 1, 1, block_x, 1, 1, 0, &ka,
                                   (uint32_t)sizeof(ka), 1);
}

int hsa_direct_enqueue_gemv_f16(void* kh, uint32_t grid_x, uint32_t block_x,
                                uint64_t x_ptr, uint64_t w_ptr,
                                uint64_t bias_ptr, uint64_t y_ptr, int N, int K,
                                int M) {
  struct {
    uint64_t x, w, bias, y;
    int32_t N, K, M;
  } ka = {x_ptr, w_ptr, bias_ptr, y_ptr, N, K, M};
  return dispatch_respecting_batch(kh, grid_x, 1, 1, block_x, 1, 1, 0, &ka,
                                   (uint32_t)sizeof(ka), 1);
}

int hsa_direct_enqueue_rms_norm(void* kh, uint32_t grid_x, uint32_t block_x,
                                uint64_t input_ptr, uint64_t weight_ptr,
                                uint64_t output_ptr, int N, int64_t in_stride,
                                float eps) {
  struct {
    uint64_t input, weight, output;
    int32_t N;
    int32_t _pad0;
    int64_t in_stride;
    float epsilon;
    int32_t _pad1;
  } ka = {input_ptr, weight_ptr, output_ptr, N, 0, in_stride, eps, 0};
  return dispatch_respecting_batch(kh, grid_x, 1, 1, block_x, 1, 1, 0, &ka,
                                   (uint32_t)sizeof(ka), 1);
}

int hsa_direct_enqueue_fused_add_rms_norm(void* kh, uint32_t grid_x,
                                          uint32_t block_x, uint64_t input_ptr,
                                          uint64_t residual_ptr,
                                          uint64_t weight_ptr,
                                          uint64_t output_ptr, int N,
                                          float eps) {
  struct {
    uint64_t input, residual, weight, output;
    int32_t N;
    float epsilon;
  } ka = {input_ptr, residual_ptr, weight_ptr, output_ptr, N, eps};
  return dispatch_respecting_batch(kh, grid_x, 1, 1, block_x, 1, 1, 0, &ka,
                                   (uint32_t)sizeof(ka), 1);
}

int hsa_direct_enqueue_gated_rms_norm(void* kh, uint32_t grid_x,
                                      uint32_t block_x, uint64_t input_ptr,
                                      uint64_t z_ptr, uint64_t weight_ptr,
                                      uint64_t output_ptr, int N, float eps,
                                      int act_is_sigmoid, int64_t z_tok_stride,
                                      int heads) {
  struct {
    uint64_t input, z, weight, output;
    int32_t N;
    float epsilon;
    int32_t act_is_sigmoid;
    int32_t _pad0;
    int64_t z_tok_stride;
    int32_t heads;
    int32_t _pad1;
  } ka = {input_ptr,      z_ptr,   weight_ptr, output_ptr, N, eps,
          act_is_sigmoid, 0,       z_tok_stride, heads,     0};
  return dispatch_respecting_batch(kh, grid_x, 1, 1, block_x, 1, 1, 0, &ka,
                                   (uint32_t)sizeof(ka), 1);
}

int hsa_direct_enqueue_mrope(void* kh, uint32_t grid_x, uint32_t block_x,
                             uint64_t q_ptr, uint64_t k_ptr, uint64_t cos_ptr,
                             uint64_t sin_ptr, int num_tokens, int n_qh,
                             int n_kh, int hd, int rd, int sec_t, int sec_h,
                             int sec_w, int is_interleaved, int is_neox_style) {
  struct {
    uint64_t q, k, cos, sin;
    int32_t num_tokens, n_qh, n_kh, hd, rd, sec_t, sec_h, sec_w;
    int32_t is_interleaved, is_neox_style;
  } ka = {q_ptr, k_ptr, cos_ptr, sin_ptr, num_tokens, n_qh,  n_kh,
          hd,    rd,    sec_t,   sec_h,   sec_w,      is_interleaved,
          is_neox_style};
  return dispatch_respecting_batch(kh, grid_x, 1, 1, block_x, 1, 1, 0, &ka,
                                   (uint32_t)sizeof(ka), 1);
}

int hsa_direct_enqueue_moe_quant(void* kh, uint32_t grid_x, uint64_t x_ptr,
                                 int64_t x_stride, uint64_t a_ptr,
                                 uint64_t a_scale_ptr, uint64_t asum_ptr,
                                 int size_m, int size_k, int group_size) {
  struct {
    uint64_t x;
    int64_t x_stride;
    uint64_t a, a_scale, asum;
    int32_t size_m, size_k, group_size;
    int32_t _pad0;
  } ka = {x_ptr, x_stride, a_ptr, a_scale_ptr, asum_ptr, size_m, size_k, group_size, 0};
  return dispatch_respecting_batch(kh, grid_x, 1, 1, 256, 1, 1, 0, &ka,
                                   (uint32_t)sizeof(ka), 1);
}

int hsa_direct_enqueue_moe_gemm(
    void* kh, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t block_x,
    uint32_t lds_bytes, uint64_t a_ptr, uint64_t a_scale_ptr,
    uint64_t a_sum_ptr, uint64_t w_ptr, uint64_t qzeros_ptr,
    uint64_t scales_ptr, uint64_t c_ptr, uint64_t topk_weights_ptr,
    uint64_t sorted_token_ids_ptr, uint64_t expert_ids_ptr,
    uint64_t num_tokens_post_padded_ptr, int size_m, int size_n, int size_k,
    int top_k, int zero_offset, int mul_topk_weight, int output_topk,
    int k_block, int n_tile) {
  struct {
    uint64_t a, a_scale, a_sum, w, qzeros, scales, c, topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_padded;
    int32_t size_m, size_n, size_k, top_k, zero_offset, mul_topk_weight,
        output_topk, k_block, n_tile;
    int32_t _pad0;
  } ka = {a_ptr,
          a_scale_ptr,
          a_sum_ptr,
          w_ptr,
          qzeros_ptr,
          scales_ptr,
          c_ptr,
          topk_weights_ptr,
          sorted_token_ids_ptr,
          expert_ids_ptr,
          num_tokens_post_padded_ptr,
          size_m,
          size_n,
          size_k,
          top_k,
          zero_offset,
          mul_topk_weight,
          output_topk,
          k_block,
          n_tile,
          0};
  return dispatch_respecting_batch(kh, gx, gy, gz, block_x, 1, 1, lds_bytes,
                                   &ka, (uint32_t)sizeof(ka), 1);
}

uint64_t hsa_direct_alloc_vram(size_t size) {
  if (!g_hsa.initialized || !g_hsa.has_vram_pool) return 0;
  void* ptr = NULL;
  if (g_hsa.pool_alloc(g_hsa.vram_pool, size, 0, &ptr) != HSA_STATUS_SUCCESS)
    return 0;
  return (uint64_t)(uintptr_t)ptr;
}
