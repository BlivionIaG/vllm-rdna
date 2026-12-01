// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//! Exact Linux `/dev/kfd` UAPI ioctl constants and `#[repr(C)]` structs
//! verified against `/usr/include/linux/kfd_ioctl.h` (kernel 7.1.7).

#![allow(non_camel_case_types, dead_code)]

use std::os::raw::c_int;

pub const KFD_IOC_QUEUE_TYPE_COMPUTE_AQL: u32 = 0x2;
pub const KFD_MAX_QUEUE_PERCENTAGE: u32 = 100;
pub const KFD_MAX_QUEUE_PRIORITY: u32 = 15;

pub const KFD_IOC_ALLOC_MEM_FLAGS_VRAM: u32 = 1 << 0;
pub const KFD_IOC_ALLOC_MEM_FLAGS_GTT: u32 = 1 << 1;
pub const KFD_IOC_ALLOC_MEM_FLAGS_USERPTR: u32 = 1 << 2;
pub const KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL: u32 = 1 << 3;
pub const KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP: u32 = 1 << 4;
pub const KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE: u32 = 1 << 31;
pub const KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE: u32 = 1 << 30;
pub const KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC: u32 = 1 << 29;
pub const KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE: u32 = 1 << 28;
pub const KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM: u32 = 1 << 27;
pub const KFD_IOC_ALLOC_MEM_FLAGS_COHERENT: u32 = 1 << 26;
pub const KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED: u32 = 1 << 25;

// Verified ioctl numbers on x86_64 Linux 7.1.7
pub const AMDKFD_IOC_GET_VERSION: libc::c_ulong = 0x8008_4b01;
pub const AMDKFD_IOC_CREATE_QUEUE: libc::c_ulong = 0xc060_4b02;
pub const AMDKFD_IOC_DESTROY_QUEUE: libc::c_ulong = 0xc008_4b03;
pub const AMDKFD_IOC_SET_MEMORY_POLICY: libc::c_ulong = 0x4020_4b04;
pub const AMDKFD_IOC_SET_SCRATCH_BACKING_VA: libc::c_ulong = 0xc010_4b11;
pub const AMDKFD_IOC_SET_TRAP_HANDLER: libc::c_ulong = 0x4018_4b13;
pub const AMDKFD_IOC_GET_PROCESS_APERTURES_NEW: libc::c_ulong = 0xc010_4b14;
pub const AMDKFD_IOC_ACQUIRE_VM: libc::c_ulong = 0x4008_4b15;
pub const AMDKFD_IOC_ALLOC_MEMORY_OF_GPU: libc::c_ulong = 0xc028_4b16;
pub const AMDKFD_IOC_FREE_MEMORY_OF_GPU: libc::c_ulong = 0x4008_4b17;
pub const AMDKFD_IOC_MAP_MEMORY_TO_GPU: libc::c_ulong = 0xc018_4b18;
pub const AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: libc::c_ulong = 0xc018_4b19;

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdIoctlGetVersionArgs {
    pub major_version: u32,
    pub minor_version: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdProcessDeviceApertures {
    pub lds_base: u64,
    pub lds_limit: u64,
    pub scratch_base: u64,
    pub scratch_limit: u64,
    pub gpuvm_base: u64,
    pub gpuvm_limit: u64,
    pub gpu_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdIoctlGetProcessAperturesNewArgs {
    pub kfd_process_device_apertures_ptr: u64,
    pub num_of_nodes: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdIoctlAcquireVmArgs {
    pub drm_fd: u32,
    pub gpu_id: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdIoctlAllocMemoryOfGpuArgs {
    pub va_addr: u64,
    pub size: u64,
    pub handle: u64,
    pub mmap_offset: u64,
    pub gpu_id: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdIoctlFreeMemoryOfGpuArgs {
    pub handle: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdIoctlMapMemoryToGpuArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdIoctlUnmapMemoryFromGpuArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdIoctlCreateQueueArgs {
    pub ring_base_address: u64,
    pub write_pointer_address: u64,
    pub read_pointer_address: u64,
    pub doorbell_offset: u64,
    pub ring_size: u32,
    pub gpu_id: u32,
    pub queue_type: u32,
    pub queue_percentage: u32,
    pub queue_priority: u32,
    pub queue_id: u32,
    pub eop_buffer_address: u64,
    pub eop_buffer_size: u64,
    pub ctx_save_restore_address: u64,
    pub ctx_save_restore_size: u32,
    pub ctl_stack_size: u32,
    pub sdma_engine_id: u32,
    pub metadata_ring_size: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdIoctlDestroyQueueArgs {
    pub queue_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdIoctlSetMemoryPolicyArgs {
    pub alternate_aperture_base: u64,
    pub alternate_aperture_size: u64,
    pub gpu_id: u32,
    pub default_policy: u32,
    pub alternate_policy: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdIoctlSetScratchBackingVaArgs {
    pub va_addr: u64,
    pub gpu_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KfdIoctlSetTrapHandlerArgs {
    pub tba_addr: u64,
    pub tma_addr: u64,
    pub gpu_id: u32,
    pub pad: u32,
}

pub unsafe fn kfd_ioctl<T>(fd: c_int, req: libc::c_ulong, arg: &mut T) -> Result<(), String> {
    let rc = unsafe { libc::ioctl(fd, req, arg as *mut T) };
    if rc < 0 {
        let err = std::io::Error::last_os_error();
        Err(format!("ioctl(0x{req:x}) failed: {err}"))
    } else {
        Ok(())
    }
}

// Compile-time ABI size assertions matching kfd_probe.c on Linux 7.1.7.
const _: () = {
    assert!(std::mem::size_of::<KfdIoctlGetVersionArgs>() == 8);
    assert!(std::mem::size_of::<KfdProcessDeviceApertures>() == 56);
    assert!(std::mem::size_of::<KfdIoctlGetProcessAperturesNewArgs>() == 16);
    assert!(std::mem::size_of::<KfdIoctlAcquireVmArgs>() == 8);
    assert!(std::mem::size_of::<KfdIoctlAllocMemoryOfGpuArgs>() == 40);
    assert!(std::mem::size_of::<KfdIoctlFreeMemoryOfGpuArgs>() == 8);
    assert!(std::mem::size_of::<KfdIoctlMapMemoryToGpuArgs>() == 24);
    assert!(std::mem::size_of::<KfdIoctlCreateQueueArgs>() == 96);
    assert!(std::mem::size_of::<KfdIoctlSetTrapHandlerArgs>() == 24);
};
