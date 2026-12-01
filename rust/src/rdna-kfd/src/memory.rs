// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//! KFD GPUVM aperture allocator + VRAM/GTT/doorbell mmap manager.

use std::os::raw::{c_int, c_void};
use std::ptr;

use crate::ioctl::{
    AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, AMDKFD_IOC_FREE_MEMORY_OF_GPU, AMDKFD_IOC_MAP_MEMORY_TO_GPU,
    AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
    KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE, KFD_IOC_ALLOC_MEM_FLAGS_GTT,
    KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE, KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC,
    KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED, KFD_IOC_ALLOC_MEM_FLAGS_USERPTR,
    KFD_IOC_ALLOC_MEM_FLAGS_VRAM, KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE, KfdIoctlAllocMemoryOfGpuArgs,
    KfdIoctlFreeMemoryOfGpuArgs, KfdIoctlMapMemoryToGpuArgs, KfdIoctlUnmapMemoryFromGpuArgs,
    kfd_ioctl,
};

#[derive(Debug)]
pub struct KfdBuffer {
    pub va: u64,
    pub size: u64,
    pub handle: u64,
    pub host_ptr: *mut u8,
    pub is_vram: bool,
}

unsafe impl Send for KfdBuffer {}
unsafe impl Sync for KfdBuffer {}

pub struct GpuAllocator {
    pub kfd_fd: c_int,
    pub drm_fd: c_int,
    pub gpu_id: u32,
    pub gpuvm_base: u64,
    pub gpuvm_limit: u64,
}

impl GpuAllocator {
    pub fn new(
        kfd_fd: c_int,
        drm_fd: c_int,
        gpu_id: u32,
        gpuvm_base: u64,
        gpuvm_limit: u64,
    ) -> Self {
        Self {
            kfd_fd,
            drm_fd,
            gpu_id,
            gpuvm_base,
            gpuvm_limit,
        }
    }

    fn reserve_va(&self, aligned_size: u64) -> Result<u64, String> {
        let p = unsafe {
            libc::mmap(
                ptr::null_mut(),
                aligned_size as usize,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(format!(
                "reserve_va mmap failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let va = p as u64;
        if va < self.gpuvm_base || va.saturating_add(aligned_size) > self.gpuvm_limit {
            unsafe { libc::munmap(p, aligned_size as usize) };
            return Err(format!("Reserved VA 0x{va:x} outside GPUVM aperture"));
        }
        Ok(va)
    }

    pub fn alloc_vram(&mut self, size: u64, host_map: bool) -> Result<KfdBuffer, String> {
        let aligned = (size.max(4096) + 0xfff) & !0xfff;
        let va = self.reserve_va(aligned)?;
        let flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
            | if host_map {
                KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC
            } else {
                0
            };

        let mut args = KfdIoctlAllocMemoryOfGpuArgs {
            va_addr: va,
            size: aligned,
            handle: 0,
            mmap_offset: 0,
            gpu_id: self.gpu_id,
            flags,
        };
        if let Err(e) = unsafe { kfd_ioctl(self.kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &mut args) }
        {
            unsafe { libc::munmap(va as *mut c_void, aligned as usize) };
            return Err(e);
        }

        let mut devs = [self.gpu_id];
        let mut map = KfdIoctlMapMemoryToGpuArgs {
            handle: args.handle,
            device_ids_array_ptr: devs.as_mut_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        unsafe { kfd_ioctl(self.kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut map)? };

        let host_ptr = if host_map {
            let p = unsafe {
                libc::mmap(
                    va as *mut c_void,
                    aligned as usize,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    self.drm_fd,
                    args.mmap_offset as libc::off_t,
                )
            };
            if p == libc::MAP_FAILED {
                return Err(format!(
                    "BAR1 VRAM mmap failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            p as *mut u8
        } else {
            ptr::null_mut()
        };

        Ok(KfdBuffer {
            va,
            size: aligned,
            handle: args.handle,
            host_ptr,
            is_vram: true,
        })
    }

    pub fn alloc_gtt_coherent(&mut self, size: u64) -> Result<KfdBuffer, String> {
        let aligned = (size.max(4096) + 0xfff) & !0xfff;
        let va = self.reserve_va(aligned)?;
        let flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;

        let mut args = KfdIoctlAllocMemoryOfGpuArgs {
            va_addr: va,
            size: aligned,
            handle: 0,
            mmap_offset: 0,
            gpu_id: self.gpu_id,
            flags,
        };
        if let Err(e) = unsafe { kfd_ioctl(self.kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &mut args) }
        {
            unsafe { libc::munmap(va as *mut c_void, aligned as usize) };
            return Err(e);
        }

        let mut devs = [self.gpu_id];
        let mut map = KfdIoctlMapMemoryToGpuArgs {
            handle: args.handle,
            device_ids_array_ptr: devs.as_mut_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        unsafe { kfd_ioctl(self.kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut map)? };

        let p = unsafe {
            libc::mmap(
                va as *mut c_void,
                aligned as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                self.drm_fd,
                args.mmap_offset as libc::off_t,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(format!(
                "GTT mmap failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        unsafe { ptr::write_bytes(p as *mut u8, 0, aligned as usize) };

        Ok(KfdBuffer {
            va,
            size: aligned,
            handle: args.handle,
            host_ptr: p as *mut u8,
            is_vram: false,
        })
    }

    pub fn alloc_userptr(&mut self, size: u64) -> Result<KfdBuffer, String> {
        let aligned = (size.max(4096) + 0xfff) & !0xfff;
        let reserve_sz = aligned + 0x20_0000;
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                reserve_sz as usize,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(format!(
                "alloc_userptr reserve mmap failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let va = ((raw as u64) + 0x1f_ffff) & !0x1f_ffff;
        let tail = (raw as u64 + reserve_sz) - (va + aligned);
        if va > raw as u64 {
            unsafe { libc::munmap(raw, (va - raw as u64) as usize) };
        }
        if tail > 0 {
            unsafe { libc::munmap((va + aligned) as *mut c_void, tail as usize) };
        }
        if va < self.gpuvm_base || va.saturating_add(aligned) > self.gpuvm_limit {
            unsafe { libc::munmap(va as *mut c_void, aligned as usize) };
            return Err(format!("USERPTR VA 0x{va:x} outside GPUVM aperture"));
        }

        let p = unsafe {
            libc::mmap(
                va as *mut c_void,
                aligned as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            unsafe { libc::munmap(va as *mut c_void, aligned as usize) };
            return Err(format!(
                "alloc_userptr MAP_FIXED failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        unsafe { ptr::write_bytes(p as *mut u8, 0, aligned as usize) };

        let flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;

        let mut args = KfdIoctlAllocMemoryOfGpuArgs {
            va_addr: va,
            size: aligned,
            handle: 0,
            mmap_offset: va,
            gpu_id: self.gpu_id,
            flags,
        };
        if let Err(e) = unsafe { kfd_ioctl(self.kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &mut args) }
        {
            unsafe { libc::munmap(va as *mut c_void, aligned as usize) };
            return Err(e);
        }

        let mut devs = [self.gpu_id];
        let mut map = KfdIoctlMapMemoryToGpuArgs {
            handle: args.handle,
            device_ids_array_ptr: devs.as_mut_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        unsafe { kfd_ioctl(self.kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut map)? };

        Ok(KfdBuffer {
            va,
            size: aligned,
            handle: args.handle,
            host_ptr: p as *mut u8,
            is_vram: false,
        })
    }

    pub fn free_buffer(&self, buf: &KfdBuffer) {
        let mut devs = [self.gpu_id];
        let mut unmap = KfdIoctlUnmapMemoryFromGpuArgs {
            handle: buf.handle,
            device_ids_array_ptr: devs.as_mut_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        let _ = unsafe { kfd_ioctl(self.kfd_fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &mut unmap) };
        let mut free_args = KfdIoctlFreeMemoryOfGpuArgs { handle: buf.handle };
        let _ = unsafe { kfd_ioctl(self.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut free_args) };
        unsafe { libc::munmap(buf.va as *mut c_void, buf.size as usize) };
    }
}
