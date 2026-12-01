// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//! Direct `/dev/kfd` user-mode AQL queue, doorbell ring, and completion signal.

use std::ffi::CString;
use std::os::raw::{c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering, fence};

use crate::elf::{LoadedCodeObject, LoadedKernelInfo, load_hsaco_to_vram};
use crate::ioctl::{
    AMDKFD_IOC_ACQUIRE_VM, AMDKFD_IOC_CREATE_QUEUE, AMDKFD_IOC_DESTROY_QUEUE,
    AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, AMDKFD_IOC_GET_VERSION, AMDKFD_IOC_SET_MEMORY_POLICY,
    AMDKFD_IOC_SET_SCRATCH_BACKING_VA, AMDKFD_IOC_SET_TRAP_HANDLER, KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
    KFD_MAX_QUEUE_PERCENTAGE, KfdIoctlAcquireVmArgs, KfdIoctlCreateQueueArgs,
    KfdIoctlDestroyQueueArgs, KfdIoctlGetProcessAperturesNewArgs, KfdIoctlGetVersionArgs,
    KfdIoctlSetMemoryPolicyArgs, KfdIoctlSetScratchBackingVaArgs, KfdIoctlSetTrapHandlerArgs,
    KfdProcessDeviceApertures, kfd_ioctl,
};
use crate::memory::{GpuAllocator, KfdBuffer};
use crate::topology::{KfdGpuNode, pick_idle_gpu};

const HSA_PACKET_TYPE_KERNEL_DISPATCH: u16 = 2;
const HSA_PACKET_HEADER_BARRIER_SHIFT: u16 = 8;
const HSA_PACKET_HEADER_SCACQUIRE_SHIFT: u16 = 9;
const HSA_PACKET_HEADER_SCRELEASE_SHIFT: u16 = 11;
const HSA_FENCE_SCOPE_SYSTEM: u16 = 2;

const QUEUE_PACKETS: u32 = 4096;
const RING_BYTES: u64 = (QUEUE_PACKETS as u64) * 64; // 0x40000
const KERNARG_RING_BYTES: u64 = 16 * 1024 * 1024;
// gfx1030 (72 CUs) CWSR + control stack sizes observed from KFD on kernel 7.1.7.
const CWSR_SIZE: u32 = 0x17ef000;
const CTL_STACK_SIZE: u32 = 0x7000;

#[repr(C, align(64))]
pub struct AqlDispatchPacket {
    pub header: u16,
    pub setup: u16,
    pub workgroup_size_x: u16,
    pub workgroup_size_y: u16,
    pub workgroup_size_z: u16,
    pub reserved0: u16,
    pub grid_size_x: u32,
    pub grid_size_y: u32,
    pub grid_size_z: u32,
    pub private_segment_size: u32,
    pub group_segment_size: u32,
    pub kernel_object: u64,
    pub kernarg_address: u64,
    pub reserved2: u64,
    pub completion_signal: u64,
}

#[repr(C, align(64))]
pub struct AmdSignal {
    pub kind: i64,
    pub value: i64,
    pub event_mailbox_ptr: u64,
    pub event_id: u32,
    pub reserved1: u32,
    pub start_ts: u64,
    pub end_ts: u64,
    pub queue_ptr: u64,
    pub reserved3: [u32; 2],
}

const _: () = {
    assert!(std::mem::size_of::<AqlDispatchPacket>() == 64);
    assert!(std::mem::size_of::<AmdSignal>() == 64);
};

pub struct KfdDevice {
    pub node: KfdGpuNode,
    pub kfd_fd: c_int,
    pub drm_fd: c_int,
    pub alloc: GpuAllocator,
    ring_buf: KfdBuffer,
    ctrl_buf: KfdBuffer,
    eop_buf: KfdBuffer,
    cwsr_buf: KfdBuffer,
    scratch_buf: KfdBuffer,
    trap_buf: KfdBuffer,
    kernarg_buf: KfdBuffer,
    signal_buf: KfdBuffer,
    doorbell_page: *mut c_void,
    doorbell_ptr: *mut u64,
    queue_id: u32,
    write_idx: u64,
    kernarg_pos: usize,
    pub code_objects: Vec<LoadedCodeObject>,
}

unsafe impl Send for KfdDevice {}

impl KfdDevice {
    pub fn open(target_bdf: Option<&str>) -> Result<Self, String> {
        let node = pick_idle_gpu(target_bdf)?;

        let kfd_path = CString::new("/dev/kfd").unwrap();
        let kfd_fd = unsafe { libc::open(kfd_path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if kfd_fd < 0 {
            return Err(format!(
                "open(/dev/kfd) failed: {}",
                std::io::Error::last_os_error()
            ));
        }

        let mut ver = KfdIoctlGetVersionArgs::default();
        unsafe { kfd_ioctl(kfd_fd, AMDKFD_IOC_GET_VERSION, &mut ver)? };

        let drm_path = CString::new(format!("/dev/dri/renderD{}", node.drm_render_minor)).unwrap();
        let drm_fd = unsafe { libc::open(drm_path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if drm_fd < 0 {
            unsafe { libc::close(kfd_fd) };
            return Err(format!(
                "open(/dev/dri/renderD{}) failed: {}",
                node.drm_render_minor,
                std::io::Error::last_os_error()
            ));
        }

        let mut ap_query = KfdIoctlGetProcessAperturesNewArgs {
            kfd_process_device_apertures_ptr: 0,
            num_of_nodes: 0,
            pad: 0,
        };
        unsafe { kfd_ioctl(kfd_fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &mut ap_query)? };
        if ap_query.num_of_nodes == 0 {
            return Err("KFD returned 0 process aperture nodes".to_string());
        }
        let mut apertures =
            vec![KfdProcessDeviceApertures::default(); ap_query.num_of_nodes as usize];
        let mut ap_args = KfdIoctlGetProcessAperturesNewArgs {
            kfd_process_device_apertures_ptr: apertures.as_mut_ptr() as u64,
            num_of_nodes: ap_query.num_of_nodes,
            pad: 0,
        };
        unsafe { kfd_ioctl(kfd_fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &mut ap_args)? };

        let mut acq = KfdIoctlAcquireVmArgs {
            drm_fd: drm_fd as u32,
            gpu_id: node.gpu_id,
        };
        unsafe { kfd_ioctl(kfd_fd, AMDKFD_IOC_ACQUIRE_VM, &mut acq)? };

        let mut mempol = KfdIoctlSetMemoryPolicyArgs {
            alternate_aperture_base: 0x20_0000,
            alternate_aperture_size: 0x7fff_ffe0_0000,
            gpu_id: node.gpu_id,
            default_policy: 1, // KFD_IOC_CACHE_POLICY_COHERENT
            alternate_policy: 0,
            pad: 0,
        };
        unsafe { kfd_ioctl(kfd_fd, AMDKFD_IOC_SET_MEMORY_POLICY, &mut mempol)? };

        let ap = apertures[..ap_args.num_of_nodes as usize]
            .iter()
            .find(|a| a.gpu_id == node.gpu_id)
            .copied()
            .ok_or_else(|| format!("No aperture entry for gpu_id {}", node.gpu_id))?;

        let mut alloc =
            GpuAllocator::new(kfd_fd, drm_fd, node.gpu_id, ap.gpuvm_base, ap.gpuvm_limit);

        let ring_buf = alloc.alloc_userptr(RING_BYTES)?;
        let ctrl_buf = alloc.alloc_userptr(4096)?;
        let eop_buf = alloc.alloc_vram(4096, false)?;
        let cwsr_buf = alloc.alloc_userptr(0x1801000)?;
        let scratch_buf = alloc.alloc_userptr(4096)?;
        let trap_buf = alloc.alloc_userptr(4096)?;
        let kernarg_buf = alloc.alloc_userptr(KERNARG_RING_BYTES)?;
        let signal_buf = alloc.alloc_userptr(4096)?;

        // Write minimal s_endpgm trap handler (`0xbf810000`) at trap_buf[0].
        unsafe { ptr::write_volatile(trap_buf.host_ptr as *mut u32, 0xbf81_0000u32) };

        let mut scratch_args = KfdIoctlSetScratchBackingVaArgs {
            va_addr: scratch_buf.va >> 16,
            gpu_id: node.gpu_id,
            pad: 0,
        };
        unsafe { kfd_ioctl(kfd_fd, AMDKFD_IOC_SET_SCRATCH_BACKING_VA, &mut scratch_args)? };

        let mut trap_args = KfdIoctlSetTrapHandlerArgs {
            tba_addr: trap_buf.va,
            tma_addr: 0,
            gpu_id: node.gpu_id,
            pad: 0,
        };
        unsafe { kfd_ioctl(kfd_fd, AMDKFD_IOC_SET_TRAP_HANDLER, &mut trap_args)? };

        let sig = unsafe { &mut *(signal_buf.host_ptr as *mut AmdSignal) };
        sig.kind = 1; // AMD_SIGNAL_KIND_USER
        sig.value = 1;

        // Populate amd_queue_t fields at ctrl_buf + 0x00 before CREATE_QUEUE.
        // MEC locates amd_queue_t via (read_pointer_address - read_dispatch_id_field_base_byte_offset).
        let base = ctrl_buf.host_ptr;
        unsafe {
            ptr::write_volatile(base.add(0x00) as *mut u64, 0x0000_0001_0000_0000u64); // type=0 (MULTI), features=1 (KERNEL_DISPATCH)
            ptr::write_volatile(base.add(0x08) as *mut u64, ring_buf.va);
            ptr::write_volatile(base.add(0x10) as *mut u64, 0); // doorbell_signal filled by driver/user
            ptr::write_volatile(base.add(0x18) as *mut u32, QUEUE_PACKETS);
            ptr::write_volatile(base.add(0x20) as *mut u64, 1); // id
            ptr::write_volatile(base.add(0x38) as *mut u64, 0); // write_dispatch_id
            ptr::write_volatile(base.add(0x40) as *mut u32, (ap.lds_base >> 32) as u32);
            ptr::write_volatile(base.add(0x44) as *mut u32, (ap.scratch_base >> 32) as u32);
            ptr::write_volatile(base.add(0x48) as *mut u32, 71); // max_cu_id (72 CUs on gfx1030)
            ptr::write_volatile(base.add(0x4c) as *mut u32, 31); // max_wave_id
            ptr::write_volatile(base.add(0x80) as *mut u64, 0); // read_dispatch_id
            ptr::write_volatile(base.add(0x88) as *mut u32, 0x80); // read_dispatch_id_field_base_byte_offset
            ptr::write_volatile(base.add(0x8c) as *mut u32, 0); // compute_tmpring_size
            let srd = base.add(0x90) as *mut u32;
            ptr::write_volatile(srd.add(0), 0x0000_0000);
            ptr::write_volatile(srd.add(1), 0x8000_0000);
            ptr::write_volatile(srd.add(2), 0x0000_0000);
            ptr::write_volatile(srd.add(3), 0x2181_4fac);
            ptr::write_volatile(base.add(0xb4) as *mut u32, 2); // AMD_QUEUE_PROPERTIES_IS_PTR64
            ptr::write_volatile(base.add(0xc0) as *mut u64, 0); // queue_inactive_signal
            fence(Ordering::SeqCst);
        }

        let wptr_va = ctrl_buf.va + 0x38;
        let rptr_va = ctrl_buf.va + 0x80;

        let mut cq = KfdIoctlCreateQueueArgs {
            ring_base_address: ring_buf.va,
            write_pointer_address: wptr_va,
            read_pointer_address: rptr_va,
            doorbell_offset: 0,
            ring_size: RING_BYTES as u32,
            gpu_id: node.gpu_id,
            queue_type: KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
            queue_percentage: KFD_MAX_QUEUE_PERCENTAGE,
            queue_priority: 7,
            queue_id: 0,
            eop_buffer_address: eop_buf.va,
            eop_buffer_size: 4096,
            ctx_save_restore_address: cwsr_buf.va,
            ctx_save_restore_size: CWSR_SIZE,
            ctl_stack_size: CTL_STACK_SIZE,
            sdma_engine_id: 0,
            metadata_ring_size: 0,
        };
        unsafe { kfd_ioctl(kfd_fd, AMDKFD_IOC_CREATE_QUEUE, &mut cq)? };

        let db_page_off = cq.doorbell_offset & !0x1fffu64;
        let db_byte_off = (cq.doorbell_offset & 0x1fffu64) as usize;
        let doorbell_page = unsafe {
            libc::mmap(
                ptr::null_mut(),
                8192,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                kfd_fd,
                db_page_off as libc::off_t,
            )
        };
        if doorbell_page == libc::MAP_FAILED {
            return Err(format!(
                "doorbell mmap failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let doorbell_ptr = unsafe { (doorbell_page as *mut u8).add(db_byte_off) as *mut u64 };

        Ok(Self {
            node,
            kfd_fd,
            drm_fd,
            alloc,
            ring_buf,
            ctrl_buf,
            eop_buf,
            cwsr_buf,
            scratch_buf,
            trap_buf,
            kernarg_buf,
            signal_buf,
            doorbell_page,
            doorbell_ptr,
            queue_id: cq.queue_id,
            write_idx: 0,
            kernarg_pos: 0,
            code_objects: Vec::new(),
        })
    }

    pub fn load_hsaco(
        &mut self,
        path: &str,
        kernel_name: &str,
    ) -> Result<LoadedKernelInfo, String> {
        let co = load_hsaco_to_vram(&mut self.alloc, path)?;
        let info = co
            .kernels
            .get(kernel_name)
            .cloned()
            .ok_or_else(|| format!("Kernel {kernel_name} not found in {path}"))?;
        self.code_objects.push(co);
        Ok(info)
    }

    fn alloc_kernarg(&mut self, size: usize) -> (u64, *mut u8) {
        let aligned = (size + 63) & !63;
        if self.kernarg_pos + aligned > KERNARG_RING_BYTES as usize {
            self.kernarg_pos = 0;
        }
        let off = self.kernarg_pos;
        self.kernarg_pos += aligned;
        let va = self.kernarg_buf.va + off as u64;
        let ptr = unsafe { self.kernarg_buf.host_ptr.add(off) };
        (va, ptr)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue(
        &mut self,
        k: &LoadedKernelInfo,
        grid_blocks: [u32; 3],
        block_dim: [u32; 3],
        dynamic_lds: u32,
        kernargs: &[u8],
        barrier: bool,
        attach_signal: bool,
    ) -> Result<(), String> {
        let alloc_sz = (k.kernarg_segment_size as usize).max(kernargs.len()).max(256);
        let (ka_va, ka_ptr) = self.alloc_kernarg(alloc_sz);
        unsafe {
            ptr::write_bytes(ka_ptr, 0, alloc_sz);
            if !kernargs.is_empty() {
                ptr::copy_nonoverlapping(kernargs.as_ptr(), ka_ptr, kernargs.len());
            }
            if let Some(hid_off) = k.hidden_offset {
                let h = hid_off as usize;
                if h + 66 <= alloc_sz {
                    let bc = ka_ptr.add(h) as *mut u32;
                    ptr::write(bc.add(0), grid_blocks[0]);
                    ptr::write(bc.add(1), grid_blocks[1]);
                    ptr::write(bc.add(2), grid_blocks[2]);
                    let gs = ka_ptr.add(h + 12) as *mut u16;
                    ptr::write(gs.add(0), block_dim[0] as u16);
                    ptr::write(gs.add(1), block_dim[1] as u16);
                    ptr::write(gs.add(2), block_dim[2] as u16);
                    let dims: u16 = if grid_blocks[2] > 1 || block_dim[2] > 1 {
                        3
                    } else if grid_blocks[1] > 1 || block_dim[1] > 1 {
                        2
                    } else {
                        1
                    };
                    ptr::write(ka_ptr.add(h + 64) as *mut u16, dims);
                }
            }
        }

        loop {
            let rptr = unsafe {
                let rp = self.ctrl_buf.host_ptr.add(0x80) as *const AtomicU64;
                (*rp).load(Ordering::Acquire)
            };
            if self.write_idx.wrapping_sub(rptr) < QUEUE_PACKETS as u64 {
                break;
            }
            std::hint::spin_loop();
        }

        let idx = self.write_idx;
        self.write_idx += 1;
        let slot = (idx & ((QUEUE_PACKETS - 1) as u64)) as usize;
        let pkt = unsafe { &mut *(self.ring_buf.host_ptr as *mut AqlDispatchPacket).add(slot) };

        let dims: u16 = if grid_blocks[2] > 1 || block_dim[2] > 1 {
            3
        } else if grid_blocks[1] > 1 || block_dim[1] > 1 {
            2
        } else {
            1
        };

        pkt.setup = dims;
        pkt.workgroup_size_x = block_dim[0] as u16;
        pkt.workgroup_size_y = block_dim[1] as u16;
        pkt.workgroup_size_z = block_dim[2] as u16;
        pkt.reserved0 = 0;
        pkt.grid_size_x = grid_blocks[0] * block_dim[0];
        pkt.grid_size_y = grid_blocks[1] * block_dim[1];
        pkt.grid_size_z = grid_blocks[2] * block_dim[2];
        pkt.private_segment_size = k.private_segment_fixed_size;
        pkt.group_segment_size = k.group_segment_fixed_size + dynamic_lds;
        pkt.kernel_object = k.kernel_object;
        pkt.kernarg_address = ka_va;
        pkt.reserved2 = 0;

        if attach_signal {
            let sig = unsafe { &*(self.signal_buf.host_ptr as *const AmdSignal) };
            let val_ptr = &sig.value as *const i64 as *const AtomicU64;
            unsafe { (*val_ptr).store(1, Ordering::Release) };
            pkt.completion_signal = self.signal_buf.va;
        } else {
            pkt.completion_signal = 0;
        }

        let mut header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
        if barrier {
            header |= 1u16 << HSA_PACKET_HEADER_BARRIER_SHIFT;
        }
        header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_SHIFT;
        header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_SHIFT;

        unsafe {
            let hdr_ptr = &pkt.header as *const u16 as *const AtomicU16;
            (*hdr_ptr).store(header, Ordering::Release);
        }
        Ok(())
    }

    pub fn submit_and_wait(&self) -> Result<(), String> {
        if self.write_idx == 0 {
            return Ok(());
        }
        let dispatch_idx = self.write_idx - 1;
        // Write wptr (packet count) + ring hardware doorbell (0-based packet index)
        unsafe {
            let wp = self.ctrl_buf.host_ptr.add(0x38) as *const AtomicU64;
            (*wp).store(self.write_idx, Ordering::Release);
            fence(Ordering::SeqCst);
            ptr::write_volatile(self.doorbell_ptr, dispatch_idx);
        }

        let sig = unsafe { &*(self.signal_buf.host_ptr as *const AmdSignal) };
        let val_ptr = &sig.value as *const i64 as *const AtomicU64;
        let start = std::time::Instant::now();
        loop {
            if unsafe { (*val_ptr).load(Ordering::Acquire) } == 0 {
                return Ok(());
            }
            if start.elapsed().as_secs() >= 10 {
                let rptr = unsafe {
                    let rp = self.ctrl_buf.host_ptr.add(0x80) as *const AtomicU64;
                    (*rp).load(Ordering::Acquire)
                };
                return Err(format!(
                    "KFD AQL completion timeout (wptr={}, rptr={rptr}, signal={})",
                    self.write_idx,
                    unsafe { (*val_ptr).load(Ordering::Relaxed) }
                ));
            }
            std::hint::spin_loop();
        }
    }
}

impl Drop for KfdDevice {
    fn drop(&mut self) {
        let mut dq = KfdIoctlDestroyQueueArgs {
            queue_id: self.queue_id,
            pad: 0,
        };
        let _ = unsafe { kfd_ioctl(self.kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &mut dq) };
        if !self.doorbell_page.is_null() {
            unsafe { libc::munmap(self.doorbell_page, 8192) };
        }
        for co in &self.code_objects {
            self.alloc.free_buffer(&co.buffer);
        }
        self.alloc.free_buffer(&self.signal_buf);
        self.alloc.free_buffer(&self.kernarg_buf);
        self.alloc.free_buffer(&self.trap_buf);
        self.alloc.free_buffer(&self.scratch_buf);
        self.alloc.free_buffer(&self.cwsr_buf);
        self.alloc.free_buffer(&self.eop_buf);
        self.alloc.free_buffer(&self.ctrl_buf);
        self.alloc.free_buffer(&self.ring_buf);
        unsafe {
            libc::close(self.drm_fd);
            libc::close(self.kfd_fd);
        }
    }
}
