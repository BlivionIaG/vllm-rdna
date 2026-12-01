// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//! C ABI exported as `libvllm_rdna_kfd.so` for Python / vLLM integration.

use std::collections::HashMap;
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;
use std::sync::Mutex;

use crate::aql::KfdDevice;
use crate::elf::LoadedKernelInfo;
use crate::memory::KfdBuffer;

struct KfdState {
    dev: KfdDevice,
    bufs: HashMap<u64, KfdBuffer>,
    kernels: Vec<Box<LoadedKernelInfo>>,
}

static STATE: Mutex<Option<KfdState>> = Mutex::new(None);

#[unsafe(no_mangle)]
pub extern "C" fn kfd_direct_init(pci_bdf_or_null: *const c_char) -> c_int {
    let bdf = if pci_bdf_or_null.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(pci_bdf_or_null).to_str().ok() }
    };
    let mut guard = STATE.lock().unwrap();
    if guard.is_some() {
        return 0;
    }
    match KfdDevice::open(bdf) {
        Ok(dev) => {
            *guard = Some(KfdState {
                dev,
                bufs: HashMap::new(),
                kernels: Vec::new(),
            });
            0
        }
        Err(e) => {
            eprintln!("kfd_direct_init: {e}");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kfd_direct_alloc(size: u64, _flags: u32) -> u64 {
    let mut guard = STATE.lock().unwrap();
    let Some(st) = guard.as_mut() else {
        return 0;
    };
    match st.dev.alloc.alloc_vram(size, true) {
        Ok(b) => {
            let va = b.va;
            st.bufs.insert(va, b);
            va
        }
        Err(e) => {
            eprintln!("kfd_direct_alloc: {e}");
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kfd_direct_free(va: u64) -> c_int {
    let mut guard = STATE.lock().unwrap();
    let Some(st) = guard.as_mut() else {
        return -1;
    };
    if let Some(b) = st.bufs.remove(&va) {
        st.dev.alloc.free_buffer(&b);
        0
    } else {
        -2
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kfd_direct_h2d(dst_va: u64, src: *const c_void, nbytes: u64) -> c_int {
    let guard = STATE.lock().unwrap();
    let Some(st) = guard.as_ref() else {
        return -1;
    };
    let Some(b) = st.bufs.get(&dst_va) else {
        return -2;
    };
    if b.host_ptr.is_null() || nbytes > b.size {
        return -3;
    }
    unsafe { ptr::copy_nonoverlapping(src as *const u8, b.host_ptr, nbytes as usize) };
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn kfd_direct_d2h(dst: *mut c_void, src_va: u64, nbytes: u64) -> c_int {
    let guard = STATE.lock().unwrap();
    let Some(st) = guard.as_ref() else {
        return -1;
    };
    let Some(b) = st.bufs.get(&src_va) else {
        return -2;
    };
    if b.host_ptr.is_null() || nbytes > b.size {
        return -3;
    }
    unsafe { ptr::copy_nonoverlapping(b.host_ptr, dst as *mut u8, nbytes as usize) };
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn kfd_direct_load_hsaco(
    hsaco_path: *const c_char,
    kernel_name: *const c_char,
) -> *const c_void {
    let path = unsafe { CStr::from_ptr(hsaco_path).to_string_lossy() };
    let kname = unsafe { CStr::from_ptr(kernel_name).to_string_lossy() };
    let mut guard = STATE.lock().unwrap();
    let Some(st) = guard.as_mut() else {
        return ptr::null();
    };
    match st.dev.load_hsaco(&path, &kname) {
        Ok(info) => {
            let b = Box::new(info);
            let p: *const LoadedKernelInfo = &*b;
            st.kernels.push(b);
            p as *const c_void
        }
        Err(e) => {
            eprintln!("kfd_direct_load_hsaco: {e}");
            ptr::null()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kfd_direct_enqueue(
    kh: *const c_void,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    lds_bytes: u32,
    kernarg_bytes: *const c_void,
    kernarg_len: u32,
    barrier: c_int,
    attach_signal: c_int,
) -> c_int {
    let mut guard = STATE.lock().unwrap();
    let Some(st) = guard.as_mut() else {
        return -1;
    };
    let k = unsafe { &*(kh as *const LoadedKernelInfo) };
    let ka = if kernarg_bytes.is_null() || kernarg_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(kernarg_bytes as *const u8, kernarg_len as usize) }
    };
    match st.dev.enqueue(
        k,
        [gx, gy, gz],
        [bx, by, bz],
        lds_bytes,
        ka,
        barrier != 0,
        attach_signal != 0,
    ) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("kfd_direct_enqueue: {e}");
            -2
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kfd_direct_submit_and_wait() -> c_int {
    let guard = STATE.lock().unwrap();
    let Some(st) = guard.as_ref() else {
        return -1;
    };
    match st.dev.submit_and_wait() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("kfd_direct_submit_and_wait: {e}");
            -2
        }
    }
}
