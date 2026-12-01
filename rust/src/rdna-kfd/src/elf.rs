// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//! Zero-dependency ELF64 + NT_AMDGPU_METADATA msgpack parser and VRAM loader for `.hsaco`.

use std::collections::HashMap;
use std::fs;
use std::ptr;

use crate::memory::{GpuAllocator, KfdBuffer};

const PT_LOAD: u32 = 1;
const PT_NOTE: u32 = 4;
const SHT_SYMTAB: u32 = 2;
const SHT_DYNSYM: u32 = 11;
const NT_AMDGPU_METADATA: u32 = 32;

#[derive(Clone, Debug)]
pub struct LoadedKernelInfo {
    pub name: String,
    pub kernel_object: u64,
    pub kernarg_segment_size: u32,
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub hidden_offset: Option<u32>,
}

pub struct LoadedCodeObject {
    pub buffer: KfdBuffer,
    pub kernels: HashMap<String, LoadedKernelInfo>,
}

#[derive(Clone, Debug)]
enum MpVal {
    Int(i64),
    Uint(u64),
    Str(String),
    Arr(Vec<MpVal>),
    Map(Vec<(String, MpVal)>),
    Other,
}

impl MpVal {
    fn as_u32(&self) -> Option<u32> {
        match self {
            MpVal::Uint(u) => Some(*u as u32),
            MpVal::Int(i) if *i >= 0 => Some(*i as u32),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            MpVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn get(&self, key: &str) -> Option<&MpVal> {
        if let MpVal::Map(entries) = self {
            for (k, v) in entries {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }
}

fn read_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn read_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn read_u64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        b[o],
        b[o + 1],
        b[o + 2],
        b[o + 3],
        b[o + 4],
        b[o + 5],
        b[o + 6],
        b[o + 7],
    ])
}

fn mp_decode(b: &[u8], pos: &mut usize) -> Result<MpVal, String> {
    if *pos >= b.len() {
        return Err("msgpack EOF".to_string());
    }
    let tag = b[*pos];
    *pos += 1;
    match tag {
        0x00..=0x7f => Ok(MpVal::Uint(tag as u64)),
        0xe0..=0xff => Ok(MpVal::Int((tag as i8) as i64)),
        0x80..=0x8f => mp_read_map(b, pos, (tag & 0x0f) as usize),
        0x90..=0x9f => mp_read_arr(b, pos, (tag & 0x0f) as usize),
        0xa0..=0xbf => mp_read_str(b, pos, (tag & 0x1f) as usize),
        0xc0 | 0xc2 | 0xc3 => Ok(MpVal::Other),
        0xc4 => {
            let n = b[*pos] as usize;
            *pos += 1 + n;
            Ok(MpVal::Other)
        }
        0xc5 => {
            let n = u16::from_be_bytes([b[*pos], b[*pos + 1]]) as usize;
            *pos += 2 + n;
            Ok(MpVal::Other)
        }
        0xcc => {
            let v = b[*pos] as u64;
            *pos += 1;
            Ok(MpVal::Uint(v))
        }
        0xcd => {
            let v = u16::from_be_bytes([b[*pos], b[*pos + 1]]) as u64;
            *pos += 2;
            Ok(MpVal::Uint(v))
        }
        0xce => {
            let v = u32::from_be_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]) as u64;
            *pos += 4;
            Ok(MpVal::Uint(v))
        }
        0xcf => {
            let v = u64::from_be_bytes(b[*pos..*pos + 8].try_into().unwrap());
            *pos += 8;
            Ok(MpVal::Uint(v))
        }
        0xd0 => {
            let v = (b[*pos] as i8) as i64;
            *pos += 1;
            Ok(MpVal::Int(v))
        }
        0xd1 => {
            let v = i16::from_be_bytes([b[*pos], b[*pos + 1]]) as i64;
            *pos += 2;
            Ok(MpVal::Int(v))
        }
        0xd2 => {
            let v = i32::from_be_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]) as i64;
            *pos += 4;
            Ok(MpVal::Int(v))
        }
        0xd3 => {
            let v = i64::from_be_bytes(b[*pos..*pos + 8].try_into().unwrap());
            *pos += 8;
            Ok(MpVal::Int(v))
        }
        0xd9 => {
            let n = b[*pos] as usize;
            *pos += 1;
            mp_read_str(b, pos, n)
        }
        0xda => {
            let n = u16::from_be_bytes([b[*pos], b[*pos + 1]]) as usize;
            *pos += 2;
            mp_read_str(b, pos, n)
        }
        0xdc => {
            let n = u16::from_be_bytes([b[*pos], b[*pos + 1]]) as usize;
            *pos += 2;
            mp_read_arr(b, pos, n)
        }
        0xdd => {
            let n = u32::from_be_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]) as usize;
            *pos += 4;
            mp_read_arr(b, pos, n)
        }
        0xde => {
            let n = u16::from_be_bytes([b[*pos], b[*pos + 1]]) as usize;
            *pos += 2;
            mp_read_map(b, pos, n)
        }
        0xdf => {
            let n = u32::from_be_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]) as usize;
            *pos += 4;
            mp_read_map(b, pos, n)
        }
        other => Err(format!("Unsupported msgpack tag 0x{other:02x}")),
    }
}

fn mp_read_str(b: &[u8], pos: &mut usize, n: usize) -> Result<MpVal, String> {
    let s = String::from_utf8_lossy(&b[*pos..*pos + n]).into_owned();
    *pos += n;
    Ok(MpVal::Str(s))
}

fn mp_read_arr(b: &[u8], pos: &mut usize, n: usize) -> Result<MpVal, String> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(mp_decode(b, pos)?);
    }
    Ok(MpVal::Arr(v))
}

fn mp_read_map(b: &[u8], pos: &mut usize, n: usize) -> Result<MpVal, String> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let k = mp_decode(b, pos)?;
        let ks = k.as_str().unwrap_or("").to_string();
        let val = mp_decode(b, pos)?;
        v.push((ks, val));
    }
    Ok(MpVal::Map(v))
}

pub fn load_hsaco_to_vram(
    alloc: &mut GpuAllocator,
    path: &str,
) -> Result<LoadedCodeObject, String> {
    let bytes = fs::read(path).map_err(|e| format!("Failed to read {path}: {e}"))?;
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 {
        return Err(format!("{path} is not ELF64"));
    }

    let e_phoff = read_u64(&bytes, 32) as usize;
    let e_shoff = read_u64(&bytes, 40) as usize;
    let e_phentsize = read_u16(&bytes, 54) as usize;
    let e_phnum = read_u16(&bytes, 56) as usize;
    let e_shentsize = read_u16(&bytes, 58) as usize;
    let e_shnum = read_u16(&bytes, 60) as usize;

    let mut min_vaddr = u64::MAX;
    let mut max_vaddr = 0u64;
    let mut load_segs = Vec::new();
    let mut meta_bytes: Option<&[u8]> = None;

    for i in 0..e_phnum {
        let off = e_phoff + i * e_phentsize;
        let p_type = read_u32(&bytes, off);
        let p_offset = read_u64(&bytes, off + 8) as usize;
        let p_vaddr = read_u64(&bytes, off + 16);
        let p_filesz = read_u64(&bytes, off + 32) as usize;
        let p_memsz = read_u64(&bytes, off + 40);
        if p_type == PT_LOAD && p_memsz > 0 {
            min_vaddr = min_vaddr.min(p_vaddr);
            max_vaddr = max_vaddr.max(p_vaddr + p_memsz);
            load_segs.push((p_offset, p_vaddr, p_filesz, p_memsz));
        } else if p_type == PT_NOTE && p_filesz > 0 {
            let mut npos = p_offset;
            let nend = p_offset + p_filesz;
            while npos + 12 <= nend {
                let namesz = read_u32(&bytes, npos) as usize;
                let descsz = read_u32(&bytes, npos + 4) as usize;
                let ntype = read_u32(&bytes, npos + 8);
                let name_off = npos + 12;
                let desc_off = (name_off + namesz + 3) & !3;
                if ntype == NT_AMDGPU_METADATA
                    && desc_off + descsz <= nend
                    && &bytes[name_off..name_off + namesz.min(6)] == b"AMDGPU"
                {
                    meta_bytes = Some(&bytes[desc_off..desc_off + descsz]);
                }
                npos = (desc_off + descsz + 3) & !3;
            }
        }
    }

    if load_segs.is_empty() || max_vaddr <= min_vaddr {
        return Err(format!("{path} has no PT_LOAD segments"));
    }

    let total_sz = max_vaddr - min_vaddr;
    let buf = alloc.alloc_vram(total_sz, true)?;
    unsafe { ptr::write_bytes(buf.host_ptr, 0, buf.size as usize) };
    for (p_off, p_va, fsz, _) in load_segs {
        let dst_off = (p_va - min_vaddr) as usize;
        unsafe {
            ptr::copy_nonoverlapping(
                bytes[p_off..p_off + fsz].as_ptr(),
                buf.host_ptr.add(dst_off),
                fsz,
            );
        }
    }
    unsafe {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let _ = ptr::read_volatile(buf.host_ptr);
    }

    // Parse symbol table to resolve *.kd virtual addresses.
    let mut syms: HashMap<String, u64> = HashMap::new();
    for i in 0..e_shnum {
        let off = e_shoff + i * e_shentsize;
        let sh_type = read_u32(&bytes, off + 4);
        if sh_type != SHT_SYMTAB && sh_type != SHT_DYNSYM {
            continue;
        }
        let sh_offset = read_u64(&bytes, off + 24) as usize;
        let sh_size = read_u64(&bytes, off + 32) as usize;
        let sh_link = read_u32(&bytes, off + 40) as usize;
        let sh_entsize = (read_u64(&bytes, off + 56) as usize).max(24);
        if sh_link >= e_shnum {
            continue;
        }
        let str_off = read_u64(&bytes, e_shoff + sh_link * e_shentsize + 24) as usize;
        let str_sz = read_u64(&bytes, e_shoff + sh_link * e_shentsize + 32) as usize;
        let strtab = &bytes[str_off..str_off + str_sz];

        let mut spos = sh_offset;
        while spos + sh_entsize <= sh_offset + sh_size {
            let st_name = read_u32(&bytes, spos) as usize;
            let st_value = read_u64(&bytes, spos + 8);
            if st_name < strtab.len() {
                let end = strtab[st_name..]
                    .iter()
                    .position(|&c| c == 0)
                    .map(|p| st_name + p)
                    .unwrap_or(strtab.len());
                let name = String::from_utf8_lossy(&strtab[st_name..end]).into_owned();
                if !name.is_empty() && st_value >= min_vaddr {
                    syms.insert(name, buf.va + (st_value - min_vaddr));
                }
            }
            spos += sh_entsize;
        }
    }

    let mut kernels = HashMap::new();
    if let Some(mb) = meta_bytes {
        let mut p = 0usize;
        let root = mp_decode(mb, &mut p)?;
        if let Some(MpVal::Arr(klist)) = root.get("amdhsa.kernels") {
            for item in klist {
                let Some(name) = item.get(".name").and_then(|v| v.as_str()) else {
                    continue;
                };
                let sym_name = item
                    .get(".symbol")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("{name}.kd"));
                let Some(&kernel_object) = syms.get(&sym_name).or_else(|| syms.get(name)) else {
                    continue;
                };
                let kernarg_segment_size =
                    item.get(".kernarg_segment_size").and_then(|v| v.as_u32()).unwrap_or(256);
                let group_segment_fixed_size =
                    item.get(".group_segment_fixed_size").and_then(|v| v.as_u32()).unwrap_or(0);
                let private_segment_fixed_size =
                    item.get(".private_segment_fixed_size").and_then(|v| v.as_u32()).unwrap_or(0);

                let mut hidden_offset = None;
                if let Some(MpVal::Arr(args)) = item.get(".args") {
                    for a in args {
                        if a.get(".value_kind").and_then(|v| v.as_str())
                            == Some("hidden_block_count_x")
                        {
                            hidden_offset = a.get(".offset").and_then(|v| v.as_u32());
                            break;
                        }
                    }
                }

                kernels.insert(
                    name.to_string(),
                    LoadedKernelInfo {
                        name: name.to_string(),
                        kernel_object,
                        kernarg_segment_size,
                        group_segment_fixed_size,
                        private_segment_fixed_size,
                        hidden_offset,
                    },
                );
            }
        }
    }

    Ok(LoadedCodeObject {
        buffer: buf,
        kernels,
    })
}
