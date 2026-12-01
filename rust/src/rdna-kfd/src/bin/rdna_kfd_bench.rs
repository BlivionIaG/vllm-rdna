// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//! Standalone zero-ROCm `/dev/kfd` benchmark & verification binary.

use std::env;
use std::ptr;
use std::time::Instant;

use vllm_rdna_kfd::aql::KfdDevice;

fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 1 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        return sign;
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let bits = sign | (((e + 127) as u32) << 23) | ((m & 0x03ff) << 13);
        return f32::from_bits(bits);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut bdf: Option<String> = None;
    let mut hsaco_dir = String::from(".");
    let mut iters = 1000usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bdf" if i + 1 < args.len() => {
                bdf = Some(args[i + 1].clone());
                i += 2;
            }
            "--hsaco-dir" if i + 1 < args.len() => {
                hsaco_dir = args[i + 1].clone();
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().unwrap_or(1000);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut dev = KfdDevice::open(bdf.as_deref()).expect("KfdDevice::open failed");
    println!(
        "KFD opened: node={} gpu_id=0x{:x} bdf={} simds={} renderD{}",
        dev.node.node_id,
        dev.node.gpu_id,
        dev.node.pci_bdf,
        dev.node.simd_count,
        dev.node.drm_render_minor
    );

    // 1. Verify pure .s smoke_vdot4_asm.hsaco
    let smoke_path = format!("{hsaco_dir}/smoke_vdot4_asm.hsaco");
    let k_smoke = dev.load_hsaco(&smoke_path, "smoke_vdot4_asm").expect("load smoke_vdot4_asm");
    let n = 4096u32;
    let a_buf = dev.alloc.alloc_vram((n * 4) as u64, true).unwrap();
    let b_buf = dev.alloc.alloc_vram((n * 4) as u64, true).unwrap();
    let o_buf = dev.alloc.alloc_vram((n * 4) as u64, true).unwrap();
    let mut exp = Vec::with_capacity(n as usize);
    for idx in 0..n as usize {
        let a_bytes = [
            ((idx % 7) as i8) - 3,
            (((idx * 3) % 9) as i8) - 4,
            (((idx * 5) % 11) as i8) - 5,
            (((idx * 7) % 5) as i8) - 2,
        ];
        let b_bytes = [2i8, -3i8, 4i8, -1i8];
        let ap = u32::from_le_bytes(a_bytes.map(|x| x as u8));
        let bp = u32::from_le_bytes(b_bytes.map(|x| x as u8));
        let dot: i32 =
            a_bytes.iter().zip(b_bytes.iter()).map(|(&x, &y)| (x as i32) * (y as i32)).sum();
        exp.push(dot);
        unsafe {
            ptr::write((a_buf.host_ptr as *mut u32).add(idx), ap);
            ptr::write((b_buf.host_ptr as *mut u32).add(idx), bp);
            ptr::write((o_buf.host_ptr as *mut i32).add(idx), 0);
        }
    }
    let mut ka_smoke = Vec::with_capacity(28);
    ka_smoke.extend_from_slice(&a_buf.va.to_le_bytes());
    ka_smoke.extend_from_slice(&b_buf.va.to_le_bytes());
    ka_smoke.extend_from_slice(&o_buf.va.to_le_bytes());
    ka_smoke.extend_from_slice(&n.to_le_bytes());
    dev.enqueue(
        &k_smoke,
        [n / 64, 1, 1],
        [64, 1, 1],
        0,
        &ka_smoke,
        false,
        true,
    )
    .unwrap();
    dev.submit_and_wait().unwrap();
    let mut mismatches = 0usize;
    for idx in 0..n as usize {
        let got = unsafe { ptr::read((o_buf.host_ptr as *const i32).add(idx)) };
        if got != exp[idx] {
            mismatches += 1;
        }
    }
    println!("smoke_vdot4_asm (pure .s on /dev/kfd): n={n} mismatches={mismatches}");
    assert_eq!(mismatches, 0, "smoke_vdot4_asm verification failed");

    // 2. Verify W8A8 GEMM (quant + D1_I8) on /dev/kfd (raw LLVM waitcnts)
    let w8a8_path = format!("{hsaco_dir}/gemm_w8a8_i8_direct.hsaco");
    let k_quant = dev
        .load_hsaco(&w8a8_path, "w8a8_act_quant_per_token_direct")
        .expect("load w8a8 quant");
    let k_d1 = dev.load_hsaco(&w8a8_path, "gemm_w8a8_i8_d1").expect("load gemm_w8a8_i8_d1");

    let (m, n_dim, k_dim) = (256usize, 256usize, 256usize);
    let x_buf = dev.alloc.alloc_vram((m * k_dim * 2) as u64, true).unwrap();
    let w_buf = dev.alloc.alloc_vram((n_dim * k_dim) as u64, true).unwrap();
    let ws_buf = dev.alloc.alloc_vram((n_dim * 2) as u64, true).unwrap();
    let ai8_buf = dev.alloc.alloc_vram((m * k_dim) as u64, false).unwrap();
    let asc_buf = dev.alloc.alloc_vram((2 * m * 4) as u64, false).unwrap();
    let out_buf = dev.alloc.alloc_vram((m * n_dim * 2) as u64, true).unwrap();

    let mut x_host = vec![0.0f32; m * k_dim];
    let mut w_host = vec![0i8; n_dim * k_dim];
    let mut ws_host = vec![0.0f32; n_dim];
    for r in 0..m {
        for c in 0..k_dim {
            let v = (((r * 13 + c * 7) % 29) as f32 - 14.0) * 0.05;
            let h = f32_to_f16_bits(v);
            x_host[r * k_dim + c] = f16_bits_to_f32(h);
            unsafe { ptr::write((x_buf.host_ptr as *mut u16).add(r * k_dim + c), h) };
        }
    }
    for r in 0..n_dim {
        let s = f32_to_f16_bits(0.02 + (r % 5) as f32 * 0.005);
        ws_host[r] = f16_bits_to_f32(s);
        unsafe { ptr::write((ws_buf.host_ptr as *mut u16).add(r), s) };
        for c in 0..k_dim {
            let wv = (((r * 5 + c * 11) % 15) as i8) - 7;
            w_host[r * k_dim + c] = wv;
            unsafe { ptr::write((w_buf.host_ptr as *mut i8).add(r * k_dim + c), wv) };
        }
    }

    let mut q_ka = Vec::with_capacity(64);
    q_ka.extend_from_slice(&x_buf.va.to_le_bytes());
    q_ka.extend_from_slice(&ai8_buf.va.to_le_bytes());
    q_ka.extend_from_slice(&asc_buf.va.to_le_bytes());
    q_ka.extend_from_slice(&(asc_buf.va + (m * 4) as u64).to_le_bytes());
    q_ka.extend_from_slice(&0u64.to_le_bytes());
    q_ka.extend_from_slice(&(m as i32).to_le_bytes());
    q_ka.extend_from_slice(&(k_dim as i32).to_le_bytes());
    q_ka.extend_from_slice(&0i32.to_le_bytes());

    let mut g_ka = Vec::with_capacity(80);
    g_ka.extend_from_slice(&ai8_buf.va.to_le_bytes());
    g_ka.extend_from_slice(&w_buf.va.to_le_bytes());
    g_ka.extend_from_slice(&asc_buf.va.to_le_bytes());
    g_ka.extend_from_slice(&0u64.to_le_bytes());
    g_ka.extend_from_slice(&0u64.to_le_bytes());
    g_ka.extend_from_slice(&ws_buf.va.to_le_bytes());
    g_ka.extend_from_slice(&0u64.to_le_bytes());
    g_ka.extend_from_slice(&out_buf.va.to_le_bytes());
    g_ka.extend_from_slice(&(m as i32).to_le_bytes());
    g_ka.extend_from_slice(&(n_dim as i32).to_le_bytes());
    g_ka.extend_from_slice(&(k_dim as i32).to_le_bytes());

    let ntm = m.div_ceil(128) as u32;
    let ntn = n_dim.div_ceil(128) as u32;
    dev.enqueue(
        &k_quant,
        [m as u32, 1, 1],
        [256, 1, 1],
        0,
        &q_ka,
        false,
        false,
    )
    .unwrap();
    dev.enqueue(&k_d1, [ntm * ntn, 1, 1], [128, 1, 1], 0, &g_ka, true, true)
        .unwrap();
    dev.submit_and_wait().unwrap();

    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for r in 0..m {
        for c in 0..n_dim {
            let mut acc = 0.0f64;
            for kk in 0..k_dim {
                acc += (x_host[r * k_dim + kk] as f64) * (w_host[c * k_dim + kk] as f64);
            }
            let rval = acc * (ws_host[c] as f64);
            let got = f16_bits_to_f32(unsafe {
                ptr::read((out_buf.host_ptr as *const u16).add(r * n_dim + c))
            }) as f64;
            err_sq += (got - rval) * (got - rval);
            ref_sq += rval * rval;
        }
    }
    let rel_l2 = (err_sq / ref_sq.max(1e-12)).sqrt();
    println!("gemm_w8a8_i8_d1 on /dev/kfd: [{m}x{k_dim}]x[{n_dim}x{k_dim}] relL2={rel_l2:.6}");
    assert!(rel_l2 < 0.02, "gemm_w8a8_i8_d1 relL2 too high: {rel_l2}");

    // 3. Dispatch latency microbench (batched AQL vs per-dispatch wait)
    for _ in 0..20 {
        dev.enqueue(&k_smoke, [1, 1, 1], [64, 1, 1], 0, &ka_smoke, false, true).unwrap();
        dev.submit_and_wait().unwrap();
    }

    let t0 = Instant::now();
    for j in 0..iters {
        let is_last = j + 1 == iters;
        dev.enqueue(&k_smoke, [1, 1, 1], [64, 1, 1], 0, &ka_smoke, true, is_last)
            .unwrap();
    }
    dev.submit_and_wait().unwrap();
    let batched_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

    let t1 = Instant::now();
    for _ in 0..iters {
        dev.enqueue(&k_smoke, [1, 1, 1], [64, 1, 1], 0, &ka_smoke, false, true).unwrap();
        dev.submit_and_wait().unwrap();
    }
    let sync_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    println!(
        "KFD AQL dispatch latency ({iters} iters): batched={batched_us:.3} us/op, per_sync={sync_us:.3} us/op"
    );

    dev.alloc.free_buffer(&a_buf);
    dev.alloc.free_buffer(&b_buf);
    dev.alloc.free_buffer(&o_buf);
    dev.alloc.free_buffer(&x_buf);
    dev.alloc.free_buffer(&w_buf);
    dev.alloc.free_buffer(&ws_buf);
    dev.alloc.free_buffer(&ai8_buf);
    dev.alloc.free_buffer(&asc_buf);
    dev.alloc.free_buffer(&out_buf);
}
