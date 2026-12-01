#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live V620 verification & 5-way benchmark for the ROCm-less stack study."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import time
from pathlib import Path

import torch


def _sync_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.accelerator.synchronize()
    return (time.perf_counter() - t0) * 1e3 / iters


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.float()
    r = ref.float()
    return float((g - r).pow(2).sum().sqrt() / r.pow(2).sum().sqrt().clamp_min(1e-12))


def _verify_idle_bdf(expected_bdf: str) -> None:
    props = torch.cuda.get_device_properties(0)
    bus = props.pci_bus_id
    dev = props.pci_device_id
    dom = props.pci_domain_id
    actual = f"{dom:04x}:{bus:02x}:{dev:02x}.0"
    if actual.lower() != expected_bdf.lower():
        raise RuntimeError(
            f"HIP device 0 is {actual}, expected idle BDF {expected_bdf}. "
            "Check HIP_VISIBLE_DEVICES!"
        )
    print(f"Verified HIP device 0 -> {actual} ({props.gcnArchName})")


def _pack_gptq_w4(w_int4: torch.Tensor) -> torch.Tensor:
    """Pack [E, K, N] uint8 (0..15) into [E, K/8, N] int32 with kAPerm nibble order."""
    # kAPerm = [0, 4, 1, 5, 2, 6, 3, 7]
    perm = [0, 4, 1, 5, 2, 6, 3, 7]
    e, k, n = w_int4.shape
    w8 = w_int4.view(e, k // 8, 8, n).to(torch.int32)
    packed = torch.zeros((e, k // 8, n), dtype=torch.int32, device=w_int4.device)
    for nibble_idx, k_off in enumerate(perm):
        packed |= (w8[:, :, k_off, :] & 0xF) << (nibble_idx * 4)
    return packed


def _pack_qzeros(z_int4: torch.Tensor) -> torch.Tensor:
    """Pack [E, G, N] uint8 (0..15) into [E, G, N/8] int32."""
    e, g, n = z_int4.shape
    z8 = z_int4.view(e, g, n // 8, 8).to(torch.int32)
    packed = torch.zeros((e, g, n // 8), dtype=torch.int32, device=z_int4.device)
    for j in range(8):
        packed |= (z8[:, :, :, j] & 0xF) << (j * 4)
    return packed


def run_bench(args: argparse.Namespace) -> dict:
    _verify_idle_bdf(args.bdf)
    import vllm._custom_ops  # noqa: F401
    from vllm.rdna_direct.hip_loader import HipDirectBackend
    from vllm.rdna_direct.hsa_loader import HsaAqlBackend

    lib_dir = args.lib_dir
    hsaco_dir = args.hsaco_dir
    results: dict = {
        "bdf": args.bdf,
        "smoke": {},
        "dense_w8a8": [],
        "moe_w4a8": [],
        "dispatch_us": {},
        "rdna_ops": {},
    }

    # ------------------------------------------------------------------
    # 1. Smoke test (pure .s smoke_vdot4_asm.hsaco) on Track 1 & Track 2
    # ------------------------------------------------------------------
    hip_raw_lib = ctypes.CDLL(os.path.join(lib_dir, "libhip_direct.so"))
    hip_raw_lib.hip_direct_init.restype = ctypes.c_int
    hip_raw_lib.hip_direct_load_hsaco.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    hip_raw_lib.hip_direct_load_hsaco.restype = ctypes.c_void_p
    hip_raw_lib.hip_direct_launch_smoke.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    hip_raw_lib.hip_direct_launch_smoke.restype = ctypes.c_int
    hip_raw_lib.hip_direct_init()
    k_smoke_hip = hip_raw_lib.hip_direct_load_hsaco(
        os.path.join(hsaco_dir, "smoke_vdot4_asm.hsaco").encode(), b"smoke_vdot4_asm"
    )
    assert k_smoke_hip, "Failed to load smoke_vdot4_asm in libhip_direct"

    hsa_raw_lib = ctypes.CDLL(os.path.join(lib_dir, "libhsa_aql_runner.so"))
    hsa_raw_lib.hsa_direct_init.argtypes = [ctypes.c_char_p]
    hsa_raw_lib.hsa_direct_init.restype = ctypes.c_int
    hsa_raw_lib.hsa_direct_load_hsaco.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    hsa_raw_lib.hsa_direct_load_hsaco.restype = ctypes.c_void_p
    hsa_raw_lib.hsa_direct_enqueue.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    hsa_raw_lib.hsa_direct_enqueue.restype = ctypes.c_int
    hsa_raw_lib.hsa_direct_submit_and_wait.restype = ctypes.c_int
    assert hsa_raw_lib.hsa_direct_init(args.bdf.encode()) == 0
    k_smoke_hsa = hsa_raw_lib.hsa_direct_load_hsaco(
        os.path.join(hsaco_dir, "smoke_vdot4_asm.hsaco").encode(), b"smoke_vdot4_asm"
    )
    assert k_smoke_hsa, "Failed to load smoke_vdot4_asm in libhsa_aql_runner"

    n_smoke = 4096
    a_i8 = torch.randint(-8, 8, (n_smoke, 4), dtype=torch.int8, device="cuda")
    b_i8 = torch.randint(-8, 8, (n_smoke, 4), dtype=torch.int8, device="cuda")
    expected_dot = (a_i8.int() * b_i8.int()).sum(dim=-1).to(torch.int32)
    a_u32 = a_i8.view(torch.int32).squeeze(-1).contiguous()
    b_u32 = b_i8.view(torch.int32).squeeze(-1).contiguous()
    out_hip = torch.zeros(n_smoke, dtype=torch.int32, device="cuda")
    out_hsa = torch.zeros(n_smoke, dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    assert (
        hip_raw_lib.hip_direct_launch_smoke(
            k_smoke_hip,
            n_smoke,
            a_u32.data_ptr(),
            b_u32.data_ptr(),
            out_hip.data_ptr(),
            stream,
        )
        == 0
    )
    torch.accelerator.synchronize()
    smoke_hip_err = int((out_hip != expected_dot).sum().item())

    ka_smoke = struct.pack(
        "<QQQI", a_u32.data_ptr(), b_u32.data_ptr(), out_hsa.data_ptr(), n_smoke
    )
    assert (
        hsa_raw_lib.hsa_direct_enqueue(
            k_smoke_hsa,
            n_smoke // 64,
            1,
            1,
            64,
            1,
            1,
            0,
            ka_smoke,
            len(ka_smoke),
            0,
            0,
            1,
        )
        == 0
    )
    assert hsa_raw_lib.hsa_direct_submit_and_wait() == 0
    smoke_hsa_err = int((out_hsa != expected_dot).sum().item())
    results["smoke"] = {
        "hip_mismatches": smoke_hip_err,
        "hsa_mismatches": smoke_hsa_err,
    }
    print(
        f"Smoke v_dot4_asm: hip_mismatches={smoke_hip_err}, "
        f"hsa_mismatches={smoke_hsa_err}"
    )
    assert smoke_hip_err == 0 and smoke_hsa_err == 0

    # ------------------------------------------------------------------
    # 2. Dense W8A8 GEMM: _rocm_C vs Track 1 (raw / asm_opt) vs Track 2 (HSA)
    # ------------------------------------------------------------------
    os.environ["VLLM_RDNA_DIRECT_VARIANT"] = "opt"
    hip_opt_be = HipDirectBackend(lib_dir, hsaco_dir)
    os.environ["VLLM_RDNA_DIRECT_VARIANT"] = "raw"
    hip_raw_be = HipDirectBackend(lib_dir, hsaco_dir)
    hsa_raw_be = HsaAqlBackend(lib_dir, hsaco_dir)

    dense_shapes = [
        (2048, 2560, 4096, "gdn_in_proj_qkvz"),
        (2048, 2560, 2048, "qsa_qkv_proj"),
        (2048, 1536, 2560, "qsa_o_proj"),
    ]
    for m, k, n, label in dense_shapes:
        x = torch.randn((m, k), dtype=torch.float16, device="cuda") * 0.25
        w_i8 = torch.randint(-64, 64, (n, k), dtype=torch.int8, device="cuda")
        w_scale = torch.rand(n, dtype=torch.float16, device="cuda") * 0.03 + 0.01
        colsum = w_i8.sum(dim=1, dtype=torch.int32).contiguous()
        ref_fp16 = x @ (w_i8.half() * w_scale.unsqueeze(1)).t()

        out_rocm = torch.ops._rocm_C.gemm_w8a8_i8_rdna2(
            x, w_i8, w_scale, None, -1, colsum, True, None
        )
        out_hip_raw = hip_raw_be.gemm_w8a8_i8(
            x, w_i8, w_scale, None, colsum, True, None
        )
        out_hip_opt = hip_opt_be.gemm_w8a8_i8(
            x, w_i8, w_scale, None, colsum, True, None
        )
        out_hsa_raw = hsa_raw_be.gemm_w8a8_i8(
            x, w_i8, w_scale, None, colsum, True, None
        )
        torch.accelerator.synchronize()

        def _call_rocm(a=x, b=w_i8, s=w_scale, cs=colsum):
            return torch.ops._rocm_C.gemm_w8a8_i8_rdna2(
                a, b, s, None, -1, cs, True, None
            )

        def _call_be(be, a=x, b=w_i8, s=w_scale, cs=colsum):
            return be.gemm_w8a8_i8(a, b, s, None, cs, True, None)

        ms_rocm = _sync_ms(_call_rocm)
        ms_hip_raw = _sync_ms(lambda b_e=hip_raw_be: _call_be(b_e))
        ms_hip_opt = _sync_ms(lambda b_e=hip_opt_be: _call_be(b_e))
        ms_hsa_raw = _sync_ms(lambda b_e=hsa_raw_be: _call_be(b_e))

        flops = 2.0 * m * n * k
        row = {
            "label": label,
            "shape": [m, k, n],
            "relL2_rocm": round(_rel_l2(out_rocm, ref_fp16), 6),
            "relL2_hip_raw": round(_rel_l2(out_hip_raw, ref_fp16), 6),
            "relL2_hip_opt": round(_rel_l2(out_hip_opt, ref_fp16), 6),
            "relL2_hsa_raw": round(_rel_l2(out_hsa_raw, ref_fp16), 6),
            "max_diff_hip_raw_vs_rocm": float(
                (out_hip_raw - out_rocm).abs().max().item()
            ),
            "max_diff_hsa_raw_vs_hip_raw": float(
                (out_hsa_raw - out_hip_raw).abs().max().item()
            ),
            "rocm_ms": round(ms_rocm, 4),
            "hip_raw_ms": round(ms_hip_raw, 4),
            "hip_opt_ms": round(ms_hip_opt, 4),
            "hsa_raw_ms": round(ms_hsa_raw, 4),
            "hip_raw_tflops": round(flops / (ms_hip_raw * 1e9), 2),
            "hsa_raw_tflops": round(flops / (ms_hsa_raw * 1e9), 2),
        }
        results["dense_w8a8"].append(row)
        print(
            f"Dense {label} [{m}x{k}x{n}]: rocm={ms_rocm:.3f}ms "
            f"hip_raw={ms_hip_raw:.3f}ms ({row['hip_raw_tflops']} TFLOP/s, "
            f"rel={row['relL2_hip_raw']}) hip_opt={ms_hip_opt:.3f}ms "
            f"(rel={row['relL2_hip_opt']}) hsa_raw={ms_hsa_raw:.3f}ms "
            f"({row['hsa_raw_tflops']} TFLOP/s) "
            f"diff_rocm={row['max_diff_hip_raw_vs_rocm']} "
            f"diff_hsa={row['max_diff_hsa_raw_vs_hip_raw']}"
        )

    # ------------------------------------------------------------------
    # 3. MoE W4A8: _rocm_C vs bm8_direct vs bm16_direct (raw & asm_opt)
    # ------------------------------------------------------------------
    hip_raw_lib.hip_direct_launch_moe_quant.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    hip_raw_lib.hip_direct_launch_moe_quant.restype = ctypes.c_int
    hip_raw_lib.hip_direct_launch_moe_gemm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    hip_raw_lib.hip_direct_launch_moe_gemm.restype = ctypes.c_int

    k_moe_q = hip_raw_lib.hip_direct_load_hsaco(
        os.path.join(hsaco_dir, "moe_w4a8_bm8_direct.hsaco").encode(),
        b"w4a8_act_quant_pergroup_direct",
    )
    k_moe_bm8_raw = hip_raw_lib.hip_direct_load_hsaco(
        os.path.join(hsaco_dir, "moe_w4a8_bm8_direct.hsaco").encode(),
        b"moe_w4a8_bm8_g32_direct",
    )
    k_moe_bm16_raw = hip_raw_lib.hip_direct_load_hsaco(
        os.path.join(hsaco_dir, "moe_w4a8_bm16_direct.hsaco").encode(),
        b"moe_w4a8_bm16_g32_direct",
    )
    k_moe_bm16_opt = hip_raw_lib.hip_direct_load_hsaco(
        os.path.join(hsaco_dir, "moe_w4a8_bm16_direct_opt.hsaco").encode(),
        b"moe_w4a8_bm16_g32_direct",
    )
    assert k_moe_q and k_moe_bm8_raw and k_moe_bm16_raw and k_moe_bm16_opt

    moe_shapes = [
        (2048, 128, 1280, 2560, 10, 32, "flashnext_w13"),
        (2048, 128, 640, 2560, 10, 32, "flashnext_w2_640"),
        (2048, 128, 2560, 2560, 10, 32, "flashnext_w2_2560"),
    ]
    for m, e, n, k, topk, gsize, label in moe_shapes:
        groups = k // gsize
        a_fp16 = torch.randn((m, k), dtype=torch.float16, device="cuda") * 0.25
        w_u4 = torch.randint(0, 16, (e, k, n), dtype=torch.uint8, device="cuda")
        z_u4 = torch.randint(4, 12, (e, groups, n), dtype=torch.uint8, device="cuda")
        scales = (
            torch.rand((e, groups, n), dtype=torch.float16, device="cuda") * 0.03 + 0.01
        )
        w_packed = _pack_gptq_w4(w_u4).contiguous()
        qzeros = _pack_qzeros(z_u4).contiguous()

        # Build deterministic sorted routing for block_m=8 and block_m=16
        # Assign tokens round-robin across experts so each block is well-populated.
        topk_ids = torch.arange(m * topk, dtype=torch.int32, device="cuda")
        topk_weights = torch.full(
            (m * topk,), 1.0 / topk, dtype=torch.float32, device="cuda"
        )
        # Group tokens by expert = (token_id % e)
        pair_exp = (topk_ids // topk) % e
        order = torch.argsort(pair_exp, stable=True)
        sorted_pairs = topk_ids[order]
        sorted_exps = pair_exp[order]

        def build_padded_layout(
            bm: int,
            num_exp=e,
            s_pairs=sorted_pairs,
            s_exps=sorted_exps,
            m_tok=m,
            tk=topk,
        ):
            s_toks = []
            b_exps = []
            for eid in range(num_exp):
                idxs = s_pairs[s_exps == eid]
                cnt = int(idxs.numel())
                if cnt == 0:
                    continue
                nblk = (cnt + bm - 1) // bm
                pad_len = nblk * bm
                buf = torch.full(
                    (pad_len,), m_tok * tk, dtype=torch.int32, device="cuda"
                )
                buf[:cnt] = idxs
                s_toks.append(buf)
                b_exps.extend([eid] * nblk)
            st = torch.cat(s_toks).contiguous()
            ex = torch.tensor(b_exps, dtype=torch.int32, device="cuda")
            np = torch.tensor([int(st.numel())], dtype=torch.int32, device="cuda")
            return st, ex, np

        st8, ex8, np8 = build_padded_layout(8)
        st16, ex16, np16 = build_padded_layout(16)

        tiles = (m + 7) // 8
        a_i8 = torch.empty((tiles, k // 8, 8, 8), dtype=torch.int8, device="cuda")
        a_sc = torch.empty((tiles, groups, 8), dtype=torch.float32, device="cuda")
        a_su = torch.empty((tiles, groups, 8), dtype=torch.int32, device="cuda")

        c_rocm = torch.zeros((m * topk, n), dtype=torch.float16, device="cuda")
        c_bm8 = torch.zeros((m * topk, n), dtype=torch.float16, device="cuda")
        c_bm16_raw = torch.zeros((m * topk, n), dtype=torch.float16, device="cuda")
        c_bm16_opt = torch.zeros((m * topk, n), dtype=torch.float16, device="cuda")

        # _rocm_C baseline (bm=8, KBLOCK=-1)
        os.environ["VLLM_RDNA_W4A8_KBLOCK"] = "-1"
        os.environ.pop("VLLM_RDNA_W4A8_NTILE", None)
        c_rocm.zero_()
        torch.ops._rocm_C.moe_w4a8_gemm_rdna2(
            a_fp16,
            c_rocm,
            w_packed,
            scales,
            qzeros,
            topk_weights,
            st8,
            ex8,
            np8,
            topk,
            8,
            False,
            0,
            True,
            False,
        )
        torch.accelerator.synchronize()

        def run_direct_moe(
            kernel_h,
            st,
            ex,
            np_t,
            c_out,
            bm: int,
            n_tile: int,
            block_x: int,
            n_tiles=tiles,
            a_in=a_fp16,
            a_q=a_i8,
            a_scale=a_sc,
            a_sum=a_su,
            w_p=w_packed,
            qz=qzeros,
            sc=scales,
            tw=topk_weights,
            m_v=m,
            n_v=n,
            k_v=k,
            tk_v=topk,
            gs_v=gsize,
        ):
            c_out.zero_()
            hip_raw_lib.hip_direct_launch_moe_quant(
                k_moe_q,
                n_tiles,
                a_in.data_ptr(),
                k_v,
                a_q.data_ptr(),
                a_scale.data_ptr(),
                a_sum.data_ptr(),
                m_v,
                k_v,
                gs_v,
                stream,
            )
            num_blk = int(ex.numel())
            gy = (n_v + n_tile - 1) // n_tile
            lds = bm * k_v
            hip_raw_lib.hip_direct_launch_moe_gemm(
                kernel_h,
                num_blk,
                gy,
                1,
                block_x,
                lds,
                a_q.data_ptr(),
                a_scale.data_ptr(),
                a_sum.data_ptr(),
                w_p.data_ptr(),
                qz.data_ptr(),
                sc.data_ptr(),
                c_out.data_ptr(),
                tw.data_ptr(),
                st.data_ptr(),
                ex.data_ptr(),
                np_t.data_ptr(),
                m_v,
                n_v,
                k_v,
                tk_v,
                0,
                0,
                0,
                k_v,
                n_tile,
                stream,
            )

        run_direct_moe(k_moe_bm8_raw, st8, ex8, np8, c_bm8, 8, 1024, 256)
        run_direct_moe(k_moe_bm16_raw, st16, ex16, np16, c_bm16_raw, 16, 512, 256)
        run_direct_moe(k_moe_bm16_opt, st16, ex16, np16, c_bm16_opt, 16, 512, 256)
        torch.accelerator.synchronize()

        diff_bm8 = float((c_bm8 - c_rocm).abs().max().item())
        diff_bm16_raw = float((c_bm16_raw - c_rocm).abs().max().item())
        diff_bm16_opt = float((c_bm16_opt - c_rocm).abs().max().item())
        rel_bm8_vs_rocm = _rel_l2(c_bm8, c_rocm)
        rel_bm16_raw_vs_rocm = _rel_l2(c_bm16_raw, c_rocm)
        rel_bm16_opt_vs_rocm = _rel_l2(c_bm16_opt, c_rocm)

        def _run_rocm_moe(
            a=a_fp16,
            c=c_rocm,
            wp=w_packed,
            sc=scales,
            qz=qzeros,
            tw=topk_weights,
            st=st8,
            ex=ex8,
            np_t=np8,
            tk=topk,
        ):
            c.zero_()
            torch.ops._rocm_C.moe_w4a8_gemm_rdna2(
                a, c, wp, sc, qz, tw, st, ex, np_t, tk, 8, False, 0, True, False
            )

        ms_rocm_m = _sync_ms(_run_rocm_moe, warmup=5, iters=20)
        ms_bm8 = _sync_ms(
            lambda fn=run_direct_moe, st=st8, ex=ex8, np_t=np8, c=c_bm8: fn(
                k_moe_bm8_raw, st, ex, np_t, c, 8, 1024, 256
            ),
            warmup=5,
            iters=20,
        )
        ms_bm16_raw = _sync_ms(
            lambda fn=run_direct_moe, st=st16, ex=ex16, np_t=np16, c=c_bm16_raw: fn(
                k_moe_bm16_raw, st, ex, np_t, c, 16, 512, 256
            ),
            warmup=5,
            iters=20,
        )
        ms_bm16_opt = _sync_ms(
            lambda fn=run_direct_moe, st=st16, ex=ex16, np_t=np16, c=c_bm16_opt: fn(
                k_moe_bm16_opt, st, ex, np_t, c, 16, 512, 256
            ),
            warmup=5,
            iters=20,
        )
        # Active MACs = m * topk * n * k
        macs = float(m * topk) * n * k
        row = {
            "label": label,
            "shape": [m, e, n, k, topk],
            "diff_bm8_vs_rocm": diff_bm8,
            "diff_bm16_raw_vs_rocm": diff_bm16_raw,
            "diff_bm16_opt_vs_rocm": diff_bm16_opt,
            "relL2_bm8_vs_rocm": round(rel_bm8_vs_rocm, 6),
            "relL2_bm16_raw_vs_rocm": round(rel_bm16_raw_vs_rocm, 6),
            "relL2_bm16_opt_vs_rocm": round(rel_bm16_opt_vs_rocm, 6),
            "rocm_bm8_ms": round(ms_rocm_m, 3),
            "direct_bm8_ms": round(ms_bm8, 3),
            "direct_bm16_raw_ms": round(ms_bm16_raw, 3),
            "direct_bm16_opt_ms": round(ms_bm16_opt, 3),
            "bm8_tmac": round(macs / (ms_bm8 * 1e9), 2),
            "bm16_raw_tmac": round(macs / (ms_bm16_raw * 1e9), 2),
            "bm16_opt_tmac": round(macs / (ms_bm16_opt * 1e9), 2),
            "speedup_bm16_raw_vs_rocm_bm8": round(ms_rocm_m / ms_bm16_raw, 3),
            "speedup_bm16_opt_vs_rocm_bm8": round(ms_rocm_m / ms_bm16_opt, 3),
        }
        results["moe_w4a8"].append(row)
        print(
            f"MoE {label} [M={m},E={e},N={n},K={k}]: rocm_bm8={ms_rocm_m:.3f}ms "
            f"direct_bm8={ms_bm8:.3f}ms (rel={row['relL2_bm8_vs_rocm']}) "
            f"bm16_raw={ms_bm16_raw:.3f}ms ({row['bm16_raw_tmac']} TMAC/s, "
            f"{row['speedup_bm16_raw_vs_rocm_bm8']:.2f}x, "
            f"rel={row['relL2_bm16_raw_vs_rocm']}) "
            f"bm16_opt={ms_bm16_opt:.3f}ms ({row['bm16_opt_tmac']} TMAC/s, "
            f"{row['speedup_bm16_opt_vs_rocm_bm8']:.2f}x, "
            f"rel={row['relL2_bm16_opt_vs_rocm']})"
        )

    # ------------------------------------------------------------------
    # 4. Opt-in rdna_ops._rdna_dense_gemm parity across modes
    # ------------------------------------------------------------------
    import vllm.rdna_direct as rd_mod
    from vllm.model_executor.layers import rdna_ops

    x_t = torch.randn((128, 256), dtype=torch.float16, device="cuda") * 0.25
    w_t = torch.randint(-32, 32, (128, 256), dtype=torch.int8, device="cuda")
    s_t = torch.rand(128, dtype=torch.float16, device="cuda") * 0.02 + 0.01
    cs_t = w_t.sum(dim=1, dtype=torch.int32).contiguous()
    dummy_w = torch.empty((1, 1), dtype=torch.float16, device="cuda")

    os.environ["VLLM_RDNA_DENSE_W8A8_PREFILL"] = "1"
    rdna_ops._W8A8_PREFILL_EN = True
    os.environ["VLLM_RDNA_DIRECT_HSACO_DIR"] = hsaco_dir
    os.environ["VLLM_RDNA_DIRECT_LIB_DIR"] = lib_dir
    os.environ["VLLM_RDNA_DIRECT_VARIANT"] = "raw"

    outs = {}
    for mode in ("off", "hsaco", "hsa"):
        os.environ["VLLM_RDNA_DIRECT_BACKEND"] = mode
        rd_mod._BACKEND_TRIED = False
        rd_mod._BACKEND_INSTANCE = None
        outs[mode] = rdna_ops._rdna_dense_gemm(x_t, dummy_w, w_t, s_t, None, cs_t, "")
    torch.accelerator.synchronize()
    results["rdna_ops"] = {
        "max_diff_hsaco_vs_off": float(
            (outs["hsaco"] - outs["off"]).abs().max().item()
        ),
        "max_diff_hsa_vs_off": float((outs["hsa"] - outs["off"]).abs().max().item()),
    }
    print(f"rdna_ops opt-in parity: {results['rdna_ops']}")

    # ------------------------------------------------------------------
    # 5. 5-Way Dispatch Latency Comparison (1,000 tiny dispatches)
    # ------------------------------------------------------------------
    iters = args.iters
    tiny_x = torch.randn((64, 64), dtype=torch.float16, device="cuda") * 0.25
    tiny_w = torch.randint(-16, 16, (64, 64), dtype=torch.int8, device="cuda")
    tiny_s = torch.ones(64, dtype=torch.float16, device="cuda") * 0.01
    tiny_cs = tiny_w.sum(dim=1, dtype=torch.int32).contiguous()

    # 5a. PyTorch -> _rocm_C eager (batched async + 1 sync)
    for _ in range(20):
        torch.ops._rocm_C.gemm_w8a8_i8_rdna2(
            tiny_x, tiny_w, tiny_s, None, 2, tiny_cs, True, None
        )
    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        torch.ops._rocm_C.gemm_w8a8_i8_rdna2(
            tiny_x, tiny_w, tiny_s, None, 2, tiny_cs, True, None
        )
    torch.accelerator.synchronize()
    rocm_eager_us = (time.perf_counter() - t0) * 1e6 / iters

    # 5b. PyTorch -> hipGraph replay (capture 100 launches, replay 10x)
    g = torch.cuda.CUDAGraph()
    torch.accelerator.synchronize()
    with torch.cuda.graph(g):
        for _ in range(100):
            torch.ops._rocm_C.gemm_w8a8_i8_rdna2(
                tiny_x, tiny_w, tiny_s, None, 2, tiny_cs, True, None
            )
    for _ in range(5):
        g.replay()
    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters // 100):
        g.replay()
    torch.accelerator.synchronize()
    hipgraph_us = (time.perf_counter() - t0) * 1e6 / iters

    # 5c. Track 1: libhip_direct.so (hipModuleLaunchKernel, smoke kernel)
    for _ in range(20):
        hip_raw_lib.hip_direct_launch_smoke(
            k_smoke_hip,
            64,
            a_u32.data_ptr(),
            b_u32.data_ptr(),
            out_hip.data_ptr(),
            stream,
        )
    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        hip_raw_lib.hip_direct_launch_smoke(
            k_smoke_hip,
            64,
            a_u32.data_ptr(),
            b_u32.data_ptr(),
            out_hip.data_ptr(),
            stream,
        )
    torch.accelerator.synchronize()
    hip_direct_us = (time.perf_counter() - t0) * 1e6 / iters

    # 5d. Track 2: libhsa_aql_runner.so (Direct HSA AQL batched + per-sync)
    ka_tiny = struct.pack(
        "<QQQI", a_u32.data_ptr(), b_u32.data_ptr(), out_hsa.data_ptr(), 64
    )
    t0 = time.perf_counter()
    for j in range(iters):
        is_last = 1 if j + 1 == iters else 0
        hsa_raw_lib.hsa_direct_enqueue(
            k_smoke_hsa, 1, 1, 1, 64, 1, 1, 0, ka_tiny, len(ka_tiny), 0, 1, is_last
        )
    hsa_raw_lib.hsa_direct_submit_and_wait()
    hsa_batched_us = (time.perf_counter() - t0) * 1e6 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        hsa_raw_lib.hsa_direct_enqueue(
            k_smoke_hsa, 1, 1, 1, 64, 1, 1, 0, ka_tiny, len(ka_tiny), 0, 0, 1
        )
        hsa_raw_lib.hsa_direct_submit_and_wait()
    hsa_persync_us = (time.perf_counter() - t0) * 1e6 / iters

    results["dispatch_us"] = {
        "pytorch_rocm_C_eager_batched_us": round(rocm_eager_us, 3),
        "pytorch_hipgraph_replay_us": round(hipgraph_us, 3),
        "track1_hip_direct_batched_us": round(hip_direct_us, 3),
        "track2_hsa_aql_batched_us": round(hsa_batched_us, 3),
        "track2_hsa_aql_persync_us": round(hsa_persync_us, 3),
    }
    print("Dispatch latency (us/launch):", json.dumps(results["dispatch_us"], indent=2))
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdf", default="0000:d2:00.0")
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--hsaco-dir", required=True)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    res = run_bench(args)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
