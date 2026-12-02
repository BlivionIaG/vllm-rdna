#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit & parity verification for all RDNA2 rocm_less direct .hsaco kernels.

Verifies Track 1 (``hsaco`` / ``libhip_direct.so``) and Track 2 (``hsa`` /
``libhsa_aql_runner.so``, both single-op and batched AQL queue) against the
production ``torch.ops._rocm_C`` kernels on gfx1030, plus Track 1 CUDAGraph
capture/replay safety.
"""

from __future__ import annotations

import argparse

import torch


def _verify_idle_bdf(expected_bdf: str) -> None:
    props = torch.cuda.get_device_properties(0)
    actual = (
        f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    )
    if actual.lower() != expected_bdf.lower():
        raise RuntimeError(f"HIP device 0 is {actual}, expected {expected_bdf}")
    print(f"Verified HIP device 0 -> {actual} ({props.gcnArchName})")


def _check_close(
    name: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    tol: float = 1e-3,
    rel_tol: float = 1e-4,
) -> None:
    g = got.float()
    r = ref.float()
    max_diff = float((g - r).abs().max().item())
    rel_l2 = float((g - r).pow(2).sum().sqrt() / r.pow(2).sum().sqrt().clamp_min(1e-12))
    print(f"  [{name}] max_abs_diff={max_diff:.6g}, rel_l2={rel_l2:.6g}")
    if not torch.isfinite(g).all():
        raise AssertionError(f"{name}: non-finite values detected!")
    if max_diff > tol and rel_l2 > rel_tol:
        raise AssertionError(
            f"{name}: parity failure max_abs_diff={max_diff} > {tol} "
            f"and rel_l2={rel_l2} > {rel_tol}"
        )


def _pack_gptq_w4(w_int4: torch.Tensor) -> torch.Tensor:
    perm = [0, 4, 1, 5, 2, 6, 3, 7]
    e, k, n = w_int4.shape
    w8 = w_int4.view(e, k // 8, 8, n).to(torch.int32)
    packed = torch.zeros((e, k // 8, n), dtype=torch.int32, device=w_int4.device)
    for nibble_idx, k_off in enumerate(perm):
        packed |= (w8[:, :, k_off, :] & 0xF) << (nibble_idx * 4)
    return packed


def _pack_qzeros(z_int4: torch.Tensor) -> torch.Tensor:
    e, g, n = z_int4.shape
    z8 = z_int4.view(e, g, n // 8, 8).to(torch.int32)
    packed = torch.zeros((e, g, n // 8), dtype=torch.int32, device=z_int4.device)
    for j in range(8):
        packed |= (z8[:, :, :, j] & 0xF) << (j * 4)
    return packed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdf", default="0000:d2:00.0")
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--hsaco-dir", required=True)
    args = ap.parse_args()

    _verify_idle_bdf(args.bdf)
    import vllm._custom_ops  # noqa: F401
    from vllm.rdna_direct.hip_loader import HipDirectBackend
    from vllm.rdna_direct.hsa_loader import HsaAqlBackend

    torch.manual_seed(42)
    hip = HipDirectBackend(args.lib_dir, args.hsaco_dir)
    hsa = HsaAqlBackend(args.lib_dir, args.hsaco_dir)

    # ------------------------------------------------------------------
    # 1. gemv_i8 across M={1,2,4,8,12,24} and N={256,512,1024,2048,6144}
    # ------------------------------------------------------------------
    print("=== 1. gemv_i8 parity ===")
    for n, k in ((256, 2048), (512, 2048), (1024, 2048), (2048, 2048), (6144, 2048)):
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda")
        sc = (torch.rand(n, dtype=torch.float32, device="cuda") * 0.02 + 0.005).half()
        bias = (torch.randn(n, dtype=torch.float32, device="cuda") * 0.1).half()
        for m in (1, 4, 8, 12, 24):
            x = (torch.randn(m, k, dtype=torch.float32, device="cuda") * 0.5).half()
            ref = torch.ops._rocm_C.gemv_i8_rdna2(x, w, sc, bias)
            out_hip = hip.gemv_i8(x, w, sc, bias)
            out_hsa = hsa.gemv_i8(x, w, sc, bias)
            _check_close(f"gemv_i8_hip M={m},N={n}", out_hip, ref, tol=1e-3)
            _check_close(f"gemv_i8_hsa M={m},N={n}", out_hsa, ref, tol=1e-3)

    # ------------------------------------------------------------------
    # 2. gemv_f16
    # ------------------------------------------------------------------
    print("=== 2. gemv_f16 parity ===")
    for m, n, k in ((1, 2048, 2048), (4, 512, 2048), (12, 2048, 2048)):
        x = (torch.randn(m, k, dtype=torch.float32, device="cuda") * 0.25).half()
        w = (torch.randn(n, k, dtype=torch.float32, device="cuda") * 0.05).half()
        bias = (torch.randn(n, dtype=torch.float32, device="cuda") * 0.05).half()
        ref = torch.ops._rocm_C.gemv_f16_rdna2(x, w, bias)
        _check_close(
            f"gemv_f16_hip M={m},N={n}", hip.gemv_f16(x, w, bias), ref, tol=1e-3
        )
        _check_close(
            f"gemv_f16_hsa M={m},N={n}", hsa.gemv_f16(x, w, bias), ref, tol=1e-3
        )

    # ------------------------------------------------------------------
    # 3. RMSNorm / GemmaRMSNorm / FusedAddRMSNorm / GatedRMSNorm
    # ------------------------------------------------------------------
    print("=== 3. Layernorm parity ===")
    for m, n in ((1, 256), (4, 2048), (32, 4096)):
        x = (torch.randn(m, n, dtype=torch.float32, device="cuda") * 0.5).half()
        w = (torch.randn(n, dtype=torch.float32, device="cuda") * 0.1 + 1.0).half()

        # gemma_rms_norm (also test strided view!)
        wide = torch.randn(m, n + 128, dtype=torch.float16, device="cuda")
        x_strided = wide[:, :n]
        ref_g = torch.empty_like(x_strided)
        torch.ops._rocm_C.gemma_rms_norm(ref_g, x_strided, w, 1e-6)
        out_hip = torch.empty_like(x_strided)
        hip.gemma_rms_norm(out_hip, x_strided, w, 1e-6)
        out_hsa = torch.empty_like(x_strided)
        hsa.gemma_rms_norm(out_hsa, x_strided, w, 1e-6)
        _check_close(f"gemma_rms_norm_hip M={m},N={n}", out_hip, ref_g, tol=1e-3)
        _check_close(f"gemma_rms_norm_hsa M={m},N={n}", out_hsa, ref_g, tol=1e-3)

        # fused_add_rms_norm (in-place semantics: output=x)
        r_init = (torch.randn(m, n, dtype=torch.float32, device="cuda") * 0.5).half()
        x_ref, r_ref = x.clone(), r_init.clone()
        torch.ops._rocm_C.fused_add_rms_norm(x_ref, r_ref, w, 1e-6)
        x_hip, r_hip = x.clone(), r_init.clone()
        hip.fused_add_rms_norm(x_hip, r_hip, w, 1e-6)
        x_hsa, r_hsa = x.clone(), r_init.clone()
        hsa.fused_add_rms_norm(x_hsa, r_hsa, w, 1e-6)
        _check_close(f"fused_add_x_hip M={m},N={n}", x_hip, x_ref, tol=1e-3)
        _check_close(f"fused_add_r_hip M={m},N={n}", r_hip, r_ref, tol=1e-3)
        _check_close(f"fused_add_x_hsa M={m},N={n}", x_hsa, x_ref, tol=1e-3)
        _check_close(f"fused_add_r_hsa M={m},N={n}", r_hsa, r_ref, tol=1e-3)

    # gated_rms_norm (silu and sigmoid)
    for act in (0, 1):
        xg = (torch.randn(16, 128, dtype=torch.float32, device="cuda") * 0.5).half()
        zg = (torch.randn(16, 128, dtype=torch.float32, device="cuda") * 0.5).half()
        wg = (torch.randn(128, dtype=torch.float32, device="cuda") * 0.1 + 1.0).half()
        ref_gn = torch.empty_like(xg)
        torch.ops._rocm_C.gated_rms_norm(ref_gn, xg, zg, wg, 1e-6, act)
        out_hip = torch.empty_like(xg)
        hip.gated_rms_norm(out_hip, xg, zg, wg, 1e-6, act)
        out_hsa = torch.empty_like(xg)
        hsa.gated_rms_norm(out_hsa, xg, zg, wg, 1e-6, act)
        _check_close(f"gated_rms_norm_hip act={act}", out_hip, ref_gn, tol=1e-3)
        _check_close(f"gated_rms_norm_hsa act={act}", out_hsa, ref_gn, tol=1e-3)

    # Strided 3D z test (Qwen3.6 GDN _gated_norm_strided_z pattern)
    nt, nh, nd = 4, 16, 128
    x3 = (torch.randn(nt, nh, nd, dtype=torch.float32, device="cuda") * 0.5).half()
    packed = (
        torch.randn(nt, nh * nd * 3, dtype=torch.float32, device="cuda") * 0.5
    ).half()
    z3 = packed[:, nh * nd : nh * nd * 2].view(nt, nh, nd)
    wg3 = (torch.randn(nd, dtype=torch.float32, device="cuda") * 0.1 + 1.0).half()
    ref3 = torch.empty_like(x3)
    torch.ops._rocm_C.gated_rms_norm(
        ref3.view(-1, nd), x3.view(-1, nd), z3, wg3, 1e-6, 0
    )
    hip3 = torch.empty_like(x3)
    hip.gated_rms_norm(hip3.view(-1, nd), x3.view(-1, nd), z3, wg3, 1e-6, 0)
    hsa3 = torch.empty_like(x3)
    hsa.gated_rms_norm(hsa3.view(-1, nd), x3.view(-1, nd), z3, wg3, 1e-6, 0)
    _check_close("gated_rms_norm_strided3d_hip", hip3, ref3, tol=1e-3)
    _check_close("gated_rms_norm_strided3d_hsa", hsa3, ref3, tol=1e-3)

    # ------------------------------------------------------------------
    # 4. mrope_forward_rdna2 (interleaved=True, head_dim=256, rd=64)
    # ------------------------------------------------------------------
    print("=== 4. mRoPE parity ===")
    ntok, nqh, nkh, hd, rd = 4, 16, 2, 256, 64
    for is_neox in (True, False):
        q0 = (
            torch.randn(ntok, nqh * hd, dtype=torch.float32, device="cuda") * 0.5
        ).half()
        k0 = (
            torch.randn(ntok, nkh * hd, dtype=torch.float32, device="cuda") * 0.5
        ).half()
        cos = (
            torch.randn(3, ntok, rd // 2, dtype=torch.float32, device="cuda") * 0.5
        ).half()
        sin = (
            torch.randn(3, ntok, rd // 2, dtype=torch.float32, device="cuda") * 0.5
        ).half()
        qr, kr = q0.clone(), k0.clone()
        torch.ops._rocm_C.mrope_forward_rdna2(
            qr, kr, cos, sin, ntok, nqh, nkh, hd, rd, 11, 11, 10, True, is_neox
        )
        qh, kh = q0.clone(), k0.clone()
        hip.mrope_forward(
            qh, kh, cos, sin, ntok, nqh, nkh, hd, rd, 11, 11, 10, True, is_neox
        )
        qa, ka = q0.clone(), k0.clone()
        hsa.mrope_forward(
            qa, ka, cos, sin, ntok, nqh, nkh, hd, rd, 11, 11, 10, True, is_neox
        )
        _check_close(f"mrope_q_hip neox={is_neox}", qh, qr, tol=1e-3)
        _check_close(f"mrope_k_hip neox={is_neox}", kh, kr, tol=1e-3)
        _check_close(f"mrope_q_hsa neox={is_neox}", qa, qr, tol=1e-3)
        _check_close(f"mrope_k_hsa neox={is_neox}", ka, kr, tol=1e-3)

    # ------------------------------------------------------------------
    # 5. moe_w4a8_gemm (group_size=128 & 32, use_v2_format=False & True)
    # ------------------------------------------------------------------
    print("=== 5. MoE W4A8 g=128 & g=32 parity ===")
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    for group_size, use_v2 in ((128, False), (32, True)):
        m, k, n, e_cnt, topk, bsm = 512, 2048, 512, 16, 4, 8
        a = (torch.randn(m, k, dtype=torch.float32, device="cuda") * 0.25).half()
        w_q = torch.randint(0, 16, (e_cnt, k, n), dtype=torch.uint8, device="cuda")
        b_w = _pack_gptq_w4(w_q)
        z_q = torch.randint(
            4, 12, (e_cnt, k // group_size, n), dtype=torch.uint8, device="cuda"
        )
        b_qz = _pack_qzeros(z_q)
        b_sc = (
            torch.rand(e_cnt, k // group_size, n, dtype=torch.float32, device="cuda")
            * 0.02
            + 0.005
        ).half()
        topk_ids = torch.randint(0, e_cnt, (m, topk), dtype=torch.int32, device="cuda")
        topk_w = torch.softmax(
            torch.randn(m, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, bsm, e_cnt)

        c_ref = torch.zeros((m * topk, n), dtype=torch.float16, device="cuda")
        torch.ops._rocm_C.moe_w4a8_gemm_rdna2(
            a,
            c_ref,
            b_w,
            b_sc,
            b_qz,
            topk_w.new_empty(0),
            sorted_ids,
            expert_ids,
            num_post,
            topk,
            bsm,
            False,
            0,
            use_v2,
            False,
        )
        c_hip = torch.zeros_like(c_ref)
        hip.moe_w4a8_gemm(
            a,
            c_hip,
            b_w,
            b_sc,
            b_qz,
            topk_w.new_empty(0),
            sorted_ids,
            expert_ids,
            num_post,
            topk,
            bsm,
            False,
            0,
            use_v2,
        )
        c_hsa = torch.zeros_like(c_ref)
        hsa.moe_w4a8_gemm(
            a,
            c_hsa,
            b_w,
            b_sc,
            b_qz,
            topk_w.new_empty(0),
            sorted_ids,
            expert_ids,
            num_post,
            topk,
            bsm,
            False,
            0,
            use_v2,
        )
        _check_close(
            f"moe_w4a8_hip g={group_size} v2={use_v2}",
            c_hip,
            c_ref,
            tol=1e-2,
            rel_tol=1e-3,
        )
        _check_close(
            f"moe_w4a8_hsa g={group_size} v2={use_v2}",
            c_hsa,
            c_ref,
            tol=1e-2,
            rel_tol=1e-3,
        )

    # ------------------------------------------------------------------
    # 6. Batched AQL multi-op chain test (Track 2 hsa)
    # ------------------------------------------------------------------
    print("=== 6. Batched AQL multi-op chain parity ===")
    x0 = (torch.randn(1, 2048, dtype=torch.float32, device="cuda") * 0.3).half()
    res0 = (torch.randn(1, 2048, dtype=torch.float32, device="cuda") * 0.3).half()
    nw = (torch.randn(2048, dtype=torch.float32, device="cuda") * 0.1 + 1.0).half()
    w1 = torch.randint(-127, 128, (512, 2048), dtype=torch.int8, device="cuda")
    s1 = (torch.rand(512, dtype=torch.float32, device="cuda") * 0.02 + 0.005).half()
    xr, rr = x0.clone(), res0.clone()
    torch.ops._rocm_C.fused_add_rms_norm(xr, rr, nw, 1e-6)
    yr = torch.ops._rocm_C.gemv_i8_rdna2(xr, w1, s1, None)

    xh, rh = x0.clone(), res0.clone()
    with hsa.batch_scope():
        hsa.fused_add_rms_norm(xh, rh, nw, 1e-6)
        yh = hsa.gemv_i8(xh, w1, s1, None)
    _check_close("batched_aql_norm_gemv_r", rh, rr, tol=1e-3)
    _check_close("batched_aql_norm_gemv_y", yh, yr, tol=1e-3)

    # ------------------------------------------------------------------
    # 7. Track 1 CUDAGraph capture & replay verification
    # ------------------------------------------------------------------
    print("=== 7. Track 1 (hsaco) CUDAGraph capture & replay ===")
    gx = (torch.randn(1, 2048, dtype=torch.float32, device="cuda") * 0.3).half()
    gr = (torch.randn(1, 2048, dtype=torch.float32, device="cuda") * 0.3).half()
    gw = (torch.randn(2048, dtype=torch.float32, device="cuda") * 0.1 + 1.0).half()
    gw_i8 = torch.randint(-127, 128, (512, 2048), dtype=torch.int8, device="cuda")
    gs_i8 = (torch.rand(512, dtype=torch.float32, device="cuda") * 0.02 + 0.005).half()
    g_out = torch.empty((1, 512), dtype=torch.float16, device="cuda")

    # Warmup stream
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        tx, tr = gx.clone(), gr.clone()
        hip.fused_add_rms_norm(tx, tr, gw, 1e-6)
        _ = hip.gemv_i8(tx, gw_i8, gs_i8, None, out=g_out)
    torch.cuda.current_stream().wait_stream(s)

    cg_x, cg_r = gx.clone(), gr.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hip.fused_add_rms_norm(cg_x, cg_r, gw, 1e-6)
        hip.gemv_i8(cg_x, gw_i8, gs_i8, None, out=g_out)
    cg_x.copy_(gx)
    cg_r.copy_(gr)
    g.replay()
    torch.accelerator.synchronize()

    ref_x, ref_r = gx.clone(), gr.clone()
    torch.ops._rocm_C.fused_add_rms_norm(ref_x, ref_r, gw, 1e-6)
    ref_y = torch.ops._rocm_C.gemv_i8_rdna2(ref_x, gw_i8, gs_i8, None)
    _check_close("cudagraph_replay_y", g_out, ref_y, tol=1e-3)
    _check_close("cudagraph_replay_r", cg_r, ref_r, tol=1e-3)

    print("ALL_DIRECT_KERNEL_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
