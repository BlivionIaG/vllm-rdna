#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""40-layer Qwen3.6-35B-A3B decode-step microbenchmark (rocm_less study).

Compares end-to-end 40-layer decode kernel sequence latency across 6 modes:
  1. PyTorch eager (_rocm_C ops)
  2. PyTorch CUDAGraph replay (_rocm_C ops)
  3. Track 1 hsaco eager (libhip_direct.so, zero PyTorch op dispatcher)
  4. Track 1 hsaco CUDAGraph replay
  5. Track 2 hsa whole-step batched AQL queue (1 doorbell ring + 1 wait)
  6. Track 2 hsa recorded C-side AQL plan replay (hsa_direct_plan_replay)
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch


def _verify_idle_bdf(expected_bdf: str) -> None:
    props = torch.cuda.get_device_properties(0)
    actual = (
        f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    )
    if actual.lower() != expected_bdf.lower():
        raise RuntimeError(f"HIP device 0 is {actual}, expected {expected_bdf}")
    print(f"Verified HIP device 0 -> {actual} ({props.gcnArchName})")


def _time_ms(fn, warmup: int = 5, iters: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.accelerator.synchronize()
    return (time.perf_counter() - t0) * 1e3 / iters


def _make_gemv_pair(n: int, k: int, dev: torch.device):
    w = torch.randint(-64, 64, (n, k), dtype=torch.int8, device=dev)
    s = (torch.rand(n, dtype=torch.float32, device=dev) * 0.01 + 0.005).half()
    return w, s


def _bench_one_m(m: int, weights: dict, hip, hsa, dev: torch.device) -> dict:
    hidden = weights["hidden"]
    n_layers = weights["n_layers"]
    nw = weights["nw"]
    qknw = weights["qknw"]
    gnw = weights["gnw"]
    w_qkvz, s_qkvz = weights["qkvz"]
    w_gdn_o, s_gdn_o = weights["gdn_o"]
    w_qkv, s_qkv = weights["qkv"]
    w_o, s_o = weights["o"]
    w_se_up, s_se_up = weights["se_up"]
    w_se_dn, s_se_dn = weights["se_dn"]
    w_lm, s_lm = weights["lm"]

    x_init = (torch.randn(m, hidden, dtype=torch.float32, device=dev) * 0.1).half()
    r_init = (torch.randn(m, hidden, dtype=torch.float32, device=dev) * 0.1).half()
    x = x_init.clone()
    r = r_init.clone()
    z_gdn = (torch.randn(m * 16, 128, dtype=torch.float32, device=dev) * 0.1).half()
    x_gdn = (torch.randn(m * 16, 128, dtype=torch.float32, device=dev) * 0.1).half()
    cos = (torch.randn(3, m, 32, dtype=torch.float32, device=dev) * 0.2).half()
    sin = (torch.randn(3, m, 32, dtype=torch.float32, device=dev) * 0.2).half()

    out_qkvz = torch.empty((m, 4096), dtype=torch.float16, device=dev)
    out_gdn_o = torch.empty((m, hidden), dtype=torch.float16, device=dev)
    out_gdn_norm = torch.empty_like(x_gdn)
    out_qkv = torch.empty((m, 2560), dtype=torch.float16, device=dev)
    out_qn = torch.empty((m * 8, 256), dtype=torch.float16, device=dev)
    out_kn = torch.empty((m * 1, 256), dtype=torch.float16, device=dev)
    out_o = torch.empty((m, hidden), dtype=torch.float16, device=dev)
    out_se_up = torch.empty((m, 512), dtype=torch.float16, device=dev)
    se_in = out_se_up[:, :256].contiguous()
    out_se_dn = torch.empty((m, hidden), dtype=torch.float16, device=dev)
    out_final = torch.empty((m, hidden), dtype=torch.float16, device=dev)
    out_lm = torch.empty((m, 61440), dtype=torch.float16, device=dev)

    def run_torch_eager() -> torch.Tensor:
        x.copy_(x_init)
        r.copy_(r_init)
        for lyr in range(n_layers):
            torch.ops._rocm_C.fused_add_rms_norm(x, r, nw, 1e-6)
            if lyr % 4 == 3:
                torch.ops._rocm_C.gemv_i8_rdna2(x, w_qkv, s_qkv, None)
                q_v = out_qkv[:, :2048].reshape(m * 8, 256)
                k_v = out_qkv[:, 2048:2304].reshape(m * 1, 256)
                torch.ops._rocm_C.gemma_rms_norm(out_qn, q_v, qknw, 1e-6)
                torch.ops._rocm_C.gemma_rms_norm(out_kn, k_v, qknw, 1e-6)
                q_2d = out_qn.view(m, 2048)
                k_2d = out_kn.view(m, 256)
                torch.ops._rocm_C.mrope_forward_rdna2(
                    q_2d, k_2d, cos, sin, m, 8, 1, 256, 64, 11, 11, 10, True, True
                )
                torch.ops._rocm_C.gemv_i8_rdna2(q_2d, w_o, s_o, None)
            else:
                torch.ops._rocm_C.gemv_i8_rdna2(x, w_qkvz, s_qkvz, None)
                torch.ops._rocm_C.gated_rms_norm(
                    out_gdn_norm, x_gdn, z_gdn, gnw, 1e-6, 0
                )
                torch.ops._rocm_C.gemv_i8_rdna2(x, w_gdn_o, s_gdn_o, None)
            torch.ops._rocm_C.fused_add_rms_norm(x, r, nw, 1e-6)
            torch.ops._rocm_C.gemv_i8_rdna2(x, w_se_up, s_se_up, None)
            torch.ops._rocm_C.gemv_i8_rdna2(se_in, w_se_dn, s_se_dn, None)
        torch.ops._rocm_C.gemma_rms_norm(out_final, x, nw, 1e-6)
        return torch.ops._rocm_C.gemv_i8_rdna2(out_final, w_lm, s_lm, None)

    def run_backend(bk, reuse_out: bool) -> torch.Tensor:
        if not reuse_out:
            x.copy_(x_init)
            r.copy_(r_init)
        for lyr in range(n_layers):
            bk.fused_add_rms_norm(x, r, nw, 1e-6)
            if lyr % 4 == 3:
                bk.gemv_i8(x, w_qkv, s_qkv, None, out=out_qkv)
                q_v = out_qkv[:, :2048].reshape(m * 8, 256)
                k_v = out_qkv[:, 2048:2304].reshape(m * 1, 256)
                bk.gemma_rms_norm(out_qn, q_v, qknw, 1e-6)
                bk.gemma_rms_norm(out_kn, k_v, qknw, 1e-6)
                q_2d = out_qn.view(m, 2048)
                k_2d = out_kn.view(m, 256)
                bk.mrope_forward(
                    q_2d, k_2d, cos, sin, m, 8, 1, 256, 64, 11, 11, 10, True, True
                )
                bk.gemv_i8(q_2d, w_o, s_o, None, out=out_o)
            else:
                bk.gemv_i8(x, w_qkvz, s_qkvz, None, out=out_qkvz)
                bk.gated_rms_norm(out_gdn_norm, x_gdn, z_gdn, gnw, 1e-6, 0)
                bk.gemv_i8(x, w_gdn_o, s_gdn_o, None, out=out_gdn_o)
            bk.fused_add_rms_norm(x, r, nw, 1e-6)
            bk.gemv_i8(x, w_se_up, s_se_up, None, out=out_se_up)
            bk.gemv_i8(se_in, w_se_dn, s_se_dn, None, out=out_se_dn)
        bk.gemma_rms_norm(out_final, x, nw, 1e-6)
        return bk.gemv_i8(out_final, w_lm, s_lm, None, out=out_lm)

    def run_torch_static() -> None:
        for lyr in range(n_layers):
            torch.ops._rocm_C.fused_add_rms_norm(x, r, nw, 1e-6)
            if lyr % 4 == 3:
                out_qkv.copy_(torch.ops._rocm_C.gemv_i8_rdna2(x, w_qkv, s_qkv, None))
                q_v = out_qkv[:, :2048].reshape(m * 8, 256)
                k_v = out_qkv[:, 2048:2304].reshape(m * 1, 256)
                torch.ops._rocm_C.gemma_rms_norm(out_qn, q_v, qknw, 1e-6)
                torch.ops._rocm_C.gemma_rms_norm(out_kn, k_v, qknw, 1e-6)
                q_2d = out_qn.view(m, 2048)
                k_2d = out_kn.view(m, 256)
                torch.ops._rocm_C.mrope_forward_rdna2(
                    q_2d, k_2d, cos, sin, m, 8, 1, 256, 64, 11, 11, 10, True, True
                )
                torch.ops._rocm_C.gemv_i8_rdna2(q_2d, w_o, s_o, None)
            else:
                torch.ops._rocm_C.gemv_i8_rdna2(x, w_qkvz, s_qkvz, None)
                torch.ops._rocm_C.gated_rms_norm(
                    out_gdn_norm, x_gdn, z_gdn, gnw, 1e-6, 0
                )
                torch.ops._rocm_C.gemv_i8_rdna2(x, w_gdn_o, s_gdn_o, None)
            torch.ops._rocm_C.fused_add_rms_norm(x, r, nw, 1e-6)
            out_se_up.copy_(torch.ops._rocm_C.gemv_i8_rdna2(x, w_se_up, s_se_up, None))
            torch.ops._rocm_C.gemv_i8_rdna2(se_in, w_se_dn, s_se_dn, None)
        torch.ops._rocm_C.gemma_rms_norm(out_final, x, nw, 1e-6)
        torch.ops._rocm_C.gemv_i8_rdna2(out_final, w_lm, s_lm, None)

    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cap):
        run_torch_static()
    torch.cuda.current_stream().wait_stream(s_cap)
    cg_torch = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_torch):
        run_torch_static()

    with torch.cuda.stream(s_cap):
        run_backend(hip, reuse_out=True)
    torch.cuda.current_stream().wait_stream(s_cap)
    cg_hsaco = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_hsaco):
        run_backend(hip, reuse_out=True)

    def run_hsa_batched():
        x.copy_(x_init)
        r.copy_(r_init)
        with hsa.batch_scope():
            return run_backend(hsa, reuse_out=True)

    with hsa.record_plan() as hsa_plan:
        run_backend(hsa, reuse_out=True)

    x.copy_(x_init)
    r.copy_(r_init)
    ref_hsaco = run_backend(hip, reuse_out=True).clone()
    torch.accelerator.synchronize()
    got_hsa = run_hsa_batched().clone()
    max_diff = float((got_hsa - ref_hsaco).abs().max().item())
    assert max_diff <= 1e-3, f"batched hsa vs hsaco mismatch at M={m}: {max_diff}"

    x.copy_(x_init)
    r.copy_(r_init)
    torch.accelerator.synchronize()
    hsa.replay_plan(hsa_plan)
    max_diff_plan = float((out_lm - ref_hsaco).abs().max().item())
    assert max_diff_plan <= 1e-3, (
        f"hsa plan vs hsaco mismatch at M={m}: {max_diff_plan}"
    )

    ms_torch_eager = _time_ms(run_torch_eager)
    ms_torch_cg = _time_ms(cg_torch.replay)
    ms_hsaco_eager = _time_ms(lambda: run_backend(hip, reuse_out=False))
    ms_hsaco_cg = _time_ms(cg_hsaco.replay)
    ms_hsa_batched = _time_ms(run_hsa_batched)
    ms_hsa_plan = _time_ms(lambda: hsa.replay_plan(hsa_plan))
    hsa.destroy_plan(hsa_plan)

    row = {
        "m": m,
        "num_layers": n_layers,
        "max_diff_hsa_vs_hsaco": max_diff,
        "max_diff_plan_vs_hsaco": max_diff_plan,
        "torch_eager_ms": round(ms_torch_eager, 3),
        "torch_cudagraph_ms": round(ms_torch_cg, 3),
        "hsaco_eager_ms": round(ms_hsaco_eager, 3),
        "hsaco_cudagraph_ms": round(ms_hsaco_cg, 3),
        "hsa_batched_aql_ms": round(ms_hsa_batched, 3),
        "hsa_aql_plan_replay_ms": round(ms_hsa_plan, 3),
    }
    print(
        f"[40L decode M={m}] "
        f"torch_eager={ms_torch_eager:.2f}ms, "
        f"torch_cg={ms_torch_cg:.2f}ms, "
        f"hsaco_eager={ms_hsaco_eager:.2f}ms, "
        f"hsaco_cg={ms_hsaco_cg:.2f}ms, "
        f"hsa_batched_aql={ms_hsa_batched:.2f}ms, "
        f"hsa_aql_plan_replay={ms_hsa_plan:.2f}ms (max_diff={max_diff_plan:.2e})"
    )
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdf", default="0000:d2:00.0")
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--hsaco-dir", required=True)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    _verify_idle_bdf(args.bdf)
    import vllm._custom_ops  # noqa: F401
    from vllm.rdna_direct.hip_loader import HipDirectBackend
    from vllm.rdna_direct.hsa_loader import HsaAqlBackend

    dev = torch.device("cuda")
    hip = HipDirectBackend(args.lib_dir, args.hsaco_dir)
    hsa = HsaAqlBackend(args.lib_dir, args.hsaco_dir)

    hidden = 2048
    torch.manual_seed(7)
    weights = {
        "hidden": hidden,
        "n_layers": 40,
        "nw": (torch.ones(hidden, dtype=torch.float16, device=dev) * 0.5).contiguous(),
        "qknw": (torch.ones(256, dtype=torch.float16, device=dev) * 0.5).contiguous(),
        "gnw": (torch.ones(128, dtype=torch.float16, device=dev) * 0.5).contiguous(),
        "qkvz": _make_gemv_pair(4096, hidden, dev),
        "gdn_o": _make_gemv_pair(hidden, hidden, dev),
        "qkv": _make_gemv_pair(2560, hidden, dev),
        "o": _make_gemv_pair(hidden, 2048, dev),
        "se_up": _make_gemv_pair(512, hidden, dev),
        "se_dn": _make_gemv_pair(hidden, 256, dev),
        "lm": _make_gemv_pair(61440, hidden, dev),
    }

    all_results = [_bench_one_m(m, weights, hip, hsa, dev) for m in (1, 4)]

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump({"bdf": args.bdf, "results": all_results}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
