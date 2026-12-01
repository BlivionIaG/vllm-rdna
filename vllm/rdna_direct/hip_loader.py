# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Track 1: Torch-free HIP ``.hsaco`` loader over ``libhip_direct.so``."""

from __future__ import annotations

import ctypes
import json
import os

import torch


class _W8A8Scratch:
    def __init__(self) -> None:
        self.a_i8: torch.Tensor | None = None
        self.a_scale: torch.Tensor | None = None
        self.cap_elems = 0
        self.cap_rows = 0

    def get(
        self, m: int, k: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need_elems = m * k
        if self.a_i8 is None or self.cap_elems < need_elems:
            self.a_i8 = torch.empty(need_elems, dtype=torch.int8, device=device)
            self.cap_elems = need_elems
        if self.a_scale is None or self.cap_rows < m:
            self.a_scale = torch.empty(2 * m, dtype=torch.float32, device=device)
            self.cap_rows = m
        return self.a_i8, self.a_scale


def _pick_design(m: int, n: int) -> tuple[str, int, int, int]:
    if n <= 384 and m >= 512:
        return "gemm_w8a8_i8_d7", 64, 64, 64
    if m <= 256 or n <= 384:
        return "gemm_w8a8_i8_d6", 64, 128, 128
    return "gemm_w8a8_i8_d1", 128, 128, 128


class HipDirectBackend:
    """Loads ``gemm_w8a8_i8_direct*.hsaco`` via ``libhip_direct.so``."""

    def __init__(self, lib_dir: str, hsaco_dir: str) -> None:
        lib_path = os.path.join(lib_dir, "libhip_direct.so")
        if not os.path.isfile(lib_path):
            raise FileNotFoundError(lib_path)
        self.lib = ctypes.CDLL(lib_path)
        self.lib.hip_direct_init.argtypes = []
        self.lib.hip_direct_init.restype = ctypes.c_int
        self.lib.hip_direct_load_hsaco.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.lib.hip_direct_load_hsaco.restype = ctypes.c_void_p
        self.lib.hip_direct_launch_w8a8_quant.argtypes = [
            ctypes.c_void_p,  # kernel
            ctypes.c_uint64,  # x
            ctypes.c_uint64,  # a_i8
            ctypes.c_uint64,  # a_scale
            ctypes.c_uint64,  # a_base
            ctypes.c_uint64,  # chan_shift
            ctypes.c_int,  # M
            ctypes.c_int,  # K
            ctypes.c_int,  # asym
            ctypes.c_uint64,  # stream
        ]
        self.lib.hip_direct_launch_w8a8_quant.restype = ctypes.c_int
        self.lib.hip_direct_launch_w8a8_gemm.argtypes = [
            ctypes.c_void_p,  # kernel
            ctypes.c_uint32,  # grid_x
            ctypes.c_uint32,  # block_x
            ctypes.c_uint64,  # A
            ctypes.c_uint64,  # W
            ctypes.c_uint64,  # a_scale
            ctypes.c_uint64,  # a_base
            ctypes.c_uint64,  # w_colsum
            ctypes.c_uint64,  # w_scale
            ctypes.c_uint64,  # bias
            ctypes.c_uint64,  # Cout
            ctypes.c_int,  # M
            ctypes.c_int,  # N
            ctypes.c_int,  # K
            ctypes.c_uint64,  # stream
        ]
        self.lib.hip_direct_launch_w8a8_gemm.restype = ctypes.c_int

        rc = self.lib.hip_direct_init()
        if rc != 0:
            raise RuntimeError(f"hip_direct_init failed: {rc}")

        self.hsaco_dir = hsaco_dir
        manifest_path = os.path.join(hsaco_dir, "manifest.json")
        if os.path.isfile(manifest_path):
            with open(manifest_path, encoding="utf-8") as mf:
                self.manifest = json.load(mf)
        else:
            self.manifest = {}
        self._kernels: dict[str, ctypes.c_void_p] = {}
        self._scratch: dict[int, _W8A8Scratch] = {}

        variant = os.getenv("VLLM_RDNA_DIRECT_VARIANT", "raw").strip().lower()
        suffix = "_opt.hsaco" if variant == "opt" else ".hsaco"
        hsaco_path = os.path.join(hsaco_dir, f"gemm_w8a8_i8_direct{suffix}")
        if not os.path.isfile(hsaco_path):
            hsaco_path = os.path.join(hsaco_dir, "gemm_w8a8_i8_direct.hsaco")
        if not os.path.isfile(hsaco_path):
            raise FileNotFoundError(hsaco_path)

        for sym in (
            "w8a8_act_quant_per_token_direct",
            "gemm_w8a8_i8_d1",
            "gemm_w8a8_i8_d6",
            "gemm_w8a8_i8_d7",
        ):
            handle = self.lib.hip_direct_load_hsaco(hsaco_path.encode(), sym.encode())
            if not handle:
                raise RuntimeError(f"Failed to load {sym} from {hsaco_path}")
            self._kernels[sym] = handle

    def gemm_w8a8_i8(
        self,
        x: torch.Tensor,
        w_i8: torch.Tensor,
        w_scale: torch.Tensor,
        bias: torch.Tensor | None,
        w_colsum: torch.Tensor | None,
        asym: bool,
        shift: torch.Tensor | None,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = w_i8.contiguous()
        s_c = w_scale.contiguous()
        m, k = x_c.shape
        n = w_c.shape[0]
        out = torch.empty((m, n), dtype=torch.float16, device=x_c.device)
        if m == 0 or n == 0 or k == 0:
            return out

        dev_idx = x_c.device.index or 0
        sc = self._scratch.setdefault(dev_idx, _W8A8Scratch())
        a_i8, a_scale = sc.get(m, k, x_c.device)
        a_base_ptr = a_scale.data_ptr() + m * 4
        stream = torch.cuda.current_stream(x_c.device).cuda_stream

        b_c = bias.contiguous() if bias is not None else None
        cs_c = w_colsum.contiguous() if (asym and w_colsum is not None) else None
        sh_c = shift.contiguous() if shift is not None else None

        rc = self.lib.hip_direct_launch_w8a8_quant(
            self._kernels["w8a8_act_quant_per_token_direct"],
            x_c.data_ptr(),
            a_i8.data_ptr(),
            a_scale.data_ptr(),
            a_base_ptr,
            sh_c.data_ptr() if sh_c is not None else 0,
            m,
            k,
            1 if asym else 0,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"hip_direct_launch_w8a8_quant failed: {rc}")

        kname, bm, bn, threads = _pick_design(m, n)
        ntm = (m + bm - 1) // bm
        ntn = (n + bn - 1) // bn
        rc = self.lib.hip_direct_launch_w8a8_gemm(
            self._kernels[kname],
            ntm * ntn,
            threads,
            a_i8.data_ptr(),
            w_c.data_ptr(),
            a_scale.data_ptr(),
            a_base_ptr if asym else 0,
            cs_c.data_ptr() if cs_c is not None else 0,
            s_c.data_ptr(),
            b_c.data_ptr() if b_c is not None else 0,
            out.data_ptr(),
            m,
            n,
            k,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"hip_direct_launch_w8a8_gemm failed: {rc}")
        return out
