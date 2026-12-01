# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Track 2 (Plan item 3): Direct HSA AQL queue dispatcher over PyTorch pointers."""

from __future__ import annotations

import ctypes
import os
import struct

import torch

from vllm.rdna_direct.hip_loader import _pick_design, _W8A8Scratch


class HsaAqlBackend:
    """Dispatches ``.hsaco`` kernels via ``libhsa_aql_runner.so`` (AQL doorbell)."""

    def __init__(self, lib_dir: str, hsaco_dir: str) -> None:
        lib_path = os.path.join(lib_dir, "libhsa_aql_runner.so")
        if not os.path.isfile(lib_path):
            raise FileNotFoundError(lib_path)
        self.lib = ctypes.CDLL(lib_path)
        self.lib.hsa_direct_init.argtypes = [ctypes.c_char_p]
        self.lib.hsa_direct_init.restype = ctypes.c_int
        self.lib.hsa_direct_load_hsaco.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.lib.hsa_direct_load_hsaco.restype = ctypes.c_void_p
        self.lib.hsa_direct_enqueue.argtypes = [
            ctypes.c_void_p,  # kernel handle
            ctypes.c_uint32,  # grid_blocks_x
            ctypes.c_uint32,  # grid_blocks_y
            ctypes.c_uint32,  # grid_blocks_z
            ctypes.c_uint32,  # block_dim_x
            ctypes.c_uint32,  # block_dim_y
            ctypes.c_uint32,  # block_dim_z
            ctypes.c_uint32,  # dynamic_lds_bytes
            ctypes.c_void_p,  # kernarg_bytes
            ctypes.c_uint32,  # kernarg_len
            ctypes.c_int,  # ring_doorbell
            ctypes.c_int,  # barrier_bit
            ctypes.c_int,  # attach_completion_signal
        ]
        self.lib.hsa_direct_enqueue.restype = ctypes.c_int
        self.lib.hsa_direct_submit_and_wait.argtypes = []
        self.lib.hsa_direct_submit_and_wait.restype = ctypes.c_int

        bdf = None
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(
                torch.accelerator.current_device_index()
            )
            pci_bus = getattr(props, "pci_bus_id", None)
            pci_dev = getattr(props, "pci_device_id", None)
            pci_dom = getattr(props, "pci_domain_id", 0)
            if pci_bus is not None and pci_dev is not None:
                bdf = f"{pci_dom:04x}:{pci_bus:02x}:{pci_dev:02x}.0".encode()

        rc = self.lib.hsa_direct_init(bdf)
        if rc != 0:
            raise RuntimeError(f"hsa_direct_init failed: {rc}")

        variant = os.getenv("VLLM_RDNA_DIRECT_VARIANT", "raw").strip().lower()
        suffix = "_opt.hsaco" if variant == "opt" else ".hsaco"
        hsaco_path = os.path.join(hsaco_dir, f"gemm_w8a8_i8_direct{suffix}")
        if not os.path.isfile(hsaco_path):
            hsaco_path = os.path.join(hsaco_dir, "gemm_w8a8_i8_direct.hsaco")
        if not os.path.isfile(hsaco_path):
            raise FileNotFoundError(hsaco_path)

        self._kernels: dict[str, ctypes.c_void_p] = {}
        for sym in (
            "w8a8_act_quant_per_token_direct",
            "gemm_w8a8_i8_d1",
            "gemm_w8a8_i8_d6",
            "gemm_w8a8_i8_d7",
        ):
            handle = self.lib.hsa_direct_load_hsaco(hsaco_path.encode(), sym.encode())
            if not handle:
                raise RuntimeError(f"HSA failed to load {sym} from {hsaco_path}")
            self._kernels[sym] = handle

        self._scratch: dict[int, _W8A8Scratch] = {}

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

        b_c = bias.contiguous() if bias is not None else None
        cs_c = w_colsum.contiguous() if (asym and w_colsum is not None) else None
        sh_c = shift.contiguous() if shift is not None else None

        # Ensure PyTorch's stream produced inputs before direct HSA AQL consumes them.
        torch.cuda.current_stream(x_c.device).synchronize()

        # Enqueue quant (no doorbell yet) -> barrier -> GEMM -> doorbell + wait.
        quant_args = struct.pack(
            "<QQQQQiii",
            x_c.data_ptr(),
            a_i8.data_ptr(),
            a_scale.data_ptr(),
            a_base_ptr,
            sh_c.data_ptr() if sh_c is not None else 0,
            m,
            k,
            1 if asym else 0,
        )
        rc = self.lib.hsa_direct_enqueue(
            self._kernels["w8a8_act_quant_per_token_direct"],
            m,
            1,
            1,
            256,
            1,
            1,
            0,
            quant_args,
            len(quant_args),
            0,  # ring_doorbell=0 (batch with GEMM)
            0,  # barrier_bit=0
            0,  # no signal on quant
        )
        if rc != 0:
            raise RuntimeError(f"hsa_direct_enqueue(quant) failed: {rc}")

        kname, bm, bn, threads = _pick_design(m, n)
        ntm = (m + bm - 1) // bm
        ntn = (n + bn - 1) // bn
        gemm_args = struct.pack(
            "<QQQQQQQQiii",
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
        )
        rc = self.lib.hsa_direct_enqueue(
            self._kernels[kname],
            ntm * ntn,
            1,
            1,
            threads,
            1,
            1,
            0,
            gemm_args,
            len(gemm_args),
            0,  # submit_and_wait rings doorbell
            1,  # barrier_bit=1: wait for quant completion
            1,  # attach completion signal
        )
        if rc != 0:
            raise RuntimeError(f"hsa_direct_enqueue(gemm) failed: {rc}")
        rc = self.lib.hsa_direct_submit_and_wait()
        if rc != 0:
            raise RuntimeError(f"hsa_direct_submit_and_wait failed: {rc}")
        return out
