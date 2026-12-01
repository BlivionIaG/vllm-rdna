# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Track 3 (Plan item 4): Direct /dev/kfd Rust backend wrapper."""

from __future__ import annotations

import ctypes
import os
import struct

import torch


class KfdDirectBackend:
    """Thin Python wrapper around ``libvllm_rdna_kfd.so`` (zero ROCm userspace).

    Because ``/dev/kfd`` owns its own isolated GPUVM space when opened directly
    (distinct from PyTorch's KFD fd), this loader exposes host-staged execution
    for standalone correctness/verification inside Python tests while the
    standalone Rust binary runs purely on KFD without Python or PyTorch.
    """

    def __init__(
        self, lib_dir: str, hsaco_dir: str, pci_bdf: str | None = None
    ) -> None:
        lib_path = os.path.join(lib_dir, "libvllm_rdna_kfd.so")
        if not os.path.isfile(lib_path):
            raise FileNotFoundError(lib_path)
        self.lib = ctypes.CDLL(lib_path)
        self.lib.kfd_direct_init.argtypes = [ctypes.c_char_p]
        self.lib.kfd_direct_init.restype = ctypes.c_int
        self.lib.kfd_direct_alloc.argtypes = [ctypes.c_uint64, ctypes.c_uint32]
        self.lib.kfd_direct_alloc.restype = ctypes.c_uint64
        self.lib.kfd_direct_free.argtypes = [ctypes.c_uint64]
        self.lib.kfd_direct_free.restype = ctypes.c_int
        self.lib.kfd_direct_h2d.argtypes = [
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        self.lib.kfd_direct_h2d.restype = ctypes.c_int
        self.lib.kfd_direct_d2h.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        self.lib.kfd_direct_d2h.restype = ctypes.c_int
        self.lib.kfd_direct_load_hsaco.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.lib.kfd_direct_load_hsaco.restype = ctypes.c_void_p
        self.lib.kfd_direct_enqueue.argtypes = [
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
        ]
        self.lib.kfd_direct_enqueue.restype = ctypes.c_int
        self.lib.kfd_direct_submit_and_wait.argtypes = []
        self.lib.kfd_direct_submit_and_wait.restype = ctypes.c_int

        if pci_bdf is None:
            pci_bdf = os.getenv("VLLM_RDNA_DIRECT_BDF") or None
        if pci_bdf is None and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(
                torch.accelerator.current_device_index()
            )
            pci_bus = getattr(props, "pci_bus_id", None)
            pci_dev = getattr(props, "pci_device_id", None)
            pci_dom = getattr(props, "pci_domain_id", 0)
            if pci_bus is not None and pci_dev is not None:
                pci_bdf = f"{pci_dom:04x}:{pci_bus:02x}:{pci_dev:02x}.0"

        bdf_b = pci_bdf.encode() if pci_bdf else None
        rc = self.lib.kfd_direct_init(bdf_b)
        if rc != 0:
            raise RuntimeError(f"kfd_direct_init failed: {rc}")

        self.hsaco_dir = hsaco_dir
        self._kernels: dict[str, ctypes.c_void_p] = {}
        variant = os.getenv("VLLM_RDNA_DIRECT_VARIANT", "raw").strip().lower()
        suffix = "_opt.hsaco" if variant == "opt" else ".hsaco"
        hsaco_path = os.path.join(hsaco_dir, f"gemm_w8a8_i8_direct{suffix}")
        if not os.path.isfile(hsaco_path):
            hsaco_path = os.path.join(hsaco_dir, "gemm_w8a8_i8_direct.hsaco")
        if os.path.isfile(hsaco_path):
            for sym in (
                "w8a8_act_quant_per_token_direct",
                "gemm_w8a8_i8_d1",
                "gemm_w8a8_i8_d6",
                "gemm_w8a8_i8_d7",
            ):
                h = self.lib.kfd_direct_load_hsaco(hsaco_path.encode(), sym.encode())
                if h:
                    self._kernels[sym] = h

    def _alloc_and_copy(self, t: torch.Tensor) -> int:
        tc = t.detach().cpu().contiguous()
        nbytes = max(tc.numel() * tc.element_size(), 64)
        va = self.lib.kfd_direct_alloc(nbytes, 0)
        if not va:
            raise RuntimeError(f"kfd_direct_alloc({nbytes}) failed")
        if tc.numel() > 0:
            rc = self.lib.kfd_direct_h2d(
                va, tc.data_ptr(), tc.numel() * tc.element_size()
            )
            if rc != 0:
                self.lib.kfd_direct_free(va)
                raise RuntimeError(f"kfd_direct_h2d failed: {rc}")
        return va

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
        if "w8a8_act_quant_per_token_direct" not in self._kernels:
            raise RuntimeError("W8A8 kernels not loaded in KfdDirectBackend")
        m, k = x.shape
        n = w_i8.shape[0]
        if m == 0 or n == 0 or k == 0:
            return torch.empty((m, n), dtype=torch.float16, device=x.device)

        from vllm.rdna_direct.hip_loader import _pick_design

        alloc_addrs: list[int] = []
        try:
            x_va = self._alloc_and_copy(x)
            alloc_addrs.append(x_va)
            w_va = self._alloc_and_copy(w_i8)
            alloc_addrs.append(w_va)
            ws_va = self._alloc_and_copy(w_scale)
            alloc_addrs.append(ws_va)
            b_va = self._alloc_and_copy(bias) if bias is not None else 0
            if b_va:
                alloc_addrs.append(b_va)
            cs_va = (
                self._alloc_and_copy(w_colsum) if (asym and w_colsum is not None) else 0
            )
            if cs_va:
                alloc_addrs.append(cs_va)
            sh_va = self._alloc_and_copy(shift) if shift is not None else 0
            if sh_va:
                alloc_addrs.append(sh_va)

            a_i8_va = self.lib.kfd_direct_alloc(max(m * k, 64), 0)
            alloc_addrs.append(a_i8_va)
            a_sc_va = self.lib.kfd_direct_alloc(max(2 * m * 4, 64), 0)
            alloc_addrs.append(a_sc_va)
            a_base_va = a_sc_va + m * 4
            out_va = self.lib.kfd_direct_alloc(max(m * n * 2, 64), 0)
            alloc_addrs.append(out_va)

            qargs = struct.pack(
                "<QQQQQiii",
                x_va,
                a_i8_va,
                a_sc_va,
                a_base_va,
                sh_va,
                m,
                k,
                1 if asym else 0,
            )
            rc = self.lib.kfd_direct_enqueue(
                self._kernels["w8a8_act_quant_per_token_direct"],
                m,
                1,
                1,
                256,
                1,
                1,
                0,
                qargs,
                len(qargs),
                0,
                0,
            )
            if rc != 0:
                raise RuntimeError(f"kfd_direct_enqueue(quant) failed: {rc}")

            kname, bm, bn, threads = _pick_design(m, n)
            ntm = (m + bm - 1) // bm
            ntn = (n + bn - 1) // bn
            gargs = struct.pack(
                "<QQQQQQQQiii",
                a_i8_va,
                w_va,
                a_sc_va,
                a_base_va if asym else 0,
                cs_va,
                ws_va,
                b_va,
                out_va,
                m,
                n,
                k,
            )
            rc = self.lib.kfd_direct_enqueue(
                self._kernels[kname],
                ntm * ntn,
                1,
                1,
                threads,
                1,
                1,
                0,
                gargs,
                len(gargs),
                1,
                1,
            )
            if rc != 0:
                raise RuntimeError(f"kfd_direct_enqueue(gemm) failed: {rc}")
            rc = self.lib.kfd_direct_submit_and_wait()
            if rc != 0:
                raise RuntimeError(f"kfd_direct_submit_and_wait failed: {rc}")

            out_cpu = torch.empty((m, n), dtype=torch.float16)
            rc = self.lib.kfd_direct_d2h(out_cpu.data_ptr(), out_va, m * n * 2)
            if rc != 0:
                raise RuntimeError(f"kfd_direct_d2h failed: {rc}")
            return out_cpu.to(device=x.device)
        finally:
            for va in alloc_addrs:
                self.lib.kfd_direct_free(va)
