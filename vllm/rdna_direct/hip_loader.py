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


class _MoeW4A8Scratch:
    def __init__(self) -> None:
        self.a_i8: torch.Tensor | None = None
        self.a_scale: torch.Tensor | None = None
        self.a_sum: torch.Tensor | None = None
        self.cap_a = 0
        self.cap_meta = 0

    def get(
        self, tiles: int, size_k: int, groups: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        need_a = tiles * size_k * 8
        need_meta = tiles * groups * 8
        if self.a_i8 is None or self.cap_a < need_a:
            self.a_i8 = torch.empty(need_a, dtype=torch.int8, device=device)
            self.cap_a = need_a
        if self.a_scale is None or self.cap_meta < need_meta:
            self.a_scale = torch.empty(need_meta, dtype=torch.float32, device=device)
            self.a_sum = torch.empty(need_meta, dtype=torch.int32, device=device)
            self.cap_meta = need_meta
        return self.a_i8, self.a_scale, self.a_sum


def _pick_design(m: int, n: int) -> tuple[str, int, int, int]:
    if n <= 384 and m >= 512:
        return "gemm_w8a8_i8_d7", 64, 64, 64
    if m <= 256 or n <= 384:
        return "gemm_w8a8_i8_d6", 64, 128, 128
    return "gemm_w8a8_i8_d1", 128, 128, 128


def _pick_waves(n: int) -> int:
    if n >= 1152:
        return 8
    if n >= 576:
        return 4
    if n >= 288:
        return 2
    return 1


def _pick_gemv_mt(m: int, f16: bool = False) -> tuple[int, bool]:
    if m <= 8:
        return m, False
    if not f16 and m <= 12:
        return 12, True
    if m <= 16:
        return 16, True
    if m <= 24:
        return 24, True
    return 32, True


def _pick_norm_block_dim(n: int) -> int:
    if n <= 512:
        return 128
    if n <= 2048:
        return 256
    if n <= 8192:
        return 512
    return 1024


class HipDirectBackend:
    """Loads prebuilt ``gfx1030`` ``.hsaco`` kernels via ``libhip_direct.so``."""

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
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        self.lib.hip_direct_launch_w8a8_quant.restype = ctypes.c_int

        self.lib.hip_direct_launch_w8a8_gemm.argtypes = [
            ctypes.c_void_p,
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
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        self.lib.hip_direct_launch_w8a8_gemm.restype = ctypes.c_int

        self.lib.hip_direct_launch_moe_quant.argtypes = [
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
        self.lib.hip_direct_launch_moe_quant.restype = ctypes.c_int

        self.lib.hip_direct_launch_moe_gemm.argtypes = [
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
        self.lib.hip_direct_launch_moe_gemm.restype = ctypes.c_int

        self.lib.hip_direct_launch_gemv_i8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        self.lib.hip_direct_launch_gemv_i8.restype = ctypes.c_int

        self.lib.hip_direct_launch_gemv_f16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        self.lib.hip_direct_launch_gemv_f16.restype = ctypes.c_int

        self.lib.hip_direct_launch_rms_norm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_uint64,
        ]
        self.lib.hip_direct_launch_rms_norm.restype = ctypes.c_int

        self.lib.hip_direct_launch_fused_add_rms_norm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_uint64,
        ]
        self.lib.hip_direct_launch_fused_add_rms_norm.restype = ctypes.c_int

        self.lib.hip_direct_launch_gated_rms_norm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        self.lib.hip_direct_launch_gated_rms_norm.restype = ctypes.c_int

        self.lib.hip_direct_launch_mrope.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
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
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        self.lib.hip_direct_launch_mrope.restype = ctypes.c_int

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
        self._moe_scratch: dict[int, _MoeW4A8Scratch] = {}

        self._load_group(
            "gemv_i8_direct",
            [f"gemv_i8_w{w}_m{m}" for w in (1, 2, 4, 8) for m in range(1, 9)]
            + [f"gemv_i8_w{w}_m{m}_g" for w in (1, 2, 4, 8) for m in (12, 16, 24, 32)]
            + [f"gemv_f16_w{w}_m{m}" for w in (1, 2, 4, 8) for m in range(1, 9)]
            + [f"gemv_f16_w8_m{m}_g" for m in (16, 24, 32)],
            required=False,
        )
        self._load_group(
            "norm_rope_direct",
            [
                f"{op}_b{bd}"
                for op in (
                    "rms_norm",
                    "gemma_rms_norm",
                    "fused_add_rms_norm",
                    "gated_rms_norm",
                )
                for bd in (128, 256, 512, 1024)
            ]
            + ["mrope_forward_rdna2_direct"],
            required=False,
        )
        self._load_group(
            "moe_w4a8_g128_direct",
            ["w4a8_act_quant_g_direct"]
            + [f"moe_w4a8_bm{bm}_g{g}_direct" for bm in (4, 8) for g in (32, 64, 128)],
            required=False,
        )
        self._load_group(
            "gemm_w8a8_i8_direct",
            [
                "w8a8_act_quant_per_token_direct",
                "gemm_w8a8_i8_d1",
                "gemm_w8a8_i8_d6",
                "gemm_w8a8_i8_d7",
            ],
            required=True,
        )

    def _resolve_hsaco(self, stem: str) -> str | None:
        variant = os.getenv("VLLM_RDNA_DIRECT_VARIANT", "raw").strip().lower()
        suffix = "_opt.hsaco" if variant == "opt" else ".hsaco"
        p = os.path.join(self.hsaco_dir, f"{stem}{suffix}")
        if os.path.isfile(p):
            return p
        p = os.path.join(self.hsaco_dir, f"{stem}.hsaco")
        return p if os.path.isfile(p) else None

    def _load_group(self, stem: str, syms: list[str], required: bool = False) -> None:
        path = self._resolve_hsaco(stem)
        if not path:
            if required:
                raise FileNotFoundError(os.path.join(self.hsaco_dir, f"{stem}.hsaco"))
            return
        for sym in syms:
            handle = self.lib.hip_direct_load_hsaco(path.encode(), sym.encode())
            if not handle:
                if required:
                    raise RuntimeError(f"Failed to load {sym} from {path}")
                continue
            self._kernels[sym] = handle

    def _stream(self, device: torch.device) -> int:
        return torch.cuda.current_stream(device).cuda_stream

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

        if torch.cuda.is_current_stream_capturing():
            a_i8 = torch.empty(m * k, dtype=torch.int8, device=x_c.device)
            a_scale = torch.empty(2 * m, dtype=torch.float32, device=x_c.device)
        else:
            dev_idx = x_c.device.index or 0
            sc = self._scratch.setdefault(dev_idx, _W8A8Scratch())
            a_i8, a_scale = sc.get(m, k, x_c.device)
        a_base_ptr = a_scale.data_ptr() + m * 4
        stream = self._stream(x_c.device)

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

    def gemv_i8(
        self,
        x: torch.Tensor,
        w_i8: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor | None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        m, k = x.shape
        n = w_i8.shape[0]
        if not (1 <= m <= 32) or k % 16 != 0:
            return None
        waves = _pick_waves(n)
        mt, guarded = _pick_gemv_mt(m, f16=False)
        sym = f"gemv_i8_w{waves}_m{mt}_g" if guarded else f"gemv_i8_w{waves}_m{mt}"
        kh = self._kernels.get(sym)
        if kh is None:
            return None
        x_c = x.contiguous()
        w_c = w_i8.contiguous()
        s_c = scale.contiguous()
        b_c = bias.contiguous() if bias is not None else None
        if out is None:
            out = torch.empty((m, n), dtype=torch.float16, device=x_c.device)
        grid_x = (n + waves - 1) // waves
        rc = self.lib.hip_direct_launch_gemv_i8(
            kh,
            grid_x,
            waves * 32,
            x_c.data_ptr(),
            w_c.data_ptr(),
            s_c.data_ptr(),
            b_c.data_ptr() if b_c is not None else 0,
            out.data_ptr(),
            n,
            k,
            m,
            self._stream(x_c.device),
        )
        if rc != 0:
            raise RuntimeError(f"hip_direct_launch_gemv_i8 failed: {rc}")
        return out

    def gemv_f16(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        m, k = x.shape
        n = w.shape[0]
        if not (1 <= m <= 32) or k % 8 != 0:
            return None
        mt, guarded = _pick_gemv_mt(m, f16=True)
        waves = 8 if guarded else _pick_waves(n)
        sym = f"gemv_f16_w{waves}_m{mt}_g" if guarded else f"gemv_f16_w{waves}_m{mt}"
        kh = self._kernels.get(sym)
        if kh is None:
            return None
        x_c = x.contiguous()
        w_c = w.contiguous()
        b_c = bias.contiguous() if bias is not None else None
        if out is None:
            out = torch.empty((m, n), dtype=torch.float16, device=x_c.device)
        grid_x = (n + waves - 1) // waves
        rc = self.lib.hip_direct_launch_gemv_f16(
            kh,
            grid_x,
            waves * 32,
            x_c.data_ptr(),
            w_c.data_ptr(),
            b_c.data_ptr() if b_c is not None else 0,
            out.data_ptr(),
            n,
            k,
            m,
            self._stream(x_c.device),
        )
        if rc != 0:
            raise RuntimeError(f"hip_direct_launch_gemv_f16 failed: {rc}")
        return out

    def rms_norm(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> bool:
        m, n = x.shape
        if m == 0:
            return True
        bd = _pick_norm_block_dim(n)
        kh = self._kernels.get(f"rms_norm_b{bd}")
        if kh is None:
            return False
        rc = self.lib.hip_direct_launch_rms_norm(
            kh,
            m,
            bd,
            x.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            n,
            x.stride(0),
            float(eps),
            self._stream(x.device),
        )
        if rc != 0:
            raise RuntimeError(f"hip_direct_launch_rms_norm failed: {rc}")
        return True

    def gemma_rms_norm(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> bool:
        m, n = x.shape
        if m == 0:
            return True
        bd = _pick_norm_block_dim(n)
        kh = self._kernels.get(f"gemma_rms_norm_b{bd}")
        if kh is None:
            return False
        rc = self.lib.hip_direct_launch_rms_norm(
            kh,
            m,
            bd,
            x.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            n,
            x.stride(0),
            float(eps),
            self._stream(x.device),
        )
        if rc != 0:
            raise RuntimeError(f"hip_direct_launch_gemma_rms_norm failed: {rc}")
        return True

    def fused_add_rms_norm(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> bool:
        m, n = x.shape
        if m == 0:
            return True
        bd = _pick_norm_block_dim(n)
        kh = self._kernels.get(f"fused_add_rms_norm_b{bd}")
        if kh is None:
            return False
        rc = self.lib.hip_direct_launch_fused_add_rms_norm(
            kh,
            m,
            bd,
            x.data_ptr(),
            residual.data_ptr(),
            weight.data_ptr(),
            x.data_ptr(),
            n,
            float(eps),
            self._stream(x.device),
        )
        if rc != 0:
            raise RuntimeError(f"hip_direct_launch_fused_add_rms_norm failed: {rc}")
        return True

    def gated_rms_norm(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        act: int,
    ) -> bool:
        m, n = x.shape
        if m == 0:
            return True
        bd = _pick_norm_block_dim(n)
        kh = self._kernels.get(f"gated_rms_norm_b{bd}")
        if kh is None:
            return False
        if z.dim() == 3:
            z_tok_stride = z.stride(0)
            heads = int(z.size(1))
        else:
            z_tok_stride = n
            heads = 1
        rc = self.lib.hip_direct_launch_gated_rms_norm(
            kh,
            m,
            bd,
            x.data_ptr(),
            z.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            n,
            float(eps),
            int(act),
            z_tok_stride,
            heads,
            self._stream(x.device),
        )
        if rc != 0:
            raise RuntimeError(f"hip_direct_launch_gated_rms_norm failed: {rc}")
        return True

    def mrope_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        num_tokens: int,
        n_qh: int,
        n_kh: int,
        hd: int,
        rd: int,
        sec_t: int,
        sec_h: int,
        sec_w: int,
        is_interleaved: bool,
        is_neox_style: bool,
    ) -> bool:
        if num_tokens == 0:
            return True
        kh = self._kernels.get("mrope_forward_rdna2_direct")
        if kh is None:
            return False
        half_rd = rd // 2
        nthreads = min(max(((half_rd + 31) // 32) * 32, 1), 128)
        env_b = os.environ.get("VLLM_RDNA_MROPE_BLOCK")
        if env_b:
            try:
                b = int(env_b)
                if b > 0:
                    nthreads = b
            except ValueError:
                pass
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        rc = self.lib.hip_direct_launch_mrope(
            kh,
            num_tokens,
            nthreads,
            q.data_ptr(),
            k.data_ptr(),
            cos_c.data_ptr(),
            sin_c.data_ptr(),
            num_tokens,
            n_qh,
            n_kh,
            hd,
            rd,
            sec_t,
            sec_h,
            sec_w,
            1 if is_interleaved else 0,
            1 if is_neox_style else 0,
            self._stream(q.device),
        )
        if rc != 0:
            raise RuntimeError(f"hip_direct_launch_mrope failed: {rc}")
        return True

    def moe_w4a8_gemm(
        self,
        a: torch.Tensor,
        c: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        b_qzeros: torch.Tensor,
        topk_weights: torch.Tensor | None,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int,
        use_v2_format: bool,
    ) -> bool:
        if (
            a.dtype != torch.float16
            or c.dtype != torch.float16
            or b_scales.dtype != torch.float16
            or block_size_m not in (4, 8)
            or a.stride(1) != 1
            or c.stride(1) != 1
        ):
            return False
        size_m, size_k = a.shape
        size_n = b_q_weight.size(2)
        groups = b_scales.size(1)
        if groups <= 0 or size_k % groups != 0 or size_k % 32 != 0 or size_n % 8 != 0:
            return False
        group_size = size_k // groups
        if group_size not in (32, 64, 128):
            return False
        kh_q = self._kernels.get("w4a8_act_quant_g_direct")
        kh_g = self._kernels.get(f"moe_w4a8_bm{block_size_m}_g{group_size}_direct")
        if kh_q is None or kh_g is None:
            return False

        tiles = (size_m + 7) // 8
        if torch.cuda.is_current_stream_capturing():
            a_i8 = torch.empty(tiles * size_k * 8, dtype=torch.int8, device=a.device)
            a_scale = torch.empty(
                tiles * groups * 8, dtype=torch.float32, device=a.device
            )
            a_sum = torch.empty(tiles * groups * 8, dtype=torch.int32, device=a.device)
        else:
            dev_idx = a.device.index or 0
            sc = self._moe_scratch.setdefault(dev_idx, _MoeW4A8Scratch())
            a_i8, a_scale, a_sum = sc.get(tiles, size_k, groups, a.device)
        stream = self._stream(a.device)

        rc = self.lib.hip_direct_launch_moe_quant(
            kh_q,
            tiles,
            a.data_ptr(),
            a.stride(0),
            a_i8.data_ptr(),
            a_scale.data_ptr(),
            a_sum.data_ptr(),
            size_m,
            size_k,
            group_size,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"hip_direct_launch_moe_quant failed: {rc}")

        k_block = min(256, size_k)
        k_block = max((k_block // group_size) * group_size, group_size)
        n_tile = 1024
        gx = sorted_token_ids.size(0) // block_size_m
        gy = (size_n + n_tile - 1) // n_tile
        gz = (size_k + k_block - 1) // k_block
        lds_bytes = block_size_m * k_block
        tw_ptr = (
            topk_weights.data_ptr()
            if (topk_weights is not None and topk_weights.numel() > 0)
            else 0
        )

        rc = self.lib.hip_direct_launch_moe_gemm(
            kh_g,
            gx,
            gy,
            gz,
            n_tile // 4,
            lds_bytes,
            a_i8.data_ptr(),
            a_scale.data_ptr(),
            a_sum.data_ptr(),
            b_q_weight.data_ptr(),
            b_qzeros.data_ptr(),
            b_scales.data_ptr(),
            c.data_ptr(),
            tw_ptr,
            sorted_token_ids.data_ptr(),
            expert_ids.data_ptr(),
            num_tokens_post_padded.data_ptr(),
            size_m,
            size_n,
            size_k,
            top_k,
            0 if use_v2_format else 1,
            1 if mul_topk_weight else 0,
            output_topk,
            k_block,
            n_tile,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"hip_direct_launch_moe_gemm failed: {rc}")
        return True
