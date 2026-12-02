# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in ROCm-less / direct-dispatch runtime for gfx1030 (RDNA2).

Default is ``VLLM_RDNA_DIRECT_BACKEND=off`` which performs zero library loads
and routes everything through the existing ``rdna_extras`` ``_rocm_C`` path.

When enabled:
- ``hsaco``: loads prebuilt ``gfx1030`` ``.hsaco`` code objects via torch-free
  ``libhip_direct.so`` (``hipModuleLoad`` / ``hipModuleLaunchKernel``).
  Supports CUDAGraph capture & replay.
- ``hsa``: bypasses ``libamdhip64`` and submits AQL dispatch packets directly
  to ``libhsa-runtime64.so`` via ``libhsa_aql_runner.so`` over PyTorch
  ``data_ptr()`` device buffers (supports ``hsa_batch_scope()``).
- ``kfd``: loads the zero-ROCm Rust ``libvllm_rdna_kfd.so`` backend speaking
  directly to ``/dev/kfd`` + ``/dev/dri/renderD*`` for standalone verification.
"""

from __future__ import annotations

import atexit
import os
from contextlib import nullcontext
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_BACKEND_INSTANCE: Any = None
_BACKEND_TRIED = False
_BACKEND_MODE: str = ""

_STATS_ENABLED = os.environ.get("VLLM_RDNA_DIRECT_STATS", "0") == "1"
_STATS: dict[str, int] = {}
_TOTAL_CALLS = 0


def _record_stat(op_name: str) -> None:
    global _TOTAL_CALLS
    if not _STATS_ENABLED:
        return
    _STATS[op_name] = _STATS.get(op_name, 0) + 1
    _TOTAL_CALLS += 1
    if _TOTAL_CALLS in (50, 500, 5000, 50000):
        logger.info(
            "rdna_direct[%s] stats@%d: %s", backend_mode(), _TOTAL_CALLS, _STATS
        )


def _dump_stats() -> None:
    if _STATS_ENABLED and _STATS:
        logger.info("rdna_direct[%s] final stats: %s", backend_mode(), _STATS)


if _STATS_ENABLED:
    atexit.register(_dump_stats)


def _resolve_hsaco_dir() -> str:
    d = envs.VLLM_RDNA_DIRECT_HSACO_DIR
    if d:
        return d
    return os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "csrc",
            "rocm_less",
            "build",
            "hsaco",
        )
    )


def _resolve_lib_dir() -> str:
    d = envs.VLLM_RDNA_DIRECT_LIB_DIR
    if d:
        return d
    return os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "csrc",
            "rocm_less",
            "build",
            "lib",
        )
    )


def backend_mode() -> str:
    return (envs.VLLM_RDNA_DIRECT_BACKEND or "off").strip().lower()


def _is_enabled_fast() -> bool:
    return (envs.VLLM_RDNA_DIRECT_BACKEND or "off").strip().lower() != "off"


def is_enabled() -> bool:
    return _is_enabled_fast()


def get_backend():
    """Return initialized direct backend instance or None if off/unavailable."""
    global _BACKEND_INSTANCE, _BACKEND_TRIED, _BACKEND_MODE
    mode = backend_mode()
    if mode == "off":
        return None
    if _BACKEND_TRIED and mode == _BACKEND_MODE:
        return _BACKEND_INSTANCE
    _BACKEND_TRIED = True
    _BACKEND_MODE = mode

    hsaco_dir = _resolve_hsaco_dir()
    lib_dir = _resolve_lib_dir()
    try:
        if mode == "hsaco":
            from vllm.rdna_direct.hip_loader import HipDirectBackend

            _BACKEND_INSTANCE = HipDirectBackend(lib_dir, hsaco_dir)
        elif mode == "hsa":
            from vllm.rdna_direct.hsa_loader import HsaAqlBackend

            _BACKEND_INSTANCE = HsaAqlBackend(lib_dir, hsaco_dir)
        elif mode == "kfd":
            from vllm.rdna_direct.kfd_loader import KfdDirectBackend

            _BACKEND_INSTANCE = KfdDirectBackend(lib_dir, hsaco_dir)
        else:
            logger.warning("Unknown VLLM_RDNA_DIRECT_BACKEND=%r; falling back.", mode)
            _BACKEND_INSTANCE = None
    except Exception as exc:
        logger.warning(
            "rdna_direct (%s) failed to initialize (%s); falling back to _rocm_C.",
            mode,
            exc,
        )
        _BACKEND_INSTANCE = None
    return _BACKEND_INSTANCE


def _active_backend_for_op():
    if not _is_enabled_fast():
        return None
    mode = backend_mode()
    if (
        mode != "hsaco"
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    ):
        return None
    return get_backend()


def hsa_batch_scope(sync_stream: bool = True):
    """Context manager batching consecutive direct HSA ops with 1 doorbell + wait."""
    bk = _active_backend_for_op()
    if bk is not None and hasattr(bk, "batch_scope"):
        return bk.batch_scope(sync_stream=sync_stream)
    return nullcontext()


def try_gemm_w8a8_i8(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    w_colsum: torch.Tensor | None,
    asym: bool,
    shift: torch.Tensor | None,
) -> torch.Tensor | None:
    """Opt-in dispatch for W8A8 INT8 prefill GEMM. Returns None to fall back."""
    bk = _active_backend_for_op()
    if bk is None or not hasattr(bk, "gemm_w8a8_i8"):
        return None
    out = bk.gemm_w8a8_i8(x, w_i8, w_scale, bias, w_colsum, asym, shift)
    if out is not None:
        _record_stat("gemm_w8a8_i8")
    return out


def try_gemv_i8(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    """Opt-in direct dispatch for decode INT8 GEMV. Returns None to fall back."""
    bk = _active_backend_for_op()
    if bk is None or not hasattr(bk, "gemv_i8"):
        return None
    out = bk.gemv_i8(x, w_i8, scale, bias)
    if out is not None:
        _record_stat("gemv_i8")
    return out


def try_gemv_f16(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    """Opt-in direct dispatch for decode FP16 GEMV. Returns None to fall back."""
    bk = _active_backend_for_op()
    if bk is None or not hasattr(bk, "gemv_f16"):
        return None
    out = bk.gemv_f16(x, w, bias)
    if out is not None:
        _record_stat("gemv_f16")
    return out


def try_moe_w4a8_gemm(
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
    """Opt-in direct dispatch for MoE W4A8 sdot4 GEMM. Returns False to fall back."""
    bk = _active_backend_for_op()
    if bk is None or not hasattr(bk, "moe_w4a8_gemm"):
        return False
    ok = bk.moe_w4a8_gemm(
        a,
        c,
        b_q_weight,
        b_scales,
        b_qzeros,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
        use_v2_format,
    )
    if ok:
        _record_stat("moe_w4a8_gemm")
    return ok


def try_rms_norm(
    out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float
) -> bool:
    bk = _active_backend_for_op()
    if bk is None or not hasattr(bk, "rms_norm"):
        return False
    ok = bk.rms_norm(out, x, weight, eps)
    if ok:
        _record_stat("rms_norm")
    return ok


def try_gemma_rms_norm(
    out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float
) -> bool:
    bk = _active_backend_for_op()
    if bk is None or not hasattr(bk, "gemma_rms_norm"):
        return False
    ok = bk.gemma_rms_norm(out, x, weight, eps)
    if ok:
        _record_stat("gemma_rms_norm")
    return ok


def try_fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> bool:
    bk = _active_backend_for_op()
    if bk is None or not hasattr(bk, "fused_add_rms_norm"):
        return False
    ok = bk.fused_add_rms_norm(x, residual, weight, eps)
    if ok:
        _record_stat("fused_add_rms_norm")
    return ok


def try_gated_rms_norm(
    out: torch.Tensor,
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    act: int,
) -> bool:
    bk = _active_backend_for_op()
    if bk is None or not hasattr(bk, "gated_rms_norm"):
        return False
    ok = bk.gated_rms_norm(out, x, z, weight, eps, act)
    if ok:
        _record_stat("gated_rms_norm")
    return ok


def try_mrope_forward(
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
    bk = _active_backend_for_op()
    if bk is None or not hasattr(bk, "mrope_forward"):
        return False
    ok = bk.mrope_forward(
        q,
        k,
        cos,
        sin,
        num_tokens,
        n_qh,
        n_kh,
        hd,
        rd,
        sec_t,
        sec_h,
        sec_w,
        is_interleaved,
        is_neox_style,
    )
    if ok:
        _record_stat("mrope_forward")
    return ok
