# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in ROCm-less / direct-dispatch runtime for gfx1030 (RDNA2).

Default is ``VLLM_RDNA_DIRECT_BACKEND=off`` which performs zero library loads
and routes everything through the existing ``rdna_extras`` ``_rocm_C`` path.

When enabled:
- ``hsaco``: loads prebuilt ``gfx1030`` ``.hsaco`` code objects (including
  ``asm-opt`` / pure ``.s`` variants) via torch-free ``libhip_direct.so``
  (``hipModuleLoad`` / ``hipModuleLaunchKernel``).
- ``hsa``: bypasses ``libamdhip64`` and submits AQL dispatch packets directly
  to ``libhsa-runtime64.so`` via ``libhsa_aql_runner.so`` over PyTorch
  ``data_ptr()`` device buffers.
- ``kfd``: loads the zero-ROCm Rust ``libvllm_rdna_kfd.so`` backend speaking
  directly to ``/dev/kfd`` + ``/dev/dri/renderD*`` for standalone verification.
"""

from __future__ import annotations

import os
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_BACKEND_INSTANCE: Any = None
_BACKEND_TRIED = False
_BACKEND_MODE: str = ""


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


def is_enabled() -> bool:
    return backend_mode() != "off"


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
    if not is_enabled():
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    backend = get_backend()
    if backend is None:
        return None
    return backend.gemm_w8a8_i8(x, w_i8, w_scale, bias, w_colsum, asym, shift)
