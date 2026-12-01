#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline gfx1030 .s -> asm-opt -> .hsaco builder & ISA auditor."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import regex as re


def _find_llvm_bin() -> Path:
    for cand in (
        os.environ.get("LLVM_BIN"),
        "/opt/rocm/core-7.14/lib/llvm/bin",
        "/opt/rocm/llvm/bin",
    ):
        if cand and (Path(cand) / "clang++").exists():
            return Path(cand)
    raise FileNotFoundError("Could not find ROCm LLVM bin directory")


def _parse_amdgpu_metadata(readelf_out: str) -> list[dict]:
    """Parse kernel entries from `llvm-readelf -n` NT_AMDGPU_METADATA output."""
    kernels: list[dict] = []
    cur: dict | None = None
    in_args = False
    cur_arg: dict | None = None
    for raw in readelf_out.splitlines():
        line = raw.strip()
        if line == "amdhsa.kernels:":
            continue
        if line.startswith("- .args:") or line.startswith(
            "- .group_segment_fixed_size:"
        ):
            if cur:
                if cur_arg:
                    cur["args"].append(cur_arg)
                    cur_arg = None
                kernels.append(cur)
            cur = {"args": []}
            in_args = line.startswith("- .args:")
            if not in_args:
                k, v = line[2:].split(":", 1)
                cur[k.strip()] = v.strip()
            continue
        if cur is None:
            continue
        if line == ".args:":
            in_args = True
            continue
        if in_args:
            if line.startswith("- ."):
                if cur_arg:
                    cur["args"].append(cur_arg)
                cur_arg = {}
                k, v = line[2:].split(":", 1)
                cur_arg[k.strip()] = v.strip()
                continue
            elif (
                raw.lstrip().startswith(".")
                and cur_arg is not None
                and (
                    line.startswith(".offset:")
                    or line.startswith(".size:")
                    or line.startswith(".value_kind:")
                    or line.startswith(".address_space:")
                    or line.startswith(".type_name:")
                    or line.startswith(".name:")
                    or line.startswith(".actual_access:")
                )
            ):
                k, v = line.split(":", 1)
                cur_arg[k.strip()] = v.strip()
                continue
            else:
                if cur_arg:
                    cur["args"].append(cur_arg)
                    cur_arg = None
                in_args = False
        if ":" in line and line.startswith("."):
            k, v = line.split(":", 1)
            cur[k.strip()] = v.strip()
    if cur:
        if cur_arg:
            cur["args"].append(cur_arg)
        kernels.append(cur)
    return kernels


def _assemble(llvm_bin: Path, s_path: Path, hsaco_path: Path, cov: int) -> None:
    obj_path = s_path.with_suffix(".o")
    subprocess.run(
        [
            str(llvm_bin / "clang"),
            "-x",
            "assembler",
            "-target",
            "amdgcn-amd-amdhsa",
            "-mcpu=gfx1030",
            f"-mcode-object-version={cov}",
            "-c",
            str(s_path),
            "-o",
            str(obj_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            str(llvm_bin / "ld.lld"),
            "-shared",
            str(obj_path),
            "-o",
            str(hsaco_path),
        ],
        check=True,
    )


def _split_s_audit(s_text: str) -> list[tuple[str, str]]:
    """Return [(kernel_name, body_text)] for per-kernel ISA auditing."""
    parts = re.split(r"(?=^\s*\.globl\s+\S+)", s_text, flags=re.MULTILINE)
    out = []
    for part in parts:
        m = re.search(r"^\s*\.globl\s+(\S+)", part, flags=re.MULTILINE)
        if m and ".amdhsa_kernel" in part:
            out.append((m.group(1), part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--factory-dir", required=True)
    ap.add_argument("--cov", type=int, default=5)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.factory_dir).resolve()))
    from factory.ir.asm_opt import optimize_amdgpu_s
    from factory.ir.isa_audit import audit_isa_text

    llvm_bin = _find_llvm_bin()
    kdir = Path(args.kernels_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, dict] = {}
    audit_rows: list[dict] = []

    # 1. Pure .s kernels
    for s_src in sorted(kdir.glob("*.s")):
        stem = s_src.stem
        hsaco = odir / f"{stem}.hsaco"
        shutil.copy2(s_src, odir / s_src.name)
        _assemble(llvm_bin, odir / s_src.name, hsaco, args.cov)
        s_text = s_src.read_text()
        rep = audit_isa_text(s_text)
        readelf_out = subprocess.check_output(
            [str(llvm_bin / "llvm-readelf"), "-n", str(hsaco)], text=True
        )
        kernels = _parse_amdgpu_metadata(readelf_out)
        manifest[hsaco.name] = {"kernels": kernels}
        audit_rows.append(
            {
                "file": s_src.name,
                "variant": "pure_asm",
                "audit": rep.to_dict(),
                "kernels": [
                    {
                        "name": k.get(".name"),
                        "vgpr": k.get(".vgpr_count"),
                        "sgpr": k.get(".sgpr_count"),
                        "spill": k.get(".vgpr_spill_count"),
                        "lds": k.get(".group_segment_fixed_size"),
                        "kernarg": k.get(".kernarg_segment_size"),
                    }
                    for k in kernels
                ],
            }
        )

    # 2. .hip -> .s -> asm_opt -> .hsaco
    rocm_root = llvm_bin.parent.parent.parent
    for hip_src in sorted(kdir.glob("*.hip")):
        stem = hip_src.stem
        raw_s = odir / f"{stem}.s"
        opt_s = odir / f"{stem}_opt.s"
        raw_hsaco = odir / f"{stem}.hsaco"
        opt_hsaco = odir / f"{stem}_opt.hsaco"

        subprocess.run(
            [
                str(llvm_bin / "clang++"),
                "-x",
                "hip",
                "--cuda-device-only",
                "--offload-arch=gfx1030",
                f"-mcode-object-version={args.cov}",
                "-O3",
                "-S",
                f"--rocm-path={rocm_root}",
                str(hip_src),
                "-o",
                str(raw_s),
            ],
            check=True,
        )
        _assemble(llvm_bin, raw_s, raw_hsaco, args.cov)

        raw_text = raw_s.read_text()
        opt_text, opt_stats = optimize_amdgpu_s(raw_text)
        opt_s.write_text(opt_text)
        _assemble(llvm_bin, opt_s, opt_hsaco, args.cov)

        raw_rep = audit_isa_text(raw_text)
        opt_rep = audit_isa_text(opt_text)

        for label, hpath, rep in (
            ("raw", raw_hsaco, raw_rep),
            ("asm_opt", opt_hsaco, opt_rep),
        ):
            readelf_out = subprocess.check_output(
                [str(llvm_bin / "llvm-readelf"), "-n", str(hpath)], text=True
            )
            kernels = _parse_amdgpu_metadata(readelf_out)
            manifest[hpath.name] = {"kernels": kernels}
            audit_rows.append(
                {
                    "file": hpath.name,
                    "variant": label,
                    "audit": rep.to_dict(),
                    "opt_stats": opt_stats.to_dict() if label == "asm_opt" else None,
                    "kernels": [
                        {
                            "name": k.get(".name"),
                            "vgpr": k.get(".vgpr_count"),
                            "sgpr": k.get(".sgpr_count"),
                            "spill": k.get(".vgpr_spill_count"),
                            "lds": k.get(".group_segment_fixed_size"),
                            "kernarg": k.get(".kernarg_segment_size"),
                        }
                        for k in kernels
                    ],
                }
            )

    (odir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (odir / "isa_audit.json").write_text(json.dumps(audit_rows, indent=2))
    print(json.dumps(audit_rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
