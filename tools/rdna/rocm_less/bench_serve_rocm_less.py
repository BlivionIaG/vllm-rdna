#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end OpenAI-compatible serving benchmark for RDNA2 rocm_less study.

Measures per-request and aggregated TTFT, ITL, TPOT, prefill/decode tok/s,
GPU VRAM usage (sysfs), Host RSS (/proc/<pid>/status), and output coherence
against a running ``vllm serve`` OpenAI endpoint (``/v1/completions`` SSE).
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def _read_vram_mib(card_ids: list[str]) -> float:
    total = 0.0
    for cid in card_ids:
        path = f"/sys/class/drm/{cid}/device/mem_info_vram_used"
        try:
            with open(path, encoding="utf-8") as fh:
                total += int(fh.read().strip()) / (1024.0 * 1024.0)
        except OSError:
            pass
    return total


def _read_rss_mib(pids: list[int]) -> float:
    total_kb = 0
    seen: set[int] = set()
    # Expand children recursively via pgrep / /proc scan
    queue = list(pids)
    all_pids: list[int] = []
    while queue:
        pid = queue.pop(0)
        if pid in seen or pid <= 0:
            continue
        seen.add(pid)
        all_pids.append(pid)
        try:
            out = subprocess.check_output(
                ["pgrep", "-P", str(pid)], text=True, stderr=subprocess.DEVNULL
            )
            for line in out.splitlines():
                line = line.strip()
                if line.isdigit():
                    queue.append(int(line))
        except Exception:
            pass
    for pid in all_pids:
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            total_kb += int(parts[1])
                        break
        except OSError:
            pass
    return total_kb / 1024.0


def _discover_vllm_pids(port: int) -> list[int]:
    pids: set[int] = set()
    try:
        out = subprocess.check_output(
            ["ss", "-tlnp"], text=True, stderr=subprocess.DEVNULL
        )
        for line in out.splitlines():
            if f":{port} " in line or f":{port}\t" in line:
                for tok in line.split("pid=")[1:]:
                    num = ""
                    for ch in tok:
                        if ch.isdigit():
                            num += ch
                        else:
                            break
                    if num:
                        pids.add(int(num))
    except Exception:
        pass
    if not pids:
        try:
            out = subprocess.check_output(
                ["pgrep", "-f", f"--port {port}"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines():
                if line.strip().isdigit():
                    pids.add(int(line.strip()))
        except Exception:
            pass
    return sorted(pids)


class _ResourceMonitor:
    def __init__(self, card_ids: list[str], pids: list[int], interval_s: float = 0.1):
        self.card_ids = card_ids
        self.pids = pids
        self.interval_s = interval_s
        self.peak_vram_mib = _read_vram_mib(card_ids)
        self.peak_rss_mib = _read_rss_mib(pids) if pids else 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            vram = _read_vram_mib(self.card_ids)
            if vram > self.peak_vram_mib:
                self.peak_vram_mib = vram
            if self.pids:
                rss = _read_rss_mib(self.pids)
                if rss > self.peak_rss_mib:
                    self.peak_rss_mib = rss
            time.sleep(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _build_prompt(
    model_path: str, target_tokens: int, seed_idx: int
) -> tuple[str, int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # Build varied English prose so KV prefix cache misses across requests.
    base_topics = [
        (
            "distributed systems architecture, non-blocking AQL command queues, "
            "and deterministic memory allocators"
        ),
        (
            "neural network quantization, asymmetric scaling, mixed-precision "
            "dot product instructions, and bandwidth saturation"
        ),
        (
            "modern compilers, instruction scheduling, wavefront occupancy tuning, "
            "and local data share bank conflict avoidance"
        ),
        (
            "open-source software engineering, reproducible instrumentation, "
            "latency percentile analysis, and end-to-end verification"
        ),
    ]
    topic = base_topics[seed_idx % len(base_topics)]
    header = (
        f"Request {seed_idx}: Write a detailed technical essay explaining {topic}. "
        "Include concrete equations and practical engineering advice.\n\n"
    )
    paragraph = (
        f"Section ({seed_idx}): On RDNA2 wavefront-32 GPUs, decode performance "
        "is bounded by DRAM bandwidth and host dispatch latency at small batches. "
        "Removing extra barriers and compacting quantized weights lowers "
        "tail inter-token latency while keeping numerical accuracy intact. "
    )
    text = header + paragraph * max(8, target_tokens // 30)
    ids = tok.encode(text, add_special_tokens=False)
    while len(ids) < target_tokens:
        text += paragraph * 4
        ids = tok.encode(text, add_special_tokens=False)
    ids = ids[:target_tokens]
    exact_prompt = tok.decode(ids, skip_special_tokens=True)
    actual_len = len(tok.encode(exact_prompt, add_special_tokens=False))
    return exact_prompt, actual_len


def _run_one_request(
    host: str,
    port: int,
    model_name: str,
    prompt: str,
    max_tokens: int,
    prompt_len: int,
) -> dict:
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )
    conn = http.client.HTTPConnection(host, port, timeout=600)
    t_start = time.perf_counter()
    conn.request(
        "POST",
        "/v1/completions",
        body=payload,
        headers={"Content-Type": "application/json"},
    )
    resp = conn.getresponse()
    if resp.status != 200:
        body = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {body[:400]}")

    t_first: float | None = None
    t_prev: float | None = None
    itls_s: list[float] = []
    chunks_text: list[str] = []
    usage: dict = {}
    token_events = 0

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if not choices:
            continue
        txt = choices[0].get("text") or ""
        if txt == "" and choices[0].get("finish_reason") is not None:
            continue
        now = time.perf_counter()
        token_events += 1
        chunks_text.append(txt)
        if t_first is None:
            t_first = now
        else:
            itls_s.append(now - t_prev)
        t_prev = now

    t_end = time.perf_counter()
    conn.close()

    if t_first is None:
        raise RuntimeError("No generated tokens received in SSE stream")

    out_tokens = int(usage.get("completion_tokens") or token_events)
    in_tokens = int(usage.get("prompt_tokens") or prompt_len)
    ttft_s = t_first - t_start
    decode_s = max(t_end - t_first, 1e-6)
    total_s = t_end - t_start
    itls_ms = [x * 1000.0 for x in itls_s]
    gen_text = "".join(chunks_text)

    return {
        "prompt_tokens": in_tokens,
        "completion_tokens": out_tokens,
        "ttft_ms": ttft_s * 1000.0,
        "decode_s": decode_s,
        "total_s": total_s,
        "itl_ms": itls_ms,
        "tpot_ms": (decode_s * 1000.0 / max(out_tokens - 1, 1)),
        "prefill_tok_s": in_tokens / max(ttft_s, 1e-6),
        "decode_tok_s": max(out_tokens - 1, 1) / decode_s,
        "sample_text": gen_text[:160],
        "non_empty_coherent": len(gen_text.strip()) >= 20
        and "nan" not in gen_text.lower(),
    }


def _run_sweep(
    host: str,
    port: int,
    model_name: str,
    prompts: list[tuple[str, int]],
    concurrency: int,
    output_len: int,
    card_ids: list[str],
    pids: list[int],
) -> dict:
    mon = _ResourceMonitor(card_ids, pids)
    mon.start()
    wall_t0 = time.perf_counter()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                _run_one_request, host, port, model_name, p_txt, output_len, p_len
            )
            for (p_txt, p_len) in prompts
        ]
        for fut in futs:
            results.append(fut.result())
    wall_s = time.perf_counter() - wall_t0
    mon.stop()

    all_ttft = [r["ttft_ms"] for r in results]
    all_itl = [x for r in results for x in r["itl_ms"]]
    all_tpot = [r["tpot_ms"] for r in results]
    all_prefill_tps = [r["prefill_tok_s"] for r in results]
    all_decode_tps = [r["decode_tok_s"] for r in results]

    tot_in = sum(r["prompt_tokens"] for r in results)
    tot_out = sum(r["completion_tokens"] for r in results)
    coherent_ok = all(r["non_empty_coherent"] for r in results)

    return {
        "concurrency": concurrency,
        "num_requests": len(results),
        "total_prompt_tokens": tot_in,
        "total_completion_tokens": tot_out,
        "wall_s": wall_s,
        "agg_prefill_tok_s": tot_in / max(wall_s, 1e-6),
        "agg_decode_tok_s": tot_out / max(wall_s, 1e-6),
        "agg_total_tok_s": (tot_in + tot_out) / max(wall_s, 1e-6),
        "per_req_ttft_ms": {
            "mean": statistics.mean(all_ttft),
            "p50": _percentile(all_ttft, 50),
            "p99": _percentile(all_ttft, 99),
        },
        "per_req_itl_ms": {
            "mean": statistics.mean(all_itl) if all_itl else 0.0,
            "p50": _percentile(all_itl, 50),
            "p99": _percentile(all_itl, 99),
        },
        "per_req_tpot_ms_mean": statistics.mean(all_tpot),
        "per_req_prefill_tok_s_mean": statistics.mean(all_prefill_tps),
        "per_req_decode_tok_s_mean": statistics.mean(all_decode_tps),
        "peak_vram_mib": mon.peak_vram_mib,
        "peak_rss_mib": mon.peak_rss_mib,
        "coherent_ok": coherent_ok,
        "sample_text": results[0]["sample_text"] if results else "",
    }


def _wait_ready(host: str, port: int, timeout_s: float = 600.0) -> str:
    deadline = time.perf_counter() + timeout_s
    last_err = ""
    while time.perf_counter() < deadline:
        try:
            conn = http.client.HTTPConnection(host, port, timeout=5)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            conn.close()
            if resp.status == 200:
                data = json.loads(body)
                models = data.get("data") or []
                if models:
                    return str(models[0]["id"])
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2.0)
    raise TimeoutError(
        f"Server on {host}:{port} not ready within {timeout_s}s ({last_err})"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18825)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--input-len", type=int, default=1024)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--concurrencies", default="1,4")
    ap.add_argument("--cards", default="card2", help="Comma-separated drm card names")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    model_id = _wait_ready(args.host, args.port)
    card_ids = [c.strip() for c in args.cards.split(",") if c.strip()]
    pids = _discover_vllm_pids(args.port)
    loaded_vram_mib = _read_vram_mib(card_ids)
    loaded_rss_mib = _read_rss_mib(pids) if pids else 0.0

    # Warmup (short prompt)
    warm_prompt, warm_len = _build_prompt(args.model_path, 64, 999)
    warm = _run_one_request(args.host, args.port, model_id, warm_prompt, 16, warm_len)
    print(
        f"[{args.label}] warmup ok "
        f"(TTFT={warm['ttft_ms']:.1f} ms, sample={warm['sample_text'][:60]!r})"
    )

    sweeps: list[dict] = []
    for c_str in args.concurrencies.split(","):
        c = int(c_str.strip())
        n_req = 4 if c == 1 else max(c * 2, 8)
        prompts = [
            _build_prompt(args.model_path, args.input_len, idx + c * 100)
            for idx in range(n_req)
        ]
        res = _run_sweep(
            args.host,
            args.port,
            model_id,
            prompts,
            c,
            args.output_len,
            card_ids,
            pids,
        )
        sweeps.append(res)
        ttft = res["per_req_ttft_ms"]
        itl = res["per_req_itl_ms"]
        print(
            f"[{args.label}] c={c} reqs={n_req}: "
            f"TTFT p50={ttft['p50']:.1f}ms (mean={ttft['mean']:.1f}), "
            f"ITL mean={itl['mean']:.2f}ms p50={itl['p50']:.2f}ms "
            f"p99={itl['p99']:.2f}ms, "
            f"req_prefill={res['per_req_prefill_tok_s_mean']:.1f} tok/s, "
            f"req_decode={res['per_req_decode_tok_s_mean']:.1f} tok/s, "
            f"agg_decode={res['agg_decode_tok_s']:.1f} tok/s, "
            f"VRAM={res['peak_vram_mib']:.0f}MiB RSS={res['peak_rss_mib']:.0f}MiB, "
            f"coherent={res['coherent_ok']}"
        )

    report = {
        "label": args.label,
        "model_id": model_id,
        "model_path": args.model_path,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "cards": card_ids,
        "pids": pids,
        "loaded_vram_mib": loaded_vram_mib,
        "loaded_rss_mib": loaded_rss_mib,
        "sweeps": sweeps,
    }
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
