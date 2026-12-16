#!/usr/bin/env python3
"""IP-563 Stage A & B deterministic benchmark suite for DeepSeek-V4.1-Flash-1214 on two DGX Sparks.

Modes:
  decode <streams>        1-stream or N-stream concurrent decode tok/s (code, prose, JSON)
  tools                   Gateway chat + parallel two-read + dependent-write + 6 auto tool_choice cases
  vision                  1x1 / geometric PNG vision smoke through the engine or gateway
  memstress <convs> <tok> Run <convs> concurrent ~<tok>-token conversations while sampling MemAvailable on the head and the worker Spark
"""
from __future__ import annotations

import base64
import concurrent.futures as cf
import hashlib
import json
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zlib

ENGINE_URL = os.environ.get("ENGINE_URL", "http://127.0.0.1:8000/v1/chat/completions")
GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://127.0.0.1:8888/v1/chat/completions")
MODEL = os.environ.get("MODEL_NAME", "DeepSeek-V4.1-Flash-1214")
GW_MODEL = os.environ.get("GW_MODEL", "abliter8/deepseek4.1-ablit-xx-nothink")

DECODE_PANEL = [
    ("code", "Write a self-contained Python 3 module implementing an LRU cache with O(1) get/put using a doubly linked list and dict, including type annotations and 5 unit tests using unittest."),
    ("json", "Return a JSON object with key 'services' containing an array of 12 objects, each having keys 'id' (int), 'name' (string), 'port' (int), 'protocol' ('tcp' or 'udp'), and 'SLO_ms' (float). Output valid JSON only."),
    ("prose", "Explain how paged key-value memory management reduces fragmentation in transformer inference servers, comparing contiguous pre-allocation against fixed-size block tables in four clear paragraphs."),
]


def stream_chat(url: str, payload: dict, headers: dict | None = None, timeout: int = 900) -> dict:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    body = json.dumps(payload).encode()
    t0 = time.monotonic()
    ttft = None
    content = []
    tool_calls = {}
    usage = {}
    finish = None
    req = urllib.request.Request(url, body, hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                delta = ch.get("delta") or {}
                piece = delta.get("content") or ""
                rpiece = delta.get("reasoning_content") or ""
                tcs = delta.get("tool_calls") or []
                if ttft is None and (piece or rpiece or tcs):
                    ttft = time.monotonic() - t0
                if piece:
                    content.append(piece)
                for tc in tcs:
                    idx = tc.get("index", 0)
                    cur = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        cur["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        cur["name"] += fn["name"]
                    if fn.get("arguments"):
                        cur["arguments"] += fn["arguments"]
    elapsed = time.monotonic() - t0
    decode_s = max(1e-6, elapsed - (ttft or elapsed))
    comp_toks = usage.get("completion_tokens", 0)
    return {
        "ttft_s": round(ttft or elapsed, 3),
        "elapsed_s": round(elapsed, 3),
        "decode_s": round(decode_s, 3),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "completion_tokens": comp_toks,
        "decode_tok_s": round(comp_toks / decode_s, 2) if comp_toks > 0 else 0.0,
        "finish_reason": finish,
        "content": "".join(content),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
    }


def run_decode(streams: int) -> None:
    results = []
    if streams == 1:
        for tag, prompt in DECODE_PANEL:
            payload = {
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 384,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
            }
            r = stream_chat(ENGINE_URL, payload)
            results.append({"arm": tag, "streams": 1, **{k: r[k] for k in ("ttft_s", "decode_s", "completion_tokens", "decode_tok_s", "finish_reason")}})
        mean_tps = round(sum(x["decode_tok_s"] for x in results) / len(results), 2)
        print(json.dumps({"mode": "decode_1stream", "mean_decode_tok_s": mean_tps, "items": results}, indent=2))
        return

    def one(idx: int) -> dict:
        tag, prompt = DECODE_PANEL[idx % len(DECODE_PANEL)]
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": f"[Request {idx}] {prompt}"}],
            "temperature": 0,
            "max_tokens": 384,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
        }
        return stream_chat(ENGINE_URL, payload)

    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=streams) as ex:
        outs = list(ex.map(one, range(streams)))
    wall = time.monotonic() - t0
    total_toks = sum(o["completion_tokens"] for o in outs)
    print(json.dumps({
        "mode": f"decode_{streams}stream",
        "streams": streams,
        "wall_s": round(wall, 3),
        "total_completion_tokens": total_toks,
        "agg_tok_s": round(total_toks / wall, 2),
        "per_stream_mean_decode_tok_s": round(sum(o["decode_tok_s"] for o in outs) / len(outs), 2),
    }, indent=2))


def make_red_png_b64(w: int = 64, h: int = 64) -> str:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + (b"\xff\x00\x00" * w) for _ in range(h))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode()


def run_vision() -> None:
    b64 = make_red_png_b64()
    payload = {
        "model": MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "What single solid color is this square image? Reply in one word."},
            ],
        }],
        "temperature": 0,
        "max_tokens": 32,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
    }
    r = stream_chat(ENGINE_URL, payload)
    ok = "red" in r["content"].lower()
    print(json.dumps({"mode": "vision", "pass": ok, "answer": r["content"].strip(), "ttft_s": r["ttft_s"], "prompt_tokens": r["prompt_tokens"]}))
    if not ok:
        sys.exit(1)


def run_tools(api_key: str | None = None) -> None:
    url = GATEWAY_URL if api_key else ENGINE_URL
    model = GW_MODEL if api_key else MODEL
    hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else None

    tools_rw = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a text file by path.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write content to a text file.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
            },
        },
    ]
    msgs = [{"role": "user", "content": "Read both a.txt and b.txt using read_file, add the two integers inside them, and write the sum into c.txt using write_file."}]
    r1 = stream_chat(url, {"model": model, "messages": msgs, "tools": tools_rw, "tool_choice": "auto", "temperature": 0, "max_tokens": 256, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": False, "enable_thinking": False}}, hdrs)
    tcs = r1["tool_calls"]
    read_paths = sorted(json.loads(tc["arguments"]).get("path", "") for tc in tcs if tc["name"] == "read_file")
    assert read_paths == ["a.txt", "b.txt"], f"expected parallel reads of a.txt and b.txt, got {tcs}"

    msgs.append({
        "role": "assistant",
        "content": r1["content"] or None,
        "tool_calls": [{"id": tc["id"] or f"call_{i}", "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for i, tc in enumerate(tcs)],
    })
    for i, tc in enumerate(tcs):
        p = json.loads(tc["arguments"])["path"]
        msgs.append({"role": "tool", "tool_call_id": tc["id"] or f"call_{i}", "content": "1234" if p == "a.txt" else "8766"})
    r2 = stream_chat(url, {"model": model, "messages": msgs, "tools": tools_rw, "tool_choice": "auto", "temperature": 0, "max_tokens": 256, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": False, "enable_thinking": False}}, hdrs)
    wtcs = [tc for tc in r2["tool_calls"] if tc["name"] == "write_file"]
    assert len(wtcs) == 1 and json.loads(wtcs[0]["arguments"]) == {"path": "c.txt", "content": "10000"}, f"expected write_file c.txt 10000, got {wtcs}"

    auto_prompts = [
        ("Read config.yaml with read_file.", "read_file"),
        ("Read /etc/hostname using read_file.", "read_file"),
        ("Write 'ok' into status.txt using write_file.", "write_file"),
        ("Save '42' to result.txt with write_file.", "write_file"),
        ("Inspect notes.md via read_file.", "read_file"),
        ("Write 'done' to marker.txt via write_file.", "write_file"),
    ]
    passed = 0
    for text, want_fn in auto_prompts:
        ra = stream_chat(url, {"model": model, "messages": [{"role": "user", "content": text}], "tools": tools_rw, "tool_choice": "auto", "temperature": 0, "max_tokens": 128, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": False, "enable_thinking": False}}, hdrs)
        if ra["tool_calls"] and ra["tool_calls"][0]["name"] == want_fn:
            passed += 1
    print(json.dumps({"mode": "tools", "two_read_write_10000": True, "auto_6": f"{passed}/6", "pass": passed == 6}))
    if passed != 6:
        sys.exit(1)


def make_doc(seed: int, target_tokens: int) -> str:
    lines = max(100, target_tokens // 24)
    rows = [f"Record {i} [batch-{seed}]: item {hashlib.sha256(f'{seed}:{i}'.encode()).hexdigest()[:6]} bin {i % 97} day {i % 365} qty {i * 11 % 1000}." for i in range(lines)]
    rows.insert(lines // 2, f"Audit tag for batch-{seed}: TAG-{seed * 101}-OK.")
    return "\n".join(rows)


def read_mem_mib(host: str | None = None) -> float:
    if host is None:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    out = subprocess.check_output(["ssh", "-o", "BatchMode=yes", host, "awk '/^MemAvailable:/ {print $2}' /proc/meminfo"], timeout=5)
    return int(out.strip()) / 1024.0


def run_memstress(convs: int, target_tokens: int, worker_host: str = os.environ.get("WORKER_HOST", "worker")) -> None:
    stop = threading.Event()
    mins = {"rank0_min_mib": 1e9, "rank1_min_mib": 1e9}

    def sampler() -> None:
        while not stop.is_set():
            try:
                m0 = read_mem_mib(None)
                m1 = read_mem_mib(worker_host)
                mins["rank0_min_mib"] = min(mins["rank0_min_mib"], m0)
                mins["rank1_min_mib"] = min(mins["rank1_min_mib"], m1)
            except Exception:
                pass
            stop.wait(0.5)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    def conv(seed: int) -> dict:
        doc = make_doc(seed, target_tokens)
        msgs = [{"role": "user", "content": doc + f"\n\nWhat is the audit tag for batch-{seed}? Reply with the tag only."}]
        r1 = stream_chat(ENGINE_URL, {"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": 64, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": False, "enable_thinking": False}})
        msgs.append({"role": "assistant", "content": r1["content"]})
        msgs.append({"role": "user", "content": "Repeat that tag in lowercase."})
        r2 = stream_chat(ENGINE_URL, {"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": 64, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": False, "enable_thinking": False}})
        return {"seed": seed, "prompt_tokens": r2["prompt_tokens"], "cached_tokens": r2["cached_tokens"], "ttft_t1": r1["ttft_s"], "ttft_t2": r2["ttft_s"], "ok": f"tag-{seed * 101}-ok" in r2["content"].lower()}

    try:
        with cf.ThreadPoolExecutor(max_workers=convs) as ex:
            outs = list(ex.map(conv, range(1, convs + 1)))
    finally:
        stop.set()
        th.join(timeout=3)

    print(json.dumps({
        "mode": "memstress",
        "convs": convs,
        "target_tokens": target_tokens,
        "rank0_min_mib": round(mins["rank0_min_mib"], 1),
        "rank0_min_gib": round(mins["rank0_min_mib"] / 1024.0, 2),
        "rank1_min_mib": round(mins["rank1_min_mib"], 1),
        "rank1_min_gib": round(mins["rank1_min_mib"] / 1024.0, 2),
        "all_correct": all(o["ok"] for o in outs),
        "items": outs,
    }, indent=2))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "decode":
        run_decode(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    elif cmd == "vision":
        run_vision()
    elif cmd == "tools":
        run_tools(os.environ.get("LITELLM_API_KEY"))
    elif cmd == "memstress":
        run_memstress(int(sys.argv[2]), int(sys.argv[3]))
    else:
        raise SystemExit(f"Unknown command: {cmd}")
