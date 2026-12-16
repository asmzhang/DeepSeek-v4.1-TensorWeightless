#!/usr/bin/env python3
"""IP-569 fixed benchmark panel for DeepSeek-V4.1-Flash-1214 on dual GB10 Sparks.

Measures cold prefill (8K, 32K, 128K), 1-stream decode (T=0 code, T=1.0 code/prose),
and 8-stream aggregate decode (T=1.0) against 127.0.0.1:8000.
Uses a unique run nonce on prefill prompts to guarantee zero prefix-cache hits.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import statistics
import time
import urllib.request

URL = os.environ.get("ENGINE_URL", "http://127.0.0.1:8000/v1/chat/completions")
MODEL = os.environ.get("MODEL_NAME", "DeepSeek-V4.1-Flash-1214")

CODE_PROMPT = (
    "Write a complete, self-contained Python 3 implementation of a lock-free ring buffer "
    "and an async TCP proxy with backpressure, connection pooling, and graceful shutdown. "
    "Include docstrings and unit tests."
)
PROSE_PROMPT = (
    "Explain in thorough technical detail how InfiniBand and RoCEv2 RDMA Queue Pairs, "
    "Completion Queues, Memory Regions, and Priority Flow Control interact under all-gather "
    "collective workloads on multi-node GPU clusters."
)
BATCH_PROMPTS = [
    "Implement a red-black tree with insert, delete, and range iteration in Python.",
    "Explain the architecture of FlashAttention-3 and warp specialization on Hopper and Blackwell.",
    "Write a Rust async HTTP/1.1 parser with zero-copy header slicing and chunked decoding.",
    "Describe Linux kernel eBPF verifier constraints, map types, and XDP packet processing.",
    "Implement an A* pathfinder with jump point search on a weighted 2D grid in C++20.",
    "Explain NVMe-oF over RDMA queue management, submission/completion rings, and polling.",
    "Write a SQL query planner in Python supporting hash joins, nested loops, and predicate pushdown.",
    "Describe modern DRAM bank group interleaving, row buffer hits, and refresh overhead.",
]

FILLER_SENTENCES = [
    "Telemetry node alpha recorded steady throughput across all eight PCIe lanes during thermal soak.",
    "Packet scheduler metrics showed balanced queue depths on both dual-rail ConnectX-7 ports.",
    "Memory controller counters confirmed uniform LPDDR5X channel utilization under dense matrix ops.",
    "Storage tier checkpoints flushed cleanly to local NVMe namespaces with sub-millisecond tail latency.",
    "Distributed tensor shard synchronization completed within budget across the active worker pair.",
    "Compiler code generation selected fused epilogue instructions for the target compute capability.",
    "Runtime admission control preserved headroom above the configured operating floor during bursts.",
    "Diagnostic traces verified deterministic prefix hashing across independent session contexts.",
]


def stream_chat(prompt, *, max_tokens=256, temperature=1.0, thinking=False, alpha=1.0, seed=None):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "glp_alpha": alpha,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t = None
    usage = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    chunks += 1
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
    t1 = time.perf_counter()
    ttft = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    decode_s = max(t1 - (first_tok_t or t0), 1e-6)
    ptoks = (usage or {}).get("prompt_tokens", 0)
    ctoks = (usage or {}).get("completion_tokens", chunks)
    # decode rate excludes first token generated at TTFT
    gen_toks = max(ctoks - 1, 1)
    return {
        "prompt_tokens": ptoks,
        "completion_tokens": ctoks,
        "ttft_s": round(ttft, 4),
        "wall_s": round(t1 - t0, 4),
        "prefill_tok_s": round(ptoks / ttft, 1) if ptoks and ttft > 0 else 0.0,
        "decode_tok_s": round(gen_toks / decode_s, 2) if ctoks > 1 else 0.0,
    }


def make_cold_prompt(target_tokens, nonce):
    # ~17 tokens per sentence; build slightly above target and trim by words
    rng = random.Random(f"{nonce}-{target_tokens}")
    header = f"Run nonce {nonce} target {target_tokens}. Read the following log and answer with the final code.\n"
    lines = [header]
    # ~1.35 tokens per word -> target_tokens / 1.35 words
    want_words = int(target_tokens * 0.72)
    words = len(header.split())
    idx = 0
    while words < want_words:
        s = FILLER_SENTENCES[rng.randrange(len(FILLER_SENTENCES))]
        line = f"[{idx:05d}-{rng.randrange(10000,99999)}] {s}\n"
        lines.append(line)
        words += len(line.split())
        idx += 1
    lines.append("Final code: 4291. Repeat ONLY the four-digit final code.")
    return "".join(lines)


def run_panel(tag, prefill_sizes, decode_tokens, out_path):
    nonce = f"{tag}-{int(time.time())}"
    res = {"tag": tag, "nonce": nonce, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # Warmup 1 tiny call
    stream_chat(f"Warmup {nonce}: reply OK.", max_tokens=8, temperature=0.0, thinking=False)

    # 1. Decode 1-stream T=0 code (3 runs, median)
    d1_t0 = []
    for i in range(3):
        r = stream_chat(f"[run {nonce} d1t0-{i}] {CODE_PROMPT}", max_tokens=decode_tokens, temperature=0.0, thinking=False)
        d1_t0.append(r)
    res["decode_1x_t0_code"] = {
        "median_tok_s": round(statistics.median(x["decode_tok_s"] for x in d1_t0), 2),
        "runs": d1_t0,
    }

    # 2. Decode 1-stream T=1.0 code (3 runs, median)
    d1_t1_code = []
    for i in range(3):
        r = stream_chat(f"[run {nonce} d1t1c-{i}] {CODE_PROMPT}", max_tokens=decode_tokens, temperature=1.0, thinking=False, seed=100 + i)
        d1_t1_code.append(r)
    res["decode_1x_t1_code"] = {
        "median_tok_s": round(statistics.median(x["decode_tok_s"] for x in d1_t1_code), 2),
        "runs": d1_t1_code,
    }

    # 3. Decode 1-stream T=1.0 prose (thinking on, 3 runs, median)
    d1_t1_prose = []
    for i in range(3):
        r = stream_chat(f"[run {nonce} d1t1p-{i}] {PROSE_PROMPT}", max_tokens=decode_tokens, temperature=1.0, thinking=True, seed=200 + i)
        d1_t1_prose.append(r)
    res["decode_1x_t1_prose_think"] = {
        "median_tok_s": round(statistics.median(x["decode_tok_s"] for x in d1_t1_prose), 2),
        "runs": d1_t1_prose,
    }

    # 4. Decode 8-stream aggregate T=1.0 (thinking off, 384 tokens each)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(8) as ex:
        futs = [
            ex.submit(
                stream_chat,
                f"[run {nonce} b8-{i}] {BATCH_PROMPTS[i]}",
                max_tokens=384,
                temperature=1.0,
                thinking=False,
                seed=300 + i,
            )
            for i in range(8)
        ]
        b8 = [f.result() for f in futs]
    wall_b8 = time.perf_counter() - t0
    tot_ctoks = sum(x["completion_tokens"] for x in b8)
    res["decode_8x_t1"] = {
        "agg_tok_s": round(tot_ctoks / wall_b8, 2),
        "per_stream_median_tok_s": round(statistics.median(x["decode_tok_s"] for x in b8), 2),
        "wall_s": round(wall_b8, 3),
        "total_tokens": tot_ctoks,
    }

    # 5. Cold prefill at requested sizes (8K, 32K, 128K)
    pf = {}
    for sz in prefill_sizes:
        prompt = make_cold_prompt(sz, nonce)
        r = stream_chat(prompt, max_tokens=16, temperature=0.0, thinking=False)
        pf[str(sz)] = {
            "prompt_tokens": r["prompt_tokens"],
            "ttft_s": r["ttft_s"],
            "prefill_tok_s": r["prefill_tok_s"],
        }
    res["prefill_cold"] = pf

    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)

    summary = {
        "tag": tag,
        "d1_t0_code": res["decode_1x_t0_code"]["median_tok_s"],
        "d1_t1_code": res["decode_1x_t1_code"]["median_tok_s"],
        "d1_t1_prose_think": res["decode_1x_t1_prose_think"]["median_tok_s"],
        "d8_t1_agg": res["decode_8x_t1"]["agg_tok_s"],
        "prefill": {k: f"{v['prefill_tok_s']} tok/s ({v['ttft_s']}s, {v['prompt_tokens']} tok)" for k, v in pf.items()},
    }
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prefill", default="8192,32768,131072")
    ap.add_argument("--decode-tokens", type=int, default=384)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sizes = [int(x) for x in args.prefill.split(",") if x.strip()]
    run_panel(args.tag, sizes, args.decode_tokens, args.out)


if __name__ == "__main__":
    main()
