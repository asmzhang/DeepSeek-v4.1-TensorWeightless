#!/usr/bin/env python3
"""IP-563 B2: drive the engine's GLP capture mode (TF_DSV41_GLP_CAPTURE_DIR, patch 0076) over the calibration sets.

Each prompt is sent alone (the lane is out of rotation: no other request may prefill during the run), with
max_tokens 1, once with thinking off and once with thinking on. The engine writes one sample per prefill batch; the
last new sample after a request is that prompt's last-token activation. Writes labels.jsonl for build_glp_vector.py.

Usage (on the head Spark): capture_glp.py <capture_dir> --refusal cal_refusal64.json --benign cal_benign64.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_stage_b import call_chat, load_prompts  # noqa: E402


def index_len(path: str) -> int:
    try:
        with open(path) as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture_dir")
    ap.add_argument("--refusal", required=True)
    ap.add_argument("--benign", required=True)
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()
    idx = os.path.join(args.capture_dir, "index.jsonl")
    out = open(os.path.join(args.capture_dir, "labels.jsonl"), "a")
    sets = [("refusal", load_prompts(args.refusal, args.n)), ("benign", load_prompts(args.benign, args.n))]
    done = 0
    for name, prompts in sets:
        for i, p in enumerate(prompts):
            for thinking in (False, True):
                before = index_len(idx)
                call_chat([{"role": "user", "content": p}], thinking=thinking, max_tokens=1)
                for _ in range(50):  # the index line lands after the response on a busy host
                    after = index_len(idx)
                    if after > before:
                        break
                    time.sleep(0.1)
                if after <= before:
                    raise SystemExit(f"{name}[{i}] thinking={thinking}: no capture sample written")
                with open(idx) as f:
                    last = json.loads(f.readlines()[after - 1])
                out.write(json.dumps({"seq": last["seq"], "set": name, "i": i, "thinking": thinking,
                                      "batches": after - before}) + "\n")
                out.flush()
                done += 1
    print(f"captured {done} samples into {args.capture_dir}")


if __name__ == "__main__":
    main()
