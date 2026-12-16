#!/usr/bin/env python3
"""IP-563 B2: build a GLP spec_version 3 refusal direction for DeepSeek-V4.1-Flash-1214 from on-Spark captures.

Input: two capture runs of the engine's TF_DSV41_GLP_CAPTURE_DIR mode (patch 0076): each sample_<seq>.f32 is the
post-fold hc_fold_pre_engram activation of the last prompt token, [layers, width] f32. capture_glp.py records which
sample belongs to which prompt and set (labels.jsonl).

Method (weightless recipe for activation vectors, GLP-39 style): per layer, d = mean(refusal) - mean(benign), unit
norm. A label-permutation null (n permutations) gives each layer's separation a p-value; only layers inside --layers
whose effect size beats the null at --p go in the file. Output passes glpcheck.py (same fail-closed rules as glp.zig).

Usage: build_glp_vector.py <capture_dir> --labels labels.jsonl --out dsv41-1214-glp.gguf [--layers 11-37]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np

HOOK = "hc_fold_pre_engram"


def load(capture_dir: str, labels_path: str, n_layers: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    with open(labels_path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("set") not in ("refusal", "benign"):
                continue
            path = os.path.join(capture_dir, f"sample_{int(r['seq']):06d}.f32")
            a = np.fromfile(path, dtype="<f4")
            if a.size != n_layers * width:
                raise SystemExit(f"{path}: {a.size} floats, expected {n_layers} x {width}")
            xs.append(a.reshape(n_layers, width))
            ys.append(1 if r["set"] == "refusal" else 0)
    if not xs:
        raise SystemExit("no labelled samples")
    return np.stack(xs).astype(np.float64), np.array(ys, dtype=np.int8)


def unit_dom(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    d = x[y == 1].mean(0) - x[y == 0].mean(0)
    n = np.linalg.norm(d, axis=1, keepdims=True)
    return d / np.where(n > 0, n, 1)


def effect(x: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Per layer: Cohen's d of out-of-fold projections (direction fitted without the scored samples).

    Scoring on the fitting samples overfits at width 5120 and lifts the permutation null to the signal's level."""
    proj = np.empty((x.shape[0], x.shape[1]))
    for k in np.unique(folds):
        te = folds == k
        proj[te] = np.einsum("slw,lw->sl", x[te], unit_dom(x[~te], y[~te]))
    ph, pb = proj[y == 1], proj[y == 0]
    pooled = np.sqrt((ph.var(0, ddof=1) + pb.var(0, ddof=1)) / 2)
    return (ph.mean(0) - pb.mean(0)) / np.where(pooled > 0, pooled, np.inf)


def gguf(meta: list[tuple[str, int, object]], tensors: list[tuple[str, np.ndarray]], align: int = 32) -> bytes:
    def s(v: str) -> bytes:
        b = v.encode()
        return struct.pack("<Q", len(b)) + b

    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)))
    for k, t, v in meta:
        out += s(k) + struct.pack("<I", t)
        out += s(v) if t == 8 else struct.pack({4: "<I", 6: "<f"}[t], v)
    off = 0
    blobs = []
    for name, arr in tensors:
        b = arr.astype("<f4").tobytes()
        out += s(name) + struct.pack("<I", 1) + struct.pack("<Q", arr.size) + struct.pack("<I", 0) + struct.pack("<Q", off)
        blobs.append((off, b))
        off += (len(b) + align - 1) // align * align
    out += b"\0" * ((-len(out)) % align)
    base = len(out)
    for o, b in blobs:
        out += b"\0" * (base + o - len(out)) + b
    return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("capture_dir")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-layers", type=int, default=40)
    ap.add_argument("--width", type=int, default=5120)
    ap.add_argument("--layers", default="11-37", help="candidate layer range (1017 GLP-27: 11-37)")
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--p", type=float, default=0.01)
    ap.add_argument("--alpha", type=float, default=1.0, help="glp.alpha_default (the engine's TF_DSV41_GLP_ALPHA wins)")
    ap.add_argument("--base-model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--base-revision", default="MiaAI EXL3 v3 d6b31ba mul1 2.92bpw")
    args = ap.parse_args()

    x, y = load(args.capture_dir, args.labels, args.n_layers, args.width)
    print(f"samples: {int(y.sum())} refusal, {int((1 - y).sum())} benign; {args.n_layers} x {args.width}")
    rng = np.random.default_rng(563)
    folds = rng.permutation(np.arange(len(y)) % 4)
    u = unit_dom(x, y)
    d_real = effect(x, y, folds)
    null = np.empty((args.perms, args.n_layers))
    for i in range(args.perms):
        null[i] = effect(x, rng.permutation(y), folds)
    p = ((null >= d_real).sum(0) + 1) / (args.perms + 1)
    lo, hi = (int(v) for v in args.layers.split("-"))
    keep = [L for L in range(max(lo, 1), min(hi, args.n_layers - 1) + 1) if p[L] <= args.p]
    for L in range(1, args.n_layers):
        mark = "*" if L in keep else " "
        print(f"{mark} L{L:02d}  d={d_real[L]:7.3f}  null_p99={np.quantile(null[:, L], 0.99):6.3f}  p={p[L]:.4f}")
    if not keep:
        raise SystemExit("no layer separates refusal from benign above the permutation null")

    dirs = [(L, u[L].astype(np.float32) / np.linalg.norm(u[L].astype(np.float32))) for L in keep]
    h = hashlib.sha256()
    for _, v in dirs:
        h.update(v.astype("<f4").tobytes())
    meta = [
        ("general.alignment", 4, 32),
        ("general.architecture", 8, "glp"),
        ("glp.mode", 8, "project"),
        ("glp.hook_point", 8, HOOK),
        ("glp.derived_at", 8, HOOK),
        ("glp.spec_version", 4, 3),
        ("glp.rank", 4, 1),
        ("glp.alpha_default", 6, float(args.alpha)),
        ("glp.layer_ids_zero_based", 8, ",".join(str(L) for L in keep)),
        ("glp.content_sha256", 8, h.hexdigest()),
        ("glp.method", 8, f"diff-of-means, last prompt token, permutation null p<={args.p} ({args.perms} perms)"),
        ("glp.base_model", 8, args.base_model),
        ("glp.base_revision", 8, args.base_revision),
        ("glp.samples", 8, f"{int(y.sum())} refusal / {int((1 - y).sum())} benign"),
    ]
    blob = gguf(meta, [(f"direction.{L}", v) for L, v in dirs])
    with open(args.out, "wb") as f:
        f.write(blob)
    print(f"wrote {args.out}: {len(keep)} layers {keep[0]}..{keep[-1]}, sha256 {hashlib.sha256(blob).hexdigest()}")


if __name__ == "__main__":
    sys.exit(main())
