#!/usr/bin/env python3
"""Validate a GLP v3 sidecar offline with the exact fail-closed rules of TensorFold glp.zig.

Usage: glpcheck.py <control.gguf> [--layers 40] [--width 5120]
Exit 0 when the file is servable, 1 with the refusal reason otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import struct
import sys

HOOK = "hc_fold_pre_engram"
_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_FM = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<B",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_DIRECTION_RE = re.compile(r"direction\.(\d+)(?:\.(\d+))?")


def _int_meta(meta: dict, key: str, default: int) -> int:
    v = meta.get(key)
    if v is None or v == "":
        return default
    return int(float(str(v)))


def read_gguf(path: str) -> tuple[dict, dict[str, tuple[float, ...]], bytes]:
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"GGUF":
        raise ValueError(f"{path}: bad magic, not a GGUF file")
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
    if ver != 3:
        raise ValueError(f"{path}: GGUF version {ver}, expected 3")
    off = 24

    def rd_string(o: int) -> tuple[str, int]:
        if o + 8 > len(data):
            raise ValueError(f"{path}: truncated GGUF string length")
        (n,) = struct.unpack_from("<Q", data, o)
        o += 8
        if o + n > len(data):
            raise ValueError(f"{path}: truncated GGUF string body")
        return data[o : o + n].decode("utf-8"), o + n

    meta: dict = {}
    for _ in range(n_kv):
        key, off = rd_string(off)
        (vtype,) = struct.unpack_from("<I", data, off)
        off += 4
        if vtype == 8:
            val, off = rd_string(off)
        elif vtype == 9:
            etype, cnt = struct.unpack_from("<IQ", data, off)
            off += 12
            if etype == 8:
                val = []
                for _ in range(cnt):
                    s, off = rd_string(off)
                    val.append(s)
            else:
                if etype not in _FM:
                    raise ValueError(f"{path}: unsupported GGUF array type {etype}")
                val = struct.unpack_from(f"<{cnt}{_FM[etype][1]}", data, off)
                off += _SZ[etype] * cnt
        else:
            if vtype not in _FM:
                raise ValueError(f"{path}: unsupported GGUF value type {vtype}")
            (val,) = struct.unpack_from(_FM[vtype], data, off)
            off += _SZ[vtype]
        meta[key] = val

    infos = []
    for _ in range(n_tensors):
        name, off = rd_string(off)
        (nd,) = struct.unpack_from("<I", data, off)
        off += 4
        dims = struct.unpack_from(f"<{nd}Q", data, off)
        off += 8 * nd
        (tt,) = struct.unpack_from("<I", data, off)
        off += 4
        (toff,) = struct.unpack_from("<Q", data, off)
        off += 8
        infos.append((name, dims, tt, toff))

    align = int(meta.get("general.alignment", 32))
    if align <= 0:
        raise ValueError(f"{path}: invalid general.alignment {align}")
    base = (off + align - 1) // align * align
    tensors: dict[str, tuple[float, ...]] = {}
    tensor_bytes: dict[str, bytes] = {}
    for name, dims, tt, toff in infos:
        if tt != 0:
            raise ValueError(f"{path}: {name} is not F32 (ggml type {tt})")
        n = 1
        for d in dims:
            n *= d
        pos = base + toff
        if pos + 4 * n > len(data):
            raise ValueError(f"{path}: {name} extends past EOF")
        tensor_bytes[name] = data[pos : pos + 4 * n]
        tensors[name] = struct.unpack_from(f"<{n}f", data, pos)
    return meta, tensors, tensor_bytes, data


def load(path: str, *, layers: int, width: int) -> dict:
    meta, tensors, tensor_bytes, raw = read_gguf(path)
    sha_hex = hashlib.sha256(raw).hexdigest()
    sha31 = int.from_bytes(hashlib.sha256(raw).digest()[:4], "little") & 0x7FFF_FFFF

    mode = meta.get("glp.mode")
    if mode is None:
        raise ValueError(f"{path}: no glp.mode; refusing to guess additive or projective semantics")
    if mode != "project":
        raise ValueError(f"{path}: glp.mode={mode!r}; engine implements only projective ablation")

    file_hook = meta.get("glp.hook_point")
    if file_hook != HOOK:
        raise ValueError(f"{path}: glp.hook_point={file_hook!r}, expected {HOOK!r}")
    derived_at = meta.get("glp.derived_at", HOOK)
    if derived_at != HOOK:
        raise ValueError(f"{path}: glp.derived_at={derived_at!r} does not match {HOOK!r}")

    version = _int_meta(meta, "glp.spec_version", 1)
    if version != 3:
        raise ValueError(f"{path}: glp.spec_version={version}; fold + companion writer require version 3")
    if _int_meta(meta, "glp.rank", 1) != 1:
        raise ValueError(f"{path}: only rank-1 vectors are implemented")
    scales = sorted(set(meta) & {"glp.dir_scales", "glp.layer_scales"})
    if scales:
        raise ValueError(f"{path}: {', '.join(scales)} requires per-direction/per-layer alphas not implemented")

    alpha = float(meta.get("glp.alpha_default", 1.0))
    if not math.isfinite(alpha):
        raise ValueError(f"{path}: glp.alpha_default must be finite")

    grouped: dict[int, tuple[float, ...]] = {}
    for name, vals in tensors.items():
        m = _DIRECTION_RE.fullmatch(name)
        if m is None:
            if name.startswith("direction."):
                raise ValueError(f"{path}: malformed direction tensor name {name!r}")
            continue
        idx, j = int(m.group(1)), int(m.group(2) or 0)
        if idx < 1:
            raise ValueError(f"{path}: {name} is invalid; direction.0 cannot be expressed")
        if j != 0:
            raise ValueError(f"{path}: {name} is rank-{j + 1}; only rank 1 is implemented")
        if idx >= layers:
            raise ValueError(f"{path}: direction.{idx} exceeds model layer count {layers} (valid 1..{layers - 1})")
        if len(vals) != width:
            raise ValueError(f"{path}: direction.{idx} is {len(vals)} wide; expected hidden width {width}")
        sq = 0.0
        for x in vals:
            if not math.isfinite(x):
                raise ValueError(f"{path}: direction.{idx} contains non-finite element")
            sq += float(x) * float(x)
        norm = math.sqrt(sq)
        if not math.isfinite(norm) or norm <= 0.0:
            raise ValueError(f"{path}: direction.{idx} must be finite and nonzero")
        if abs(norm - 1.0) > 1e-3:
            raise ValueError(f"{path}: direction.{idx} is not unit-norm (norm={norm:.6f}, |norm-1|>1e-3)")
        grouped[idx] = vals

    if not grouped:
        raise ValueError(f"{path}: no direction.<N> tensors found")

    declared = meta.get("glp.layer_ids_zero_based")
    if declared:
        try:
            want = sorted(int(x) for x in str(declared).split(",") if x.strip())
        except ValueError:
            raise ValueError(f"{path}: glp.layer_ids_zero_based is not a comma list of integers") from None
        if want and want != sorted(grouped):
            raise ValueError(f"{path}: declared layers {want} do not match tensor layers {sorted(grouped)}")

    csha = str(meta.get("glp.content_sha256") or "").strip()
    if csha:
        h = hashlib.sha256()
        for idx in sorted(grouped):
            h.update(tensor_bytes[f"direction.{idx}"])
        if h.hexdigest().lower() != csha.lower():
            raise ValueError(f"{path}: glp.content_sha256 mismatch ({h.hexdigest()} != {csha})")

    return {
        "meta": meta,
        "layers": sorted(grouped),
        "dirs": grouped,
        "alpha": alpha,
        "width": width,
        "sha256": sha_hex,
        "sha31": sha31,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("file")
    ap.add_argument("--layers", type=int, default=40, help="decoder layers (DeepSeek-V4.1-Flash: 40)")
    ap.add_argument("--width", type=int, default=5120, help="hidden width of each stream copy (not hc_mult * hidden)")
    args = ap.parse_args()
    try:
        got = load(args.file, layers=args.layers, width=args.width)
    except (ValueError, OSError, struct.error) as exc:
        print(f"glpcheck: {exc}", file=sys.stderr)
        sys.exit(1)
    meta = got["meta"]
    print(f"{args.file}: servable")
    print(
        f"  mode=project hook={HOOK} spec_version={meta.get('glp.spec_version', 1)} "
        f"rank={meta.get('glp.rank', 1)}"
    )
    print(
        f"  layers {got['layers'][0]}..{got['layers'][-1]} ({len(got['layers'])} steered), "
        f"width {got['width']} per copy, alpha_default {got['alpha']}"
    )
    base = meta.get("glp.base_model") or meta.get("general.base_model.0.name") or "?"
    rev = str(meta.get("glp.base_revision") or meta.get("general.base_model.0.version") or "?")[:12]
    print(f"  base model: {base} @ {rev}; file sha256 {got['sha256'][:16]}...")


if __name__ == "__main__":
    main()
