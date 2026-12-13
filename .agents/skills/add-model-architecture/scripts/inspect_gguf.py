#!/usr/bin/env python3
"""Pure-stdlib GGUF v2/v3 inspector for Vexel model bringup.

Usage:
  python3 inspect_gguf.py path/to/model.gguf [--all-tensors] [--norm-stats]
"""
import collections
import math
import os
import struct
import sys

GGUF_TYPES = {
    0: "UINT8", 1: "INT8", 2: "UINT16", 3: "INT16", 4: "UINT32", 5: "INT32",
    6: "FLOAT32", 7: "BOOL", 8: "STRING", 9: "ARRAY", 10: "UINT64", 11: "INT64", 12: "FLOAT64",
}

GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
}


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def read_val(f, vtype):
    if vtype == 0: return struct.unpack("<B", f.read(1))[0]
    if vtype == 1: return struct.unpack("<b", f.read(1))[0]
    if vtype == 2: return struct.unpack("<H", f.read(2))[0]
    if vtype == 3: return struct.unpack("<h", f.read(2))[0]
    if vtype == 4: return struct.unpack("<I", f.read(4))[0]
    if vtype == 5: return struct.unpack("<i", f.read(4))[0]
    if vtype == 6: return struct.unpack("<f", f.read(4))[0]
    if vtype == 7: return bool(struct.unpack("<B", f.read(1))[0])
    if vtype == 8: return read_str(f)
    if vtype == 10: return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11: return struct.unpack("<q", f.read(8))[0]
    if vtype == 12: return struct.unpack("<d", f.read(8))[0]
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if count > 64:
            # Skip large arrays (e.g. tokenizer vocab) cleanly without huge RAM use
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if elem_type in fixed:
                f.seek(count * fixed[elem_type], os.SEEK_CUR)
            elif elem_type == 8:
                for _ in range(count):
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, os.SEEK_CUR)
            else:
                for _ in range(count):
                    read_val(f, elem_type)
            return f"<{GGUF_TYPES.get(elem_type, elem_type)}[{count}]>"
        return [read_val(f, elem_type) for _ in range(count)]
    raise ValueError(f"Unknown GGUF value type {vtype}")


def tensor_nbytes(dims, ttype):
    elems = 1
    for d in dims:
        elems *= d
    _, blk, bpb = GGML_TYPES.get(ttype, (f"UNK({ttype})", 1, 0))
    if bpb == 0:
        return 0
    return (elems // blk) * bpb


def inspect(path, show_all=False, norm_stats=True):
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise SystemExit(f"Not a GGUF file (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        print(f"File: {path}")
        print(f"Size: {file_size:,} B ({file_size / 1e9:.2f} GB) | GGUF v{version} | tensors={n_tensors} | kv={n_kv}")

        kv = {}
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            kv[k] = read_val(f, vt)

        print("\n=== Metadata ===")
        for k, v in kv.items():
            s = repr(v)
            if len(s) > 120:
                s = s[:117] + "..."
            print(f"  {k}: {s}")

        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ttype, off))

        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_offset = (pos + align - 1) // align * align

        qcounts = collections.Counter()
        qbytes = collections.Counter()
        for name, dims, ttype, off in tensors:
            tname = GGML_TYPES.get(ttype, (f"UNK({ttype})", 1, 0))[0]
            qcounts[tname] += 1
            qbytes[tname] += tensor_nbytes(dims, ttype)

        print("\n=== Quantization Histogram ===")
        for tname, cnt in qcounts.most_common():
            print(f"  {tname:10s}: {cnt:4d} tensors  ({qbytes[tname] / 1e6:9.2f} MB)")

        print("\n=== Representative Tensors (globals + blk.0 + blk.1 + blk.3) ===")
        shown = 0
        for name, dims, ttype, off in tensors:
            is_rep = show_all or (not name.startswith("blk.")) or name.startswith(("blk.0.", "blk.1.", "blk.3."))
            if is_rep:
                tname = GGML_TYPES.get(ttype, (f"UNK({ttype})", 1, 0))[0]
                nb = tensor_nbytes(dims, ttype)
                print(f"  {name:48s} {str(dims):22s} {tname:8s} {nb / 1e6:8.2f} MB")
                shown += 1
        if not show_all and shown < len(tensors):
            print(f"  ... ({len(tensors) - shown} more tensors; pass --all-tensors to list all)")

        if norm_stats and tensors:
            print("\n=== F32 Norm / SSM Parameter Weight Stats (check +1.0 / -exp folding) ===")
            checked = 0
            for name, dims, ttype, off in tensors:
                if ttype == 0 and any(tok in name for tok in ("norm", "ssm_a", "ssm_dt", "layer_scale")):
                    if name.startswith("blk.") and not name.startswith(("blk.0.", "blk.3.")):
                        continue
                    n = 1
                    for d in dims:
                        n *= d
                    f.seek(data_offset + off)
                    vals = struct.unpack(f"<{n}f", f.read(4 * n))
                    finite = [v for v in vals if math.isfinite(v)]
                    if finite:
                        mn, mx = min(finite), max(finite)
                        mean = sum(finite) / len(finite)
                        print(f"  {name:48s} n={n:5d} min={mn:+.4f} mean={mean:+.4f} max={mx:+.4f}")
                        checked += 1
                        if checked >= 20:
                            break


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    inspect(sys.argv[1], show_all="--all-tensors" in sys.argv[2:])
