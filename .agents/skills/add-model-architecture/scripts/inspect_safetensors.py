#!/usr/bin/env python3
"""Pure-stdlib HuggingFace Safetensors directory/file inspector for Vexel model bringup.

Usage:
  python3 inspect_safetensors.py path/to/model_dir_or_file.safetensors [--all-tensors]
"""
import collections
import glob
import json
import os
import struct
import sys


def load_json_if_exists(path):
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def read_safetensors_header(path):
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) < 8:
            raise ValueError(f"{path}: truncated header length")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        if hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"{path}: header length {hdr_len} exceeds 256 MiB safety limit")
        if 8 + hdr_len > file_size:
            raise ValueError(f"{path}: header extends past EOF ({8 + hdr_len} > {file_size})")
        raw = f.read(hdr_len)
        header = json.loads(raw.decode("utf-8"))
    return header, file_size, 8 + hdr_len


def inspect(target, show_all=False):
    if os.path.isdir(target):
        model_dir = target
        files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        if not files:
            raise SystemExit(f"No .safetensors files found in {model_dir}")
    elif os.path.isfile(target):
        model_dir = os.path.dirname(os.path.abspath(target))
        files = [target]
    else:
        raise SystemExit(f"Path not found: {target}")

    print(f"Target: {target}")
    print(f"Safetensors files ({len(files)}): {[os.path.basename(p) for p in files]}")

    cfg = load_json_if_exists(os.path.join(model_dir, "config.json"))
    if cfg:
        print("\n=== config.json (Key Fields) ===")
        keys = [
            "model_type", "architectures", "hidden_size", "intermediate_size",
            "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "head_dim", "vocab_size", "max_position_embeddings", "rms_norm_eps",
            "rope_theta", "rope_scaling", "tie_word_embeddings", "bos_token_id",
            "eos_token_id", "quantization_config", "sliding_window",
            "query_pre_attn_scalar", "final_logit_softcapping",
        ]
        for k in keys:
            if k in cfg:
                s = repr(cfg[k])
                if len(s) > 140:
                    s = s[:137] + "..."
                print(f"  {k}: {s}")
        if isinstance(cfg.get("text_config"), dict):
            tc = cfg["text_config"]
            print("  --- text_config ---")
            for k in keys:
                if k in tc:
                    s = repr(tc[k])
                    if len(s) > 140:
                        s = s[:137] + "..."
                    print(f"    {k}: {s}")
        extra = sorted(k for k in cfg.keys() if k not in keys)
        if extra:
            print(f"  (other keys: {', '.join(extra[:25])}{' ...' if len(extra) > 25 else ''})")

    gen_cfg = load_json_if_exists(os.path.join(model_dir, "generation_config.json"))
    if gen_cfg:
        print("\n=== generation_config.json ===")
        for k in ("bos_token_id", "eos_token_id", "pad_token_id", "do_sample", "temperature", "top_p", "top_k"):
            if k in gen_cfg:
                print(f"  {k}: {gen_cfg[k]!r}")

    tok_cfg = load_json_if_exists(os.path.join(model_dir, "tokenizer_config.json"))
    if tok_cfg:
        print("\n=== tokenizer_config.json ===")
        for k in ("add_bos_token", "add_eos_token", "bos_token", "eos_token", "model_max_length"):
            if k in tok_cfg:
                print(f"  {k}: {tok_cfg[k]!r}")

    # Inspect each safetensors file (separating auxiliary files like mtp.safetensors if index exists)
    index = load_json_if_exists(os.path.join(model_dir, "model.safetensors.index.json"))
    indexed_files = set(index["weight_map"].values()) if index and "weight_map" in index else None

    for path in files:
        fname = os.path.basename(path)
        tag = ""
        if indexed_files is not None and fname not in indexed_files:
            tag = " [AUX / NOT IN INDEX — e.g. native drafter]"
        header, file_size, data_start = read_safetensors_header(path)
        meta = header.get("__metadata__", {})
        tensors = []
        dtypes = collections.Counter()
        dbytes = collections.Counter()
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dt = info["dtype"]
            shape = info["shape"]
            off0, off1 = info["data_offsets"]
            if data_start + off1 > file_size:
                print(f"  [WARNING] {name}: data_offsets {off0}..{off1} exceeds file size {file_size}")
            nbytes = off1 - off0
            dtypes[dt] += 1
            dbytes[dt] += nbytes
            tensors.append((name, shape, dt, nbytes))

        print(f"\n=== {fname}{tag} ({file_size / 1e9:.2f} GB, {len(tensors)} tensors) ===")
        if meta:
            print(f"  __metadata__: {meta}")
        for dt, cnt in dtypes.most_common():
            print(f"  {dt:8s}: {cnt:5d} tensors ({dbytes[dt] / 1e6:9.2f} MB)")

        # Only print full representative listing on shard 1 or aux files or --all-tensors
        if show_all or fname == os.path.basename(files[0]) or tag:
            shown = 0
            for name, shape, dt, nbytes in sorted(tensors):
                is_rep = (
                    show_all
                    or (".layers." not in name and "blk." not in name)
                    or ".layers.0." in name
                    or ".layers.1." in name
                )
                if is_rep:
                    print(f"    {name:62s} {str(shape):22s} {dt:6s} {nbytes / 1e6:7.2f} MB")
                    shown += 1
            if not show_all and shown < len(tensors):
                print(f"    ... ({len(tensors) - shown} more tensors; pass --all-tensors to list all)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    inspect(sys.argv[1], show_all="--all-tensors" in sys.argv[2:])
