---
name: download-gguf-model
description: >-
  Reliable Hugging Face GGUF discovery, resumable download, and header
  verification on macOS. Use when searching for or downloading GGUF models
  (including multi-shard split GGUFs) into models/.
---

# Download & Verify GGUF Models on macOS

## Environment Rules

- **Use `curl`, not Python `urllib`:** System Python 3.14 lacks the macOS CA bundle (`SSLCertVerificationError`). `/usr/bin/curl` uses macOS system trust stores natively.
- **Never commit downloaded models:** Store downloads under `models/<family>/` (the `models` symlink is intentionally untracked).
- **Avoid overlapping heavy GPU benchmarks** with multi-GB disk writes.

## Step 1: Discover Models & Exact File Sizes via Hugging Face API

Query repos and list `.gguf` files + byte sizes using `curl` piped into stdlib Python JSON parsing:

```bash
# Search repos
curl -sS "https://huggingface.co/api/models?search=gemma-4&sort=downloads&direction=-1&limit=15" \
  | python3 -c 'import sys,json; [print(f"{m[\"id\"]:48s} gated={m.get(\"gated\")}") for m in json.load(sys.stdin)]'

# List GGUF files & exact sizes in a repo
curl -sS "https://huggingface.co/api/models/ORG/REPO/tree/main" \
  | python3 -c 'import sys,json; [print(f"{x[\"path\"]:55s} {x.get(\"size\",0)/1e9:7.2f} GB") for x in json.load(sys.stdin) if x["path"].endswith(".gguf")]'
```

Note split-shard naming (`*-00001-of-0000N.gguf`): all shards must be placed in the same directory so Vexel's split-GGUF loader discovers them automatically when passed shard 1.

## Step 2: Resumable Download (Survives Sleep & Peer Resets)

Always pass `-fL -C - --retry 3 --speed-time 20` so macOS sleep / TCP peer resets (`curl exit 56`) auto-resume cleanly without restarting multi-GB files:

```bash
mkdir -p models/<family>
curl -fL -C - --retry 3 --speed-time 20 \
  -o "models/<family>/<file>.gguf" \
  "https://huggingface.co/ORG/REPO/resolve/main/<file>.gguf"
```

If a large download is interrupted, simply re-run the exact same `curl -fL -C -` command to resume from the exact byte offset.

## Step 3: Verify Exact Byte Size & GGUF Header

1. Compare local `stat -f%z` against the Hugging Face API `size` field (exact byte match).
2. Validate GGUF magic, version, architecture, and tensor count using the inspector script:
   ```bash
   python3 .agents/skills/add-model-architecture/scripts/inspect_gguf.py "models/<family>/<file>.gguf"
   ```

## HuggingFace Safetensors Model Directories

Vexel also loads HuggingFace safetensors directories directly (`--model models/<name>`). Download all required config/tokenizer files alongside the `.safetensors` shard(s) (and any bundled drafter such as `mtp.safetensors`):

```bash
# List all files in the repo
curl -sS "https://huggingface.co/api/models/ORG/REPO/tree/main" \
  | python3 -c 'import sys,json; [print(f"{x[\"path\"]:55s} {x.get(\"size\",0)/1e9:7.2f} GB") for x in json.load(sys.stdin)]'

# Download config, tokenizer, index, and safetensors shards with resume
mkdir -p models/<name>
for f in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors.index.json; do
  curl -fL -C - --retry 3 -o "models/<name>/$f" "https://huggingface.co/ORG/REPO/resolve/main/$f" || true
done
```

Verify the downloaded safetensors directory headers, bounds, and config metadata:
```bash
python3 .agents/skills/add-model-architecture/scripts/inspect_safetensors.py "models/<name>"
```
