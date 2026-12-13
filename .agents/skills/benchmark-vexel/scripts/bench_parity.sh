#!/usr/bin/env bash
# Warm benchmark + lossless greedy parity verifier for Vexel CLI.
# Usage:
#   bench_parity.sh --model PATH [--draft PATH] [--max-tokens N] [--prompt TEXT] [--bin ./vexel]
set -euo pipefail

BIN="./vexel"
MODEL=""
DRAFT=""
MAX_TOKENS=64
PROMPT='Update the field timeout from 30 to 60 in this JSON config and return the complete JSON unchanged otherwise:
{"service": "vexel-inference", "host": "127.0.0.1", "port": 8080, "grpc_port": 9090, "timeout": 30, "max_batch_size": 16, "max_tokens": 256, "model": "vexel-test"}
Updated JSON:'

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin)        BIN="$2"; shift 2 ;;
    --model)      MODEL="$2"; shift 2 ;;
    --draft)      DRAFT="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --prompt)     PROMPT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$MODEL" ]]; then
  echo "Error: --model is required" >&2
  exit 2
fi

TMPDIR_RUN=$(mktemp -d)
trap 'rm -rf "$TMPDIR_RUN"' EXIT

strip_diag() {
  # Remove runtime diagnostic lines printed to stdout while preserving generated text.
  grep -v -E '^\[(CONFIG|DEBUG|MTP)\]' | sed '/^[[:space:]]*$/d'
}

echo "=== Warmup (8 tok) ==="
"$BIN" --model "$MODEL" --stats generate --temperature 0 --max-tokens 8 --prompt "Hi" >/dev/null

echo "=== 1. Pure ($MAX_TOKENS tok) ==="
"$BIN" --model "$MODEL" --stats generate --temperature 0 --max-tokens "$MAX_TOKENS" --prompt "$PROMPT" >"$TMPDIR_RUN/pure.out"

echo "=== 2. --speculative ($MAX_TOKENS tok) ==="
"$BIN" --model "$MODEL" --speculative --stats generate --temperature 0 --max-tokens "$MAX_TOKENS" --prompt "$PROMPT" >"$TMPDIR_RUN/spec.out"

strip_diag <"$TMPDIR_RUN/pure.out" >"$TMPDIR_RUN/pure.clean"
strip_diag <"$TMPDIR_RUN/spec.out" >"$TMPDIR_RUN/spec.clean"

if diff -u "$TMPDIR_RUN/pure.clean" "$TMPDIR_RUN/spec.clean"; then
  echo "[PARITY OK] Pure == --speculative"
else
  echo "[PARITY FAIL] Pure != --speculative" >&2
  exit 1
fi

if [[ -n "$DRAFT" ]]; then
  echo "=== 3. --draft-model ($MAX_TOKENS tok) ==="
  "$BIN" --model "$MODEL" --draft-model "$DRAFT" --stats generate --temperature 0 --max-tokens "$MAX_TOKENS" --prompt "$PROMPT" >"$TMPDIR_RUN/draft.out"
  strip_diag <"$TMPDIR_RUN/draft.out" >"$TMPDIR_RUN/draft.clean"
  if diff -u "$TMPDIR_RUN/pure.clean" "$TMPDIR_RUN/draft.clean"; then
    echo "[PARITY OK] Pure == --draft-model"
  else
    echo "[PARITY FAIL] Pure != --draft-model" >&2
    exit 1
  fi
fi
