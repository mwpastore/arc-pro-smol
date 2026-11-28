#!/bin/bash
# A/B benchmark: the production `bonsai` service (Prism fork + BONSAI_GGUF)
# against upstream llama.cpp's Intel image with an upstream-format GGUF, plus
# the fork with a q4_0 KV cache. See bench/README.md.
#
# Usage: bench/ab-upstream.sh [kv-type ...]    (upstream KV types; default: q4_0 f16)
#
# Stops the `bonsai` service while the other variants run (the GPU can't hold
# two) and always starts it again on exit. Server logs go to bench/out/.
#
# Overridable: UPSTREAM=0 (skip upstream), FORK_Q4=0 (skip fork + q4_0 KV),
# UPSTREAM_IMAGE, UPSTREAM_GGUF (file name in the BONSAI_GGUF snapshot dir;
# upstream can't read Prism-private PQ2_0/PTQ1_0 types), SPEC_ARGS,
# TARGETS (context lengths for context.py), REPS.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a

UPSTREAM_IMAGE=${UPSTREAM_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-intel}
UPSTREAM_GGUF=${UPSTREAM_GGUF:-Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf}
SPEC_ARGS=${SPEC_ARGS:---spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.1}
export TARGETS=${TARGETS:-64,2048,8192,16384}
REPS=${REPS:-3}
UPSTREAM=${UPSTREAM:-1} FORK_Q4=${FORK_Q4:-1}
if [ $# -gt 0 ]; then KV_TYPES=("$@"); else KV_TYPES=(q4_0 f16); fi
MODELS_DIR=${MODELS_DIR:-/local-models}
GPU_CARD=${GPU_CARD:-/dev/dri/card0} GPU_RENDER=${GPU_RENDER:-/dev/dri/renderD128}
SNAP=$(dirname "$BONSAI_GGUF")                  # container path
HOST_SNAP=$MODELS_DIR${SNAP#/local-models}      # same directory on the host
PROD=http://localhost:8095 UP=http://localhost:8096
OUT=bench/out; mkdir -p "$OUT"

cleanup() { docker rm -f ab-upstream ab-fork >/dev/null 2>&1 || true; docker compose up -d bonsai >/dev/null; }
trap cleanup EXIT

wait_up() {
  for _ in $(seq 300); do curl -sf "$1/health" >/dev/null && return 0; sleep 2; done
  echo "server at $1 did not come up" >&2; return 1
}
bench() {  # label url
  echo "### $1"
  wait_up "$2" || return 0
  REPS=$REPS QUIET=1 python3 bench/latency.py "$2"
  python3 bench/latency.py "$2" | head -9 || true   # one verbose pass to eyeball outputs
  python3 bench/context.py "$2"
}

if [ "$UPSTREAM" = 1 ] && [ ! -f "$HOST_SNAP/$UPSTREAM_GGUF" ]; then
  echo "downloading $UPSTREAM_GGUF"
  docker run --rm -e HF_HOME=/local-models -e HF_TOKEN -v "$MODELS_DIR":/local-models hf-cli:latest \
    hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF "$UPSTREAM_GGUF" --revision "$(basename "$SNAP")"
fi

docker compose stop bonsai >/dev/null

[ "$UPSTREAM" = 1 ] || KV_TYPES=()
if [ "$UPSTREAM" = 1 ]; then
  docker pull -q "$UPSTREAM_IMAGE" >/dev/null
  VERSION=$(docker run --rm --entrypoint /app/llama-server "$UPSTREAM_IMAGE" --version 2>&1 | grep -o 'commit [0-9a-f]*')
fi
for kv in "${KV_TYPES[@]}"; do
  # shellcheck disable=SC2086
  docker run -d --name ab-upstream -p 8096:8080 \
    --device "$GPU_RENDER" --device "$GPU_CARD" -v "$MODELS_DIR":/local-models:ro \
    -e LLAMA_ARG_REASONING=off -e LLAMA_ARG_THREADS=4 -e KMP_BLOCKTIME=0 \
    "$UPSTREAM_IMAGE" \
    -m "$SNAP/$UPSTREAM_GGUF" --host 0.0.0.0 --port 8080 -ngl 99 -fa on -c 65536 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --jinja \
    --mmproj "$BONSAI_MMPROJ" --image-max-tokens 1024 \
    $SPEC_ARGS --cache-type-k "$kv" --cache-type-v "$kv" >/dev/null
  bench "upstream ($VERSION) + $UPSTREAM_GGUF, $kv KV" "$UP"
  docker logs ab-upstream > "$OUT/upstream-$kv.log" 2>&1
  docker rm -f ab-upstream >/dev/null
done

if [ "$FORK_Q4" = 1 ]; then
  # Same service config, but a q4_0 KV cache with the XMX decode-attention
  # path that reads it directly.
  docker compose run -d --no-deps --name ab-fork -p 8096:8080 \
    -e BONSAI_KV4=1 -e GGML_SYCL_FA_DEC_DPAS=1 bonsai >/dev/null
  bench "fork + $(basename "$BONSAI_GGUF"), q4_0 KV + DPAS" "$UP"
  docker logs ab-fork > "$OUT/fork-q4_0.log" 2>&1
  docker rm -f ab-fork >/dev/null
fi

docker compose up -d bonsai >/dev/null
bench "fork + $(basename "$BONSAI_GGUF") (production)" "$PROD"
