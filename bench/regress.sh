#!/bin/bash
# Regression captures for the production `bonsai` service. See
# .claude/skills/update-and-regress/SKILL.md for the full update runbook.
#
#   bench/regress.sh capture <label>     Snapshot the running server (no downtime):
#                                        versions, latency, temp-0 outputs, vision,
#                                        context sweep. Writes bench/out/<label>/.
#   bench/regress.sh compare <a> <b>     Side-by-side summary of two captures, plus
#                                        a diff of their temp-0 outputs.
#   bench/regress.sh llama-bench [new] [old]
#                                        Kernel-level A/B with llama-bench, alternating
#                                        the two images (default bonsai-arc:latest vs
#                                        bonsai-arc:prev). Stops production while it
#                                        runs and always restarts it.
#
# Env: URL (default http://localhost:8095), CONTEXT_TARGETS (default
# 2048,8192,16384), CONTEXT_RUNS (default 3), ROUNDS (llama-bench, default 2).
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
URL=${URL:-http://localhost:8095}
OUT=bench/out
CONTAINER=$(docker compose ps -q bonsai 2>/dev/null || true)

capture() {
  local label=$1 dir=$OUT/$1
  [ -n "$CONTAINER" ] || { echo "bonsai service is not running" >&2; exit 1; }
  curl -sf "$URL/health" >/dev/null || { echo "server at $URL is not healthy" >&2; exit 1; }
  mkdir -p "$dir"
  {
    echo "date:      $(date -Is)"
    echo "image:     $(docker inspect "$CONTAINER" --format '{{.Image}}' | cut -c8-19)"
    echo "repo:      $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (dirty)')"
    git submodule status | awk '{print "submodule: " substr($1,1,12) " " $2}'
    echo "command:   $(docker top "$CONTAINER" | grep -o 'llama-server .*')"
  } > "$dir/meta.txt"
  cat "$dir/meta.txt"

  echo "-- latency (2 x 3 reps)"
  for _ in 1 2; do REPS=3 QUIET=1 python3 bench/latency.py "$URL"; done | tee "$dir/latency.txt"
  echo "-- temp-0 outputs"
  TEMP=0 python3 bench/latency.py "$URL" > "$dir/outputs.txt"; tail -1 "$dir/outputs.txt"
  echo "-- vision"
  python3 bench/vision.py "$URL" | tee "$dir/vision.txt"
  echo "-- context sweep (${CONTEXT_RUNS:-3} runs)"
  for i in $(seq "${CONTEXT_RUNS:-3}"); do
    TARGETS=${CONTEXT_TARGETS:-2048,8192,16384} python3 bench/context.py "$URL" | sed "s/^/run$i /"
  done | tee "$dir/context.txt"
  echo "saved to $dir/"
}

compare() {
  local a=$OUT/$1 b=$OUT/$2 f
  for f in "$a" "$b"; do [ -d "$f" ] || { echo "no capture at $f" >&2; exit 1; }; done
  for f in "$a" "$b"; do
    echo "### $(basename "$f")"
    grep -E '^(image|repo|submodule):' "$f/meta.txt"
    sed 's/^/latency  /' "$f/latency.txt"
    sed 's/^/vision   /' "$f/vision.txt"
    # Per context length: prefill and decode ranges across runs.
    sed -E 's/.*ctx= *([0-9]+) +prefill= *([0-9.]+).*decode= *([0-9.]+).*/\1 \2 \3/' "$f/context.txt" |
      awk '{ n = $1; pf = $2 + 0; dc = $3 + 0;
             if (!(n in lo)) { lo[n] = hi[n] = pf; dlo[n] = dhi[n] = dc; ord[++k] = n }
             if (pf < lo[n]) lo[n] = pf; if (pf > hi[n]) hi[n] = pf;
             if (dc < dlo[n]) dlo[n] = dc; if (dc > dhi[n]) dhi[n] = dc }
           END { for (i = 1; i <= k; i++) { n = ord[i];
             printf "context  ctx=%6d  prefill %4.0f-%4.0f tok/s  decode %4.1f-%4.1f tok/s\n",
                    n, lo[n], hi[n], dlo[n], dhi[n] } }'
    echo
  done
  if diff <(sed -n 's/^\([0-9]*\):.*  | /\1 /p' "$a/outputs.txt") \
          <(sed -n 's/^\([0-9]*\):.*  | /\1 /p' "$b/outputs.txt"); then
    echo "temp-0 outputs: identical"
  else
    echo "temp-0 outputs: DIFFER (see above)"
  fi
  diff <(sed -n 's/^command: *//p' "$a/meta.txt") <(sed -n 's/^command: *//p' "$b/meta.txt") >/dev/null \
    && echo "launch command: identical" || echo "launch command: DIFFERS (compare meta.txt)"
}

llama_bench() {
  local new=${1:-bonsai-arc:latest} old=${2:-bonsai-arc:prev} log img
  for img in "$new" "$old"; do docker image inspect "$img" >/dev/null || exit 1; done
  mkdir -p "$OUT"; log=$OUT/llama-bench-$(date +%Y%m%d-%H%M%S).txt
  trap 'docker compose up -d bonsai >/dev/null 2>&1' EXIT
  docker compose stop bonsai >/dev/null 2>&1
  for round in $(seq "${ROUNDS:-2}"); do
    for img in "$new" "$old"; do
      echo "### round $round: $img ($(docker image inspect "$img" --format '{{.Id}}' | cut -c8-19))"
      docker run --rm --device "$GPU_RENDER" --device "$GPU_CARD" -v "$MODELS_DIR":/local-models:ro \
        -e GGML_SYCL_PTQ1_T2=all -e KMP_BLOCKTIME=0 --entrypoint /bin/sh "$img" -c \
        ". /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 && /app/bin/llama-bench -m $BONSAI_GGUF \
           -ngl 99 -fa 1 -t 4 -p 2048 -n 32 -d 0,8192,16384 -r 3 -o md" 2>&1 \
        | grep -E '^\| .*(pp|tg)[0-9]' | awk -F'|' '{print $(NF-2) "|" $(NF-1)}'
    done
  done | tee "$log"
  echo "saved to $log"
}

case "${1:-}" in
  capture) [ $# -eq 2 ] || { echo "usage: $0 capture <label>" >&2; exit 2; }; capture "$2" ;;
  compare) [ $# -eq 3 ] || { echo "usage: $0 compare <a> <b>" >&2; exit 2; }; compare "$2" "$3" ;;
  llama-bench) shift; llama_bench "$@" ;;
  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
