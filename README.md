# Bonsai 2.5 27B on an Intel Arc Pro B50

A Docker Compose setup for running Prism ML's
[Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
on a single Intel Arc Pro B50 (16 GB), tuned for **low latency on small, simple
tasks**: shell command completion, [atuin](https://atuin.sh) AI, short answers
and simple tool calls. It serves an OpenAI-compatible API.

It builds [Prism's llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp)
from source for the B50 and runs it with Prism's
[Bonsai-demo](https://github.com/PrismML-Eng/Bonsai-demo) launch scripts. Both
are git submodules.

**What you get** (measured on a B50, details in [bench/README.md](bench/README.md)):

| | Before | After |
|---|---|---|
| Small task (system prompt + tools, short answer), median wall time | ~1240 ms (without speculation) | **~730–800 ms** |
| Decode, small tasks | ~25 tok/s | **~50 tok/s** (MTP speculative decoding) |
| Decode as context grows (`llama-bench`, no speculation, 0 / 8k / 32k) | 22.6 / 18.8 / 11.2 tok/s (Bonsai-demo's prebuilt binary) | 25.7 / 24.9 / 22.6 tok/s (source build, q4_0 KV) |
| CPU use while serving | ~15 cores busy (OpenMP spinning) | ~1 core |

The default config has a 72k-token KV cache split into 4 parallel slots of 18k
tokens each.

## Prerequisites

- **GPU:** Intel Arc Pro B50. The B580 (also Battlemage G21, `bmg-g21`) should
  work too, but is untested here.
- **Host:** Linux with a kernel whose `xe` driver supports Battlemage. Tested on
  Ubuntu with Linux 7.0. No oneAPI install is needed on the host; it's all in
  the containers.
- **Docker** with Compose v2.17 or newer (for `dockerfile_inline`).
- **Disk:** ~7 GB for the model and vision projector, ~5 GB for the runtime
  image, and a lot more temporarily for the oneAPI build image.
- **A directory for the model cache**, `/local-models` by default (set
  `MODELS_DIR` in `.env` to change it). Models download there in the Hugging
  Face cache layout. The download container runs as root, so the directory
  must be writable by root.

## Quick start

```sh
git clone --recurse-submodules https://github.com/mwpastore/arc-pro-smol.git
cd arc-pro-smol

# Check the B50's device nodes. With an iGPU or a second GPU it may be
# card1 / renderD129; if so, set GPU_CARD and GPU_RENDER in .env.
ls -l /dev/dri/by-path/

# Build (compiles the SYCL kernels ahead of time for the B50; takes a while),
# download the model (~7 GB), and start the server.
docker compose up -d --build

# Wait for the model to load, then try it.
until curl -sf localhost:8095/health; do sleep 2; done
curl -s localhost:8095/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "bonsai2.5-27b",
  "messages": [
    {"role": "system", "content": "Reply with only a shell command, no explanation."},
    {"role": "user", "content": "list listening TCP ports with the owning process"}
  ]
}' | jq -r '.choices[0].message.content'
# ss -tlnp
```

Point clients at `http://<host>:8095/v1` with model name `bonsai2.5-27b`. A
web chat UI is at `http://<host>:8095/`. There is no API key, and CORS allows all
origins, so don't expose the port beyond your LAN.

- `model-download` is a one-shot service. It downloads the files named in
  `.env` from Hugging Face, pinned to the snapshot in their paths, and exits.
  Set `HF_TOKEN` in your shell if you need authenticated downloads.
- To keep models somewhere else, set `MODELS_DIR` in `.env`. The containers
  always see that directory as `/local-models`, so leave the `/local-models/...`
  model paths in `.env` as they are.

## Layout

| Path | What |
|---|---|
| `docker-compose.yaml` | `model-download` (one-shot) and `bonsai` (the server). Every tuning setting is commented. |
| `Dockerfile` | Builds the fork with oneAPI from `intel/omix:0.5.0-devel`, runs it on `intel/omix:0.5.0-runtime`. |
| `.env` | Host model directory, which GGUF and vision projector to run, and the GPU device nodes. |
| `prism-llama.cpp/` | Prism's llama.cpp fork (submodule, `prism` branch). |
| `Bonsai-demo/` | Prism's launch scripts (submodule). Mounted read-only into the container, where they turn the `BONSAI_*` variables into `llama-server` flags. |
| `bench/` | Latency and context benchmarks, plus an A/B script against upstream llama.cpp. See [bench/README.md](bench/README.md). |
| `renovate.json` | Renovate config for the submodules and pinned base images. |
| `.claude/skills/update-and-regress/` | Runbook (and Claude Code skill) for taking updates: tag a rollback image, capture a baseline, merge Renovate PRs, rebuild, compare. |

## Tuning

All settings are environment variables on the `bonsai` service in
`docker-compose.yaml`. `BONSAI_*` variables are read by the Bonsai-demo start
script; `LLAMA_ARG_*` variables go straight to `llama-server`. Apply changes
with `docker compose up -d bonsai`, and measure with
`python3 bench/latency.py` (small tasks) or `python3 bench/context.py` (long
prompts).

### Long contexts: q4_0 KV cache + XMX decode attention

The default f16 KV cache is ~10–15% faster for short prompts. Past ~16k
tokens, a q4_0 KV cache with the fork's XMX decode-attention kernel decodes
faster, and it fits ~3.5× more tokens in the same memory:

```yaml
      - BONSAI_KV4=1               # q4_0 KV cache
      - GGML_SYCL_FA_DEC_DPAS=1    # XMX decode attention (only works with q4_0 KV)
```

With f16 KV, decode (with MTP) drops to ~15 tok/s at ~57k tokens of context.
(Prompts that long need a bigger slot; see Parallel slots below.)
With q4_0 + DPAS, `llama-bench` decode stays at 23–26 tok/s out to 32k, even
without speculation.

### Context size: `BONSAI_CTX`

The default is 73728, the total across all slots (see below). An f16 KV cache
costs ~68 KiB per token, about 2.1 GiB per 32k. At 73728 the B50 has ~1.1 GiB
free after boot and ~0.6 GiB under load, including large images and all four
slots full (see [bench/README.md](bench/README.md#context-size)). 81920 also
runs, but large images leave only ~55 MiB free. To go beyond that, switch to q4_0 KV
(above), or set `BONSAI_MMPROJ_CPU=1`. That moves the vision projector to the
CPU, freeing ~0.6 GiB at the cost of slower image input. (Untested here.)

### Speculative decoding: `BONSAI_SPECULATIVE`, `BONSAI_SPEC_NMAX`, `BONSAI_SPEC_PMIN`

Bonsai 2.5's `*-mtp.gguf` files include a multi-token-prediction (MTP) head
that drafts tokens for the model to verify. Output is the same as without it,
and short-task decode roughly doubles (~25 → ~50 tok/s). This needs an `-mtp`
GGUF in `.env`.

We swept draft length `BONSAI_SPEC_NMAX` (1–6) against minimum draft
probability `BONSAI_SPEC_PMIN` (0–0.6). The defaults, 3 and 0.1, were best or
tied on total time. Prism notes that MTP slows prefill a little, so for
workloads with long prompts and short answers, try `BONSAI_SPECULATIVE=0`.

### Thinking: `LLAMA_ARG_REASONING`

Set to `off` here, because thinking adds hundreds of tokens of latency to tasks
that don't need it. Clients can still turn it on for a single request with
`"chat_template_kwargs": {"enable_thinking": true}` in the request body.

### CPU use: `LLAMA_ARG_THREADS`, `KMP_BLOCKTIME`

All model layers run on the GPU, but Intel OpenMP's worker threads spin while
idle. With the default thread count this kept ~15 cores busy during requests.
`LLAMA_ARG_THREADS=4` and `KMP_BLOCKTIME=0` bring that down to about one core,
with no speed loss.

### Model file: PTQ1_0 vs PQ2_0

The repo publishes the same ternary weights in two Prism-specific packings.
`PTQ1_0` (6.2 GB, 1.75 bits per weight) is smaller on disk than `PQ2_0`
(7.5 GB), and is Prism's recommendation for SYCL. `GGML_SYCL_PTQ1_T2=all`
repacks it at load time for the fork's fast ternary kernels. Switch files by
editing `BONSAI_GGUF` in `.env`.

The saving is on disk and in download size only. On the B50, the fork's
XMX/TernSYCL kernels store every ternary tensor at ~2.125 bits per weight, so
the weights take ~6.7 GiB of VRAM with either file. Ports for other GPUs that
read `PTQ1_0` as stored fit in less, which is part of why the model runs on
8 GB cards (with a small context, no vision projector and one slot).

### Parallel slots: `LLAMA_ARG_N_PARALLEL`

4 slots, each with a fixed quarter of the KV cache (`LLAMA_ARG_KV_UNIFIED=0`),
so a request can use at most `BONSAI_CTX / 4` = 18,432 tokens. Larger prompts
are refused right away with HTTP 400 (`exceed_context_size_error`).
Concurrent requests (say, command completion and atuin at the same time) are
batched rather than queued. Each slot keeps its own cached prompt prefix, so
switching between clients with different system prompts stays fast.

llama-server's default is one unified cache shared by all slots
(`LLAMA_ARG_KV_UNIFIED=1`). Then a single request can use the whole 72k, but
it can also push the other slots' cached prompts out of the cache, so their
next requests reread the whole prompt. To keep the shared pool but still cap
each request, the fork also has `LLAMA_ARG_KV_UNIFIED_PER_SLOT=<tokens>`. For
one long-context client, set `LLAMA_ARG_N_PARALLEL=1`.

### Build: `SYCL_DEVICE_ARCH`

`bmg-g21` compiles the GPU kernels ahead of time for Battlemage. This is also
what enables the fork's XMX kernels for the ternary formats. For other Arc
GPUs, set the matching architecture. `OMIX_VERSION` and `DNNL_PACKAGE` must
match the same oneAPI release.

### Things that didn't help

- **Turning off context checkpoints** (`LLAMA_ARG_CTX_CHECKPOINTS=0`). The
  checkpoints save the model's recurrent state and add ~150 ms to each request.
  Turning them off loses system-prompt reuse, so each request rereads the whole
  prompt (~1.35 s).
- **A larger micro-batch** (`-ub 2048`), and `GGML_SYCL_T2_W8A8_MIN=1024`. Both
  were slower or less stable in `llama-bench`.
- **Upstream llama.cpp** (`ghcr.io/ggml-org/llama.cpp:server-intel`). It can't
  load the `PQ2_0`/`PTQ1_0` files (ggml-org/llama.cpp#29058). With the
  upstream-format `Q2_0` GGUF it runs, but it is ~3× slower on the B50.
  `bench/ab-upstream.sh` repeats the comparison.

### Untested: GPU clock floor

The B50 drops to 400 MHz between requests. Raising the minimum clock might cut
first-token latency, at the cost of idle power:

```sh
echo 2600 | sudo tee /sys/class/drm/card0/device/tile0/gt0/freq0/min_freq
```

## Credits

The model, the llama.cpp fork and the launch scripts are by
[Prism ML](https://huggingface.co/prism-ml); see their model card for the
model license. This repo only wires them together and records the tuning.

## License

This repo's own files are under the [MIT License](LICENSE). The submodules keep
their own licenses: Prism's llama.cpp fork is MIT, and Bonsai-demo is
Apache 2.0.
