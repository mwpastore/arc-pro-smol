# JevK5 on an Intel Arc Pro B50, with Ollaya

A Docker Compose setup for running [JevK5](https://huggingface.co/alibiserikbay/JevK5-GGUF), a
4B decision model, on a single Intel Arc Pro B50 (16 GB) with
[Ollaya](https://github.com/ollaya-dev/ollaya). Ollaya serves TypeSafe's System One API
(`POST /v1/systemone`), so the official TypeSafe SDK and other System One clients work against it
unchanged, as a local stand-in for the hosted Jev model.

A decision model doesn't generate text. For each question it reads the probability of every
option (or of yes/no, or of a score) in one forward pass over the prompt, and returns the choice
and its probabilities.

**What you get** (measured on a B50 with the Vulkan backend):

| | |
|---|---|
| One question (yes/no, short message) | ~330 ms (p50 over 10 runs) |
| Two questions (choice + yes/no, 253 input tokens) | ~670 ms |
| Model load | ~5 s, on start-up |
| VRAM | 4.2 GiB with the 16,384-token context |
| CPU while serving | ~0% idle |

Each question is its own pass over the whole prompt (Qwen3.5's recurrent layers can't reuse a
shared prefix), so time grows with the number of questions times the length of the state.

## Why a custom image

Ollaya publishes Linux images for the CPU and for NVIDIA (CUDA) only. Its Vulkan support, which
covers Intel GPUs, ships only in the Windows build. But the runner itself is the same on every
platform: at start it loads every llama.cpp backend library it finds next to the CPU ones, and
`OLLAYA_DEVICE=vulkan` picks the first Vulkan GPU.

So `Dockerfile.ollaya` starts from the official CPU image and adds:

- `libggml-vulkan.so`, from the Linux Vulkan archive of the same llama.cpp build that Ollaya pins
  (b11146 for Ollaya 0.18.0), checked against the sha256 GitHub publishes for it. Ollaya's own
  CUDA 12 image combines archives of one build the same way.
- Mesa's Vulkan driver for Intel GPUs (ANV, from Debian 13), which supports Battlemage.

Ollaya has checked that its jevk5 answers match stock llama.cpp on an Intel Arc GPU through Vulkan
(the Arc 140T, on Windows: 593 of 593 decisions). It has not been checked on Linux or on the B50.

## Prerequisites

- **GPU:** Intel Arc Pro B50. Other Arc GPUs that Mesa's ANV driver supports should work too, but
  are untested here.
- **Host:** Linux with a kernel whose `xe` driver supports Battlemage. Tested on Ubuntu with
  Linux 7.0. No GPU drivers or Vulkan packages are needed on the host; they're in the image.
- **Docker** with Compose v2.24 or newer (for `env_file` with `required`).
- **Disk:** ~4.5 GB for the model (in a Docker volume) and ~0.5 GB for the image.

## Quick start

```sh
git clone https://github.com/mwpastore/arc-pro-smol.git
cd arc-pro-smol

# Check the B50's device nodes and their groups. With an iGPU or a second GPU it may be
# card1 / renderD129; if so, set GPU_CARD and GPU_RENDER in .env. The container user needs the
# nodes' group IDs: set GPU_RENDER_GID and GPU_VIDEO_GID in .env if they differ from 109 / 44.
ls -l /dev/dri/by-path/
stat -c '%n %g' /dev/dri/renderD128 /dev/dri/card0

# Create an API key. Ollaya binds 0.0.0.0 in the container, and without a key anyone who can
# reach the port can pull and delete models. Compose won't start without this file.
(umask 077; printf 'OLLAYA_API_KEY=%s\n' "$(openssl rand -hex 24)" > ollaya.env)

# Build the image and start the server. ollaya-warm then downloads jevk5 (~4.5 GB, from the
# author's Hugging Face repo) the first time, and loads it.
docker compose up -d --build
docker compose logs ollaya | grep 'loaded model'
# ... loaded model model=jevk5:latest device=vulkan:0 precision=Q8_0 engine=llama load_ms=4833

# Try it.
. ./ollaya.env
curl -s localhost:11435/v1/systemone \
  -H "Authorization: Bearer $OLLAYA_API_KEY" \
  -H 'Content-Type: application/json' -d '{
  "model": "jevk5",
  "state": {"subject": "Invoice", "message": "Can I get an invoice for last month?"},
  "questions": {
    "intent": {
      "type": "choice",
      "instructions": "What does the customer want?",
      "criteria": {
        "invoice": "Needs an invoice or receipt",
        "refund": "Wants money back",
        "other": "Anything else"
      }
    },
    "billing": {"type": "noul", "instructions": "Is this message about billing?"}
  }
}' | jq .answers
# {
#   "intent": {"type": "choice", "choice": "invoice", "confidence": 0.9913,
#              "probabilities": {"invoice": 0.9942, "refund": 0.0028, "other": 0.003}},
#   "billing": {"type": "noul", "noul": 0.8732}
# }
```

Point System One clients at `http://<host>:11435` with model `jevk5` and the key from
`ollaya.env` as the bearer token (the TypeSafe SDK sends `TYPESAFE_API_KEY` this way). 11435 is
Ollaya's default port. Requests without the key get HTTP 401. There's no TLS, so don't expose the
port beyond your LAN.

## Layout

| Path | What |
|---|---|
| `docker-compose.yaml` | `ollaya` (the server) and `ollaya-warm` (one-shot: pulls and loads the model at `up`). |
| `Dockerfile.ollaya` | The official Ollaya CPU image plus llama.cpp's Vulkan backend and Mesa's Intel Vulkan driver. |
| `.env` | The GPU's device nodes and their group IDs. |
| `ollaya.env` | `OLLAYA_API_KEY`. Not in git; you create it (see Quick start). |
| `bench/` | `jevk5.py`, a latency benchmark that compares two Ollaya servers, and results for the B50 vs an RTX 4060 Ti. See [bench/README.md](bench/README.md). |
| `renovate.json` | Renovate config: new Ollaya releases, with a reminder to bump the matching llama.cpp build. |

## Settings

All settings are environment variables on the `ollaya` service in `docker-compose.yaml`. Apply
changes with `docker compose up -d`.

- **`OLLAYA_DEVICE=vulkan`**: run GGUF models on the first Vulkan GPU. If the GPU runner fails to
  load, Ollaya falls back to the CPU and logs why, so check the `loaded model` log line for
  `device=vulkan:0`.
- **`OLLAYA_KEEP_ALIVE=-1`** and **`OLLAYA_MAX_LOADED_MODELS=1`**: keep one model loaded for good.
- **`OLLAYA_MODEL`** (in `.env` or your shell): the model `ollaya-warm` pulls and loads. Default
  `jevk5`.

Ollaya 0.18.0 has no preload setting (`OLLAYA_PRELOAD` is on Ollaya's main branch but not in a
release yet), so `ollaya-warm` sends a throwaway request to load the model at start-up. Without it,
the first real request waits ~5 s for the load.

To check what the container sees:

```sh
docker compose exec ollaya ollaya llama-devices   # Vulkan0 should be the B50
docker compose exec ollaya vulkaninfo --summary
```

## Updating Ollaya

The Vulkan backend must come from the same llama.cpp build that Ollaya pins. When Renovate opens a
PR for a new Ollaya release, take `LLAMA_CPP_BUILD` from `scripts/llama-cpp.sh` at the new Ollaya
tag, and `VULKAN_SHA256` from that llama.cpp release's `llama-<build>-bin-ubuntu-vulkan-x64.tar.gz`
asset, and update both in `Dockerfile.ollaya`. Then rebuild and check the device and latency as
above.

## Credits

[Ollaya](https://github.com/ollaya-dev/ollaya) is Apache 2.0.
[JevK5](https://huggingface.co/alibiserikbay/JevK5-GGUF) is by alibiserikbay, fine-tuned from
Qwen3.5-4B, under Apache 2.0; see the author's NOTICE in
[allebee/jevk5](https://github.com/allebee/jevk5), which includes a note on training data written
by an OpenAI model. [llama.cpp](https://github.com/ggml-org/llama.cpp) is MIT. This repo only wires
them together.

## License

This repo's own files are under the [MIT License](LICENSE).
