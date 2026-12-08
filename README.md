# JevK5 on an Intel Arc Pro B50, with Ollaya

A Docker Compose setup for running [JevK5](https://huggingface.co/alibiserikbay/JevK5-GGUF), a
4B decision model, on a single Intel Arc Pro B50 (16 GB) with
[Ollaya](https://github.com/ollaya-dev/ollaya). Ollaya serves TypeSafe's System One API
(`POST /v1/systemone`), so the official TypeSafe SDK and other System One clients work against it
unchanged, as a local stand-in for the hosted Jev model.

A decision model doesn't generate text. For each question it reads the probability of every
option (or of yes/no, or of a score) in one forward pass over the prompt, and returns the choice
and its probabilities.

**What you get** (measured on a B50 with the SYCL backend, `bench/jevk5.py`):

| | |
|---|---|
| One question (yes/no, 172-token message) | 141 ms (p50) |
| Three questions about the same message | 450 ms |
| One question about a 2,000-token message | 984 ms |
| Throughput | 7.3 requests/s (one at a time; concurrency doesn't add any) |
| Model load | ~10 s, on start-up |
| VRAM | 4.2 GiB with the 16,384-token context |
| CPU | one core while answering, ~0% idle |

Each question is its own pass over the whole prompt (Qwen3.5's recurrent layers can't reuse a
shared prefix), so time grows with the number of questions times the length of the state. The
answers match the same model on an RTX 4060 Ti through CUDA, and repeat exactly from one request
to the next. See [bench/README.md](bench/README.md) for the full comparison.

## Two ways to run it

**SYCL (the default):** Ollaya built from a local fork, on Intel's oneAPI runtime. Fastest: 2.5× to
4× faster than stock Ollaya was on this card, and 15–38% faster than Vulkan. It needs the fork
and a 6.8 GB image.

**Vulkan (`docker-compose.vulkan.yaml`):** stock Ollaya 0.18.0, as released, plus llama.cpp's
Vulkan backend. Simpler, a 0.8 GB image, and Renovate keeps it current. 167 ms for one short
question, 8.5 s at 7,500 tokens (SYCL: 3.7 s).

### Why the fork

Ollaya publishes Linux images for the CPU and for NVIDIA (CUDA) only, and only accepts the one
llama.cpp build it pins (b11146 for 0.18.0). The fork,
[mwpastore/ollaya](https://github.com/mwpastore/ollaya/tree/llama-v1.1.1) (branch `llama-v1.1.1`,
a submodule at `./ollaya`), changes three things:

- It moves the pin to llama.cpp's latest stable release, v1.1.1 (build b12977): the new library
  names and the one changed struct (`llama_context_params`).
- It adds `OLLAYA_DEVICE=sycl`, for llama.cpp's SYCL backend.
- It stages ggml-org's own b12977 SYCL release libraries, pinned by sha256 like every other
  llama.cpp download in Ollaya.

Compose builds the fork's image first (the build-only `ollaya-fork` service), then
`Dockerfile.ollaya-sycl` puts the fork's files on `intel/omix:0.5.0-runtime-ubuntu26.04`
(oneAPI 2026.2, Level Zero and Intel's compute runtime), adds oneDNN, and reproduces Ollaya's own
image setup (user, volume, healthcheck). It sets two llama.cpp switches:

- `KMP_BLOCKTIME=0`: Intel OpenMP's idle threads otherwise spin, using ~10 CPU cores while the
  GPU does the work.
- `GGML_SYCL_ENABLE_DNN=0`: with oneDNN doing the matrix multiplies, repeating a request could
  change its probabilities in the fourth decimal. Without it, answers repeat exactly, for ~1–3%
  more latency.

### Why Ubuntu, for Vulkan

`Dockerfile.ollaya` puts stock Ollaya's files on Ubuntu 26.04 rather than Ollaya's Debian base,
for Ubuntu's Mesa 26.2. Debian 13's Mesa 25.0 runs jevk5 on the B50 at less than half the speed:
that, not Ollaya, was most of why the B50 first looked so slow. It adds `libggml-vulkan.so` from
the Linux Vulkan archive of the llama.cpp build Ollaya pins, checked against GitHub's sha256.

Ollaya has checked that its jevk5 answers match stock llama.cpp on an Intel Arc GPU through Vulkan
(the Arc 140T, on Windows: 593 of 593 decisions). It hasn't checked Linux, the B50 or SYCL; this
repo's benchmark compares decisions against CUDA instead.

## Prerequisites

- **GPU:** Intel Arc Pro B50. Other Battlemage cards should work too, but are untested here.
- **Host:** Linux with a kernel whose `xe` driver supports Battlemage. Tested on Ubuntu with
  Linux 7.0. No GPU drivers, oneAPI, Vulkan or Rust packages are needed on the host; they're in the
  images.
- **Docker** with Compose v2.24 or newer (for `env_file` with `required`).
- **Disk:** ~4.5 GB for the model (in a Docker volume), plus 6.8 GB for the SYCL image (0.8 GB
  for Vulkan). Building the fork also caches a few GB of Rust build output.

## Quick start

```sh
git clone --recurse-submodules https://github.com/mwpastore/arc-pro-smol.git
cd arc-pro-smol

# Check the B50's device nodes and their groups. With an iGPU or a second GPU it may be
# card1 / renderD129; if so, set GPU_CARD and GPU_RENDER in .env. The container user needs the
# nodes' group IDs: set GPU_RENDER_GID and GPU_VIDEO_GID in .env if they differ from 109 / 44.
ls -l /dev/dri/by-path/
stat -c '%n %g' /dev/dri/renderD128 /dev/dri/card0

# Create an API key. Ollaya binds 0.0.0.0 in the container, and without a key anyone who can
# reach the port can pull and delete models. Compose won't start without this file.
(umask 077; printf 'OLLAYA_API_KEY=%s\n' "$(openssl rand -hex 24)" > ollaya.env)
# One key for the embeddings and reranking servers: the front (retrieval-front) serves both,
# so clients use a single credential for both endpoints (see "Embeddings and reranking next to
# Ollaya" below).
(umask 077; k="$(openssl rand -hex 24)"; printf 'LLAMA_API_KEY=%s\n' "$k" > embeddings.env; printf 'LLAMA_API_KEY=%s\n' "$k" > reranker.env)
# And one for the vision/extraction server (Qwen3-VL).
(umask 077; printf 'LLAMA_API_KEY=%s\n' "$(openssl rand -hex 24)" > vision.env)
# And one for the extraction adapter's own key.
(umask 077; printf 'EXTRACT_API_KEY=%s\n' "$(openssl rand -hex 24)" > extract.env)

# Build the images and start the server (and the embeddings server): the fork's Rust build takes a few minutes the first
# time. ollaya-warm then downloads jevk5 (~4.5 GB, from the author's Hugging Face repo) the first
# time, and loads it.
docker compose up -d --build
# Or, for stock Ollaya on Vulkan (no fork build), run:
#   docker compose -f docker-compose.yaml -f docker-compose.vulkan.yaml up -d --build
docker compose logs ollaya | grep 'loaded model'
# ... loaded model model=jevk5:latest device=sycl:0 precision=Q8_0 engine=llama threads=4 load_ms=9710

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

## Embeddings and reranking next to Ollaya

Ollaya serves decision models only and 404s `/api/embed`, so the `embeddings` and `reranker`
services run llama.cpp's own server beside them: ggml-org's Intel (SYCL) release image, pinned to
llama.cpp v1.1.1 (the same release the Ollaya fork uses), all three models sharing the B50.
on the same B50. It serves
[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) (Q8_0, ~0.6 GB,
downloaded from Hugging Face on first start into the `embeddings_cache` volume) as the
OpenAI-compatible `/v1/embeddings` on port 11436:

```sh
. ./embeddings.env
curl -s localhost:11436/v1/embeddings \
  -H "Authorization: Bearer $LLAMA_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"input": ["The quick brown fox", "Hello world"]}' | jq '.data[0].embedding | length'
# 1024
```

Vectors are 1024-dimensional and normalized; the model truncates (Matryoshka) down to 32
dimensions and supports a 32,768-token context, though the service runs `--ctx-size 8192`. As with
Ollaya, requests without the key from `embeddings.env` get HTTP 401. To serve a different model,
change the `--hf-repo` argument; models whose metadata doesn't name a pooling type need `--pooling`
as well (Qwen3-Embedding is mean-pooled, and the flag is already set).

The `reranker` service serves [Qwen3-Reranker-0.6B](https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF)
on port 11437, the Cohere-style `/v1/rerank`, for reordering embedding search results:

```sh
. ./reranker.env
curl -s localhost:11437/v1/rerank \
  -H "Authorization: Bearer $LLAMA_API_KEY" \
  -H 'Content-Type: application/json' -d '{
  "query": "Which planet has rings?",
  "documents": ["Saturn has an extensive ring system.", "Mars has two small moons."]
}' | jq '.results[]'
# {"index": 0, "relevance_score": 0.9462}
# {"index": 1, "relevance_score": 0.0026}
```

Use ggml-org's own conversion: most community Qwen3-Reranker GGUFs are missing the reranker
tensors and return garbage scores (llama.cpp #16407). Requests without the key from `reranker.env`
get HTTP 401. No TLS either, same advice as Ollaya.

### One endpoint for both

`retrieval-front` (nginx, port 11438) routes `/v1/embeddings` to the embeddings service and
`/v1/rerank` to the reranker (see `nginx.conf`), and both `embeddings.env` and `reranker.env`
hold the same key — so a client that only lets you name one endpoint and one credential
(Open WebUI's retrieval settings) can point at `http://<host>:11438` with either model:

```sh
. ./reranker.env   # one key for both
# embeddings and rerank both work here:
curl -s localhost:11438/v1/models | jq -r '.data[].id'
# qwen3-embedding-0.6b
# qwen3-reranker-0.6b
```

The direct ports (11436, 11437) stay as they are; the front is purely additive. `/v1/models`
through the front is a static list (see `nginx.conf`) — update it if you swap a model.

### Document extraction for Open WebUI

The `extract` service (port 11440, `extract.py`) implements Open WebUI's
[External Document Extraction](https://docs.openwebui.com/features/chat-conversations/rag/document-extraction/external)
contract: `PUT /process` with raw file bytes in, `{page_content, metadata}` (or a list) out. It
sends images to the vision service for OCR, and rasterizes PDFs (`pdftoppm`, 150 dpi) one page at
a time, returning one retrievable Document per page. In Open WebUI (on any box that can reach
port 11440): Settings → Documents → Content Extraction Engine = **External**, Document Loader URL
`http://<this-host>:11440`, API key from `extract.env`. Supported uploads: images and PDFs
(other types get 415; Open WebUI's built-in loaders handle those if you route them elsewhere).

```sh
. ./extract.env
curl -s -X PUT http://localhost:11440/process \
  -H "Authorization: Bearer $EXTRACT_API_KEY" \
  -H 'Content-Type: image/jpeg' -H 'X-Filename: receipt.jpg' \
  --data-binary @receipt.jpg | jq -r .page_content
```

Extraction speed is bounded by the vision service: ~2–3 minutes per image or PDF page at Q8_0 on
the B50, so a 14-page paper takes ~12 minutes; receipts (less text) are quicker. `temperature: 0`
keeps results repeatable.

### Vision and extraction: Qwen3-VL

The `vision` service (port 11439) runs [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF)
(Q8_0, the official Qwen GGUF, plus its mmproj projector, fetched at start-up) for OCR and
structured extraction from images — receipts, documents, worksheets — through the ordinary
`/v1/chat/completions` image input:

```sh
. ./vision.env
curl -s localhost:11439/v1/chat/completions \
  -H "Authorization: Bearer $LLAMA_API_KEY" -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Extract from this receipt as JSON: merchant, date, total, items."},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"...}}
  ]}],
  "temperature": 0
}' | jq -r '.choices[0].message.content'
```

Verified on the B50: it reads photos of documents and answers extraction prompts with correct
JSON (title, publisher, date, sections of a research report). Send images as base64 data URLs in
the `image_url` field; `temperature: 0` keeps extraction repeatable. With jevk5, the embeddings
and the reranker loaded, the four models use ~13 of the B50's 16 GiB.

## Layout

| Path | What |
|---|---|
| `docker-compose.yaml` | `ollaya` (the server, SYCL), `ollaya-warm` (one-shot: pulls and loads the model at `up`), `embeddings` and `reranker` (llama.cpp's server with Qwen3-Embedding and Qwen3-Reranker, SYCL), `vision` (Qwen3-VL for OCR/extraction), `retrieval-front` (nginx: one URL for both retrieval endpoints) and `ollaya-fork` (build-only: the fork's image). |
| `docker-compose.vulkan.yaml` | Override for stock Ollaya on Vulkan instead. |
| `ollaya/` | Submodule: the Ollaya fork (llama.cpp v1.1.1, `sycl` device), with its `Dockerfile.fork`. |
| `Dockerfile.ollaya-sycl` | The forked Ollaya on Intel's omix (oneAPI) runtime, with oneDNN. |
| `Dockerfile.ollaya` | Stock Ollaya on Ubuntu 26.04, plus llama.cpp's Vulkan backend and Mesa's Intel Vulkan driver. |
| `.env` | The GPU's device nodes and their group IDs. |
| `ollaya.env` | `OLLAYA_API_KEY`. Not in git; you create it (see Quick start). |
| `embeddings.env` | `LLAMA_API_KEY` for the embeddings server. Not in git; you create it (see Quick start). Same value as `reranker.env`. |
| `reranker.env` | `LLAMA_API_KEY` for the reranking server. Not in git; you create it (see Quick start). Same value as `embeddings.env`. |
| `vision.env` | `LLAMA_API_KEY` for the vision server. Not in git; you create it (see Quick start). |
| `extract.env` | `EXTRACT_API_KEY` for the extraction adapter. Not in git; you create it (see Quick start). |
| `extract.py`, `Dockerfile.extract` | The Open WebUI external document-extraction adapter (images + PDFs → the vision service). |
| `nginx.conf` | The `retrieval-front` routes: `/v1/embeddings` → embeddings, `/v1/rerank` → reranker, static `/v1/models`. |
| `bench/` | `jevk5.py`, a latency benchmark that compares two Ollaya servers, and results for every setup tried on the B50 and for an RTX 4060 Ti. See [bench/README.md](bench/README.md). |
| `renovate.json` | Renovate config: new Ollaya and omix releases, new fork commits, and the pinned llama.cpp server image, with what to check before merging. |

## Settings

All settings are environment variables on the `ollaya` service in `docker-compose.yaml`. Apply
changes with `docker compose up -d`.

- **`OLLAYA_DEVICE=sycl`** (`vulkan` with the override): run GGUF models on the first GPU of that
  backend. Check the `loaded model` log line for `device=sycl:0` (or `vulkan:0`).
- **`OLLAYA_THREADS=4`**: CPU threads per model. The CPU only does small ops, so more threads
  don't help.
- **`OLLAYA_KEEP_ALIVE=-1`** and **`OLLAYA_MAX_LOADED_MODELS=1`**: keep one model loaded for good.
- **`OLLAYA_MODEL`** (in `.env` or your shell): the model `ollaya-warm` pulls and loads. Default
  `jevk5`.

Ollaya 0.18.0 has no preload setting (`OLLAYA_PRELOAD` is on Ollaya's main branch but not in a
release yet), so `ollaya-warm` sends a throwaway request to load the model at start-up. Without it,
the first real request waits ~10 s for the load.

To check what the container sees:

```sh
# SYCL0 should be the B50. `exec` skips the image's entrypoint, so load oneAPI's environment
# first; without it SYCL finds the card through OpenCL instead of Level Zero.
docker compose exec ollaya bash -c '. /opt/intel/oneapi/setvars.sh >/dev/null; ollaya llama-devices'
# With the Vulkan override (Vulkan0 should be the B50):
docker compose exec ollaya ollaya llama-devices
```

## Updating

- **Ollaya:** Renovate opens a PR for each release, which bumps the Vulkan setup; the PR lists
  what to check. For the SYCL setup, rebase the fork's commits onto the new release. Once Ollaya
  pins llama.cpp v1.1.1 or newer, only the `sycl` device and the SYCL library staging remain.
- **The fork:** push to its `llama-v1.1.1` branch, then `git submodule update --remote ollaya` here
  and commit the new pointer (or merge Renovate's PR for it). `docker compose up -d --build`
  rebuilds.
- **omix:** Renovate opens a PR. ggml-org's SYCL libraries are built against a particular oneAPI,
  so check that they still load (the PR lists how).

## Credits

[Ollaya](https://github.com/ollaya-dev/ollaya) is Apache 2.0.
[JevK5](https://huggingface.co/alibiserikbay/JevK5-GGUF) is by alibiserikbay, fine-tuned from
Qwen3.5-4B, under Apache 2.0; see the author's NOTICE in
[allebee/jevk5](https://github.com/allebee/jevk5), which includes a note on training data written
by an OpenAI model. [llama.cpp](https://github.com/ggml-org/llama.cpp) is MIT. Intel's
[omix](https://github.com/intel/containers) image is MIT, with oneAPI under Intel's licenses. This
repo only wires them together.

## License

This repo's own files are under the [MIT License](LICENSE).
