# Benchmarks

## `jevk5.py`: decision latency on an Ollaya server

Sends a fixed set of `/v1/systemone` requests to an Ollaya server, records wall-clock latency
and the answers, and compares two runs, for example two machines. The requests are built in the
script, so every machine sends exactly the same bytes. Standard library only.

```sh
# On each server's own host, against localhost, so the network stays out of the numbers.
. ./ollaya.env   # OLLAYA_API_KEY
python3 bench/jevk5.py run --label <name> --out bench/results/<name>.json

python3 bench/jevk5.py compare bench/results/A.json bench/results/B.json
```

A full run (3 warm-up + 20 timed requests per case, then 1, 2 and 4 concurrent clients) takes
about 2 minutes on an RTX 4060 Ti and about 5 on the Arc Pro B50 with SYCL.

| Case | Questions | Input tokens | What it stands for |
|---|---|---|---|
| `q1-short` | 1 | 172 | A typical JevBench request (125–4,033 tokens, median 209) |
| `q3-short`, `q5-short` | 3, 5 | 595, 1,048 | Several questions about one short message |
| `q1-2k`, `q1-4k` | 1 | 2,023, 3,873 | JevBench's long tail |
| `q3-2k`, `q1-8k` | 3, 1 | 6,148, 7,573 | Stress cases, beyond anything in JevBench |

Ollaya runs a full pass over the state for each question, with no shared prefix, so input tokens
and time grow linearly with the number of questions.

`compare` reports, per case:

- **same:** whether both runs made the same decisions. `tie` means a yes/no answer fell on
  opposite sides of 0.5 but within 0.05 of it on both, so it was a coin flip either way.
- **max|dp|:** the largest difference in any answer probability.
- **stable:** whether all 20 timed requests in that run returned identical answers.

## Results: Arc Pro B50, every setup tried, vs RTX 4060 Ti (2026-12-07)

Same model file (`jevk5:latest`, digest `58b5d651…`), same script. The B50 is on firmware
FWDATA 203.37, where it holds ~2,050 MHz at its 70 W power limit. The RTX 4060 Ti 16 GB runs the
official Ollaya 0.18.0 `-cuda` image, with another service's idle 1.2 GB vision encoder on the
same card.

p50 latency in ms, and throughput:

| Setup (file in `results/`) | q1-short | q3-short | q5-short | q1-2k | q1-4k | q3-2k | q1-8k | req/s |
|---|---|---|---|---|---|---|---|---|
| Stock 0.18.0, Vulkan, Debian Mesa 25.0 (`iapetus-b50-vulkan`) | 358 | 1,109 | 2,152 | 3,220 | 6,856 | 10,045 | 14,923 | 2.7 |
| Fork, Vulkan, Debian Mesa 25.0 (`…-vulkan-llama1.1.1`) | 349 | 1,089 | 2,127 | 3,119 | 6,442 | 9,594 | 13,285 | 2.8 |
| Stock, Vulkan, Debian backports Mesa 26.1 (`…-vulkan-stock-mesa26`) | 185 | 594 | 1,075 | 1,690 | 3,755 | 5,291 | 8,999 | 5.3 |
| Fork, Vulkan, Mesa 26.1 (`…-vulkan-llama1.1.1-mesa26`) | 177 | 564 | 1,024 | 1,433 | 2,938 | 4,432 | 6,158 | 5.5 |
| **Stock, Vulkan, Ubuntu 26.04 Mesa 26.2** (`…-vulkan-ubuntu`) | 167 | 535 | 976 | 1,584 | 3,530 | 4,977 | 8,518 | 5.8 |
| Fork, Vulkan, Ubuntu Mesa 26.2 (`…-vulkan-llama1.1.1-ubuntu`) | 165 | 525 | 955 | 1,387 | 2,836 | 4,272 | 5,954 | 6.0 |
| **Fork, SYCL, omix 0.5.0** (`iapetus-b50-sycl-llama1.1.1`) | **141** | **450** | **767** | **984** | **1,916** | **2,919** | **3,679** | **7.3** |
| RTX 4060 Ti, CUDA (`yoshi-rtx4060ti`) | 50 | 166 | 289 | 468 | 905 | 1,459 | 1,816 | 20 |

The two setups in bold are this repo's Vulkan (`docker-compose.vulkan.yaml`) and SYCL (the
default) configurations. "Fork" is Ollaya 0.18.0 moved to llama.cpp v1.1.1 (build b12977); stock
pins b11146.

- **Answers:** every setup makes the same decisions as the 4060 Ti on every case. `q1-8k` is a
  `tie` (a yes/no answer within 0.05 of 0.5 on both). Probabilities differ by at most 0.032.
- **Repeatability:** every request returns identical answers 20 times out of 20 on every setup,
  SYCL included with `GGML_SYCL_ENABLE_DNN=0` (see below).
- **p90** is within 1% of p50 everywhere.
- **Concurrency:** Ollaya answers one request at a time, so 2 or 4 clients never raise throughput.

### Where the B50's time goes

Prompt reading (prefill) is the whole cost: jevk5 never generates text. `llama-bench` on the same
file and card (`-ngl 99 -n 0 -r 5`), in tokens per second:

| llama.cpp build, backend, driver | 172 tokens | 512 | 2,048 | 4,096 |
|---|---|---|---|---|
| b11146 (Ollaya 0.18.0's pin), Vulkan, Debian 13 Mesa 25.0.7 | 490 | 689 | 645 | 587 |
| b11146, Vulkan, Debian backports Mesa 26.1.6 | 949 | 1,385 | 1,226 | 1,050 |
| b12977 (v1.1.1), Vulkan, Mesa 25.0.7 | 491 | 681 | 658 | 627 |
| b12977, Vulkan, Mesa 26.1.6 | 995 | 1,496 | 1,444 | 1,367 |
| b12977, Vulkan, Ubuntu 26.04 Mesa 26.2.4 | 1,068 | 1,547 | 1,487 | 1,414 |
| b12977, SYCL release build, omix 0.5.0 (oneAPI 2026.2) | 1,243 | 2,136 | 2,144 | 2,132 |
| b12977, SYCL built from source for `bmg-g21` | 1,240 | 2,134 | 2,144 | 2,130 |

- **Mesa is the big step.** The same binary reads prompts about twice as fast with Mesa 26 as with
  Debian 13's Mesa 25.0. That, not Ollaya or its llama.cpp pin, was most of the B50's slowness at
  first. Ollaya's runner adds almost nothing: b11146 at 490 tok/s matches Ollaya's 358 ms for 172
  tokens (481 tok/s).
- **Newer llama.cpp** helps long prompts on Vulkan (+30% at 4,096 tokens), little at 172.
- **SYCL** is 16% faster than the best Vulkan at 172 tokens and 51% at 4,096, and doesn't slow
  down as prompts grow. Building it from source with kernels compiled ahead of time for the B50
  gains nothing over ggml-org's release build, so the image uses the release build.

### SYCL settings

- **`KMP_BLOCKTIME=0`.** By default Intel OpenMP's idle worker threads spin: `llama-bench` used
  ~1,040% CPU (10 cores) while the GPU did the work. With this, 100% (the thread feeding the GPU),
  at the same speed. Fewer threads alone (`-t 4`) still used 290%.
- **`GGML_SYCL_ENABLE_DNN=0`.** With oneDNN and oneMKL doing matrix multiplies, the same short
  request returned slightly different probabilities from run to run (`q1-short`: 14 distinct
  values in 30, 0.7054 to 0.7068; cases of 2,000 tokens or more were stable). With this, identical
  every time, for 1–3% more latency. `GGML_SYCL_ENABLE_XMX_ESIMD=0` and
  `GGML_SYCL_ENABLE_FUSION=0` didn't help.

When running `llama-bench` in a container as a non-root user, add the GPU device nodes' groups
(`--group-add 109 --group-add 44` here). Without them llama.cpp prints
`ggml_vulkan: No devices found` and quietly runs on the CPU, still labelled `Vulkan` in the
table.
