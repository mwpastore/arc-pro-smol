# Benchmarks

Scripts for measuring the `bonsai` service (Prism llama.cpp fork on an Intel
Arc Pro B50) and comparing it with upstream llama.cpp.

| Script | What it measures |
|---|---|
| `latency.py [URL]` | The target workload: shared system prompt + tools, short answers (shell commands, tool calls). Reports median wall time, decode tok/s and draft acceptance. `REPS`, `QUIET=1`, `TEMP` env vars. |
| `context.py [URL]` | Prefill / decode tok/s at growing context lengths (`TARGETS=64,2048,...`), prompt cache off. |
| `concurrency.py [URL]` | Throughput and latency at N concurrent requests (`LEVELS=1,2,4`): the `latency.py` tasks and sustained 256-token generations. Uses only the OpenAI endpoints, so it also runs against other servers (`MODEL=name`). |
| `regress.sh capture\|compare\|llama-bench` | Before/after regression checks for image updates: snapshot the running server, compare two snapshots, and run an alternating `llama-bench` A/B of `bonsai-arc:latest` vs `:prev`. Runbook: [.claude/skills/update-and-regress/SKILL.md](../.claude/skills/update-and-regress/SKILL.md). |
| `vision.py [URL]` | Vision smoke test: a solid-red PNG should come back as "Red". |
| `ab-upstream.sh [kv-type ...]` | A/B of production vs upstream `ghcr.io/ggml-org/llama.cpp:server-intel` (one run per KV type, default `q4_0 f16`) and vs the fork with a q4_0 KV cache + XMX decode attention. Stops production while it runs and restarts it on exit. `UPSTREAM=0` / `FORK_Q4=0` skip variants. Logs in `bench/out/`. |

All variants use the same server flags (MTP draft 3 / p-min 0.1, reasoning
off, 64k context, 4 threads). Numbers vary ±10–20% from run to run; compare
within one run, and look at the per-request lines, not just the medians.

## Why upstream needs a different GGUF

The fork's `PQ2_0` and `PTQ1_0` are Prism-private GGML types (ids 142 and 143).
Upstream rejects them (`tensor 'output.weight' has invalid ggml type 142`).
The HF repo also ships `*-Q2_0-mtp.gguf` (upstream type 42), which is what
`ab-upstream.sh` gives upstream; it is downloaded on first run (~7.5 GB).

Upstream support request: https://github.com/ggml-org/llama.cpp/issues/29058
("Support Prism PQ2_0 (GGML type 142) and PTQ1_0 (type 143)"). Re-run
`ab-upstream.sh` once that lands, or when upstream's SYCL Q2_0 path improves.

## Results (2026-11-27, upstream `ed2153e`, fork `prism-b12232-f702476`)

These runs used a 32k context; production has run at 64k since (see
[Context size](#context-size)).

Small tasks (`latency.py`, warm prompt cache):

| Variant | Median wall | Decode | Accept |
|---|---|---|---|
| Fork + PTQ1_0-mtp, q4_0 KV | 780–890 ms | 41–48 tok/s | 56–68% |
| Fork + PTQ1_0-mtp, f16 KV (production since 2026-11-27) | 690–810 ms | 48–53 tok/s | 59–69% |
| Upstream + Q2_0-mtp, q4_0 KV | ~2170–2400 ms | 17–20 tok/s | 61–69% |
| Upstream + Q2_0-mtp, f16 KV | ~2220–2400 ms | 15–17 tok/s | 61–67% |

Context sweep (`context.py`, prefill / decode tok/s):

| Variant | ~2k | ~8k | ~16k |
|---|---|---|---|
| Fork, q4_0 KV | 410–650 / 32–41 | 350–690 / 30–41 | 345–675 / 32–56 |
| Fork, f16 KV | 572 / 45 | 517 / 34 | 430 / 24 |
| Upstream, q4_0 KV | 156 / 13 | 148 / 13 | 165 / 12 |
| Upstream, f16 KV | 148 / 11 | 167 / 11 | 163 / 9 |

Takeaways:

- Upstream is ~3x slower on every measure, mainly because it has no fast
  ternary kernels on SYCL. Reading a ~25-token prompt takes ~1.1 s on upstream
  vs ~0.35 s on the fork. MTP acceptance is the same, and so are the answers.
- On the fork, f16 KV is ~10–15% faster than q4_0 KV for short prompts.
  q4_0 + XMX decode attention only pulls ahead at long context (~16k+).
  Prism's SYCL preset (`presets/llama.cpp/mtp-sycl.json` in the HF repo) also
  uses f16 KV. Production switched to f16 KV based on this.

## Context size

Measured 2026-11-27 (fork + PTQ1_0-mtp, f16 KV, 4 slots sharing one KV cache) on the
Arc Pro B50 (16,303 MiB). VRAM is from `drm-total-vram0` in the server's
`/proc/<pid>/fdinfo`; free memory from `llama-server --list-devices`.

| `BONSAI_CTX` | llama-server VRAM | Device free | Small tasks (`latency.py`) |
|---|---|---|---|
| 32768 | 12.4 GiB | 3,539 MiB | ~730 ms, 52 tok/s |
| 65536 | 14.6 GiB | 1,465 MiB idle, 1,316 MiB after a 57k prompt | 747–801 ms, 51 tok/s |

- f16 KV costs ~68 KiB/token (16 full-attention layers + the MTP layer,
  4 KV heads × 256 dims), so each extra 32k tokens is ~2.1 GiB, matching the
  measured +2.2 GiB.
- Short-task latency doesn't change with the larger cache.
- A 57,277-token prompt (`TARGETS=60000 context.py`, measured with one unified
  cache before the slots were split) runs fine at 504 tok/s
  prefill and 14.8 tok/s decode; with f16 KV, decode at that length is slow.
- ~1.3 GiB is left at 64k, so going much past 80k needs q4_0 KV (~3.5x more tokens
  per GiB, but slower on short prompts) or dropping the vision projector
  (~0.6 GiB).

### 81920 (2026-12-02)

Four split slots of 20,480 tokens each. Free device memory from
`llama-server --list-devices`:

| Step | Result | Device free after |
|---|---|---|
| Fresh boot | healthy | 565 MiB |
| `latency.py` | 803 ms median, 49.2 tok/s | 301 MiB |
| `vision.py` | correct | 288 MiB |
| One 18,616-token prompt (`TARGETS=19500 context.py`) | 712 tok/s prefill, 33.3 tok/s decode | 286 MiB |
| `LEVELS=4 concurrency.py` | 1.37 req/s short tasks, 94.4 tok/s sustained | 194 MiB |
| All four slots full (4 × 19,106-token prompt + 256 generated), two rounds | no errors, nothing truncated | 193 MiB throughout |

- Free memory settles at ~0.2 GiB and held there with every slot full, so
  81920 is about the limit for f16 KV with the vision projector on the GPU.
- Large images take more: after 1080p and larger images (~1,040 tokens each
  at the default `--image-max-tokens 1024`), free memory fell to 55 MiB and
  stayed there through 4 concurrent images. Nothing failed, but that margin
  is why production runs at 73728.
- Short-task latency and 4-concurrent throughput match 65536 within noise.
- Four full slots at once are slow: the two rounds took 176 s and 244 s
  (313–435 tok/s of prompt across the slots, against 712 tok/s for one slot
  alone). The same fill at 73728 took 233 s with 0.6 GiB free, so tight
  memory is not the cause.

### 73728 (production since 2026-12-02)

Four split slots of 18,432 tokens each, `--image-max-tokens 1024`, vision
projector on the GPU.

| Step | Result | Device free after |
|---|---|---|
| Fresh boot | healthy | 1,111 MiB |
| `latency.py` | 740 ms median, 49.3 tok/s | 849 MiB |
| Images: 448×448, 1920×1080, 3000×2000 | 0.7 s / 3.3–4.2 s / 3.3 s prompt time, all read correctly | 696 MiB |
| One 16,705-token prompt (`TARGETS=17500 context.py`) | 678 tok/s prefill, 29.6 tok/s decode | 696 MiB |
| `LEVELS=4 concurrency.py` | 1.42 req/s short tasks, 69.3 tok/s sustained | 603 MiB |
| 4 concurrent 1080p images | 26.0 s total | 603 MiB |
| All four slots full (4 × 17,192-token prompt + 256 generated) | 233 s, no errors, nothing truncated | 603 MiB |

### Vision settings tried (2026-12-02)

Both were rejected; production keeps `--image-max-tokens 1024` with the
projector on the GPU. The test page is 3000×2000 with 6-character codes at
14–44 px; 18 px and larger are read correctly in every configuration.

| Configuration | 1080p image, prompt time | 14 px codes read | Device free after |
|---|---|---|---|
| Cap 1024, projector on GPU (production) | ~3.3 s, ~1,040 tokens | 0 of 4 | 603 MiB at 73728 |
| Cap 2048, projector on CPU (`BONSAI_MMPROJ_CPU=1`), ctx 81920 | ~80 s, ~2,070 tokens | 2 of 4 | 1,018 MiB |
| Cap 2048, projector on GPU, ctx 73728 | 10–14 s, ~2,070 tokens | 0 of 4 | 336 MiB |

- The CPU projector is slow at any size (a 448×448 image goes from 0.7 s to
  5.5 s) because it runs on `LLAMA_ARG_THREADS=4`.
- Images are encoded one after another: 4 concurrent large images take about
  as long as 4 in sequence.
- For fine print in a large screenshot, crop before sending.
