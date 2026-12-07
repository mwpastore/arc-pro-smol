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
about 2 minutes on an RTX 4060 Ti and about 15 on the Arc Pro B50.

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

## Results: Arc Pro B50 vs RTX 4060 Ti (2026-12-07)

Same Ollaya (0.18.0), same model file (`jevk5:latest`, digest `58b5d651…`), same script.

- **A:** `iapetus-b50-vulkan.json`. Arc Pro B50 through llama.cpp b11146's Vulkan backend
  (this repo's `Dockerfile.ollaya`), on firmware FWDATA 203.37. It held ~2,050 MHz at its 70 W
  power limit for the whole run, peaking at 72 °C.
- **B:** `yoshi-rtx4060ti.json`. RTX 4060 Ti 16 GB through CUDA (the official `-cuda` image),
  with another service's idle 1.2 GB vision encoder on the same card.

| Case | Tokens | B50 p50 | 4060 Ti p50 | B50 / 4060 Ti | Same decisions |
|---|---|---|---|---|---|
| `q1-short` | 172 | 358 ms | 50 ms | 7.1× | yes |
| `q3-short` | 595 | 1,109 ms | 166 ms | 6.7× | yes |
| `q5-short` | 1,048 | 2,152 ms | 289 ms | 7.4× | yes |
| `q1-2k` | 2,023 | 3,220 ms | 468 ms | 6.9× | yes |
| `q1-4k` | 3,873 | 6,856 ms | 905 ms | 7.6× | yes |
| `q3-2k` | 6,148 | 10,045 ms | 1,459 ms | 6.9× | yes |
| `q1-8k` | 7,573 | 14,923 ms | 1,816 ms | 8.2× | tie |

- **Speed:** the 4060 Ti is 6.7–8.2× faster on every case. p90 is within 0.5% of p50 on both.
- **Concurrency:** neither gains anything from it. Ollaya answers one request at a time, so
  throughput stays at 2.7 requests/s on the B50 and 20 on the 4060 Ti with 1, 2 or 4 clients.
- **Answers:** identical on every case and stable across runs. Probabilities differ by at most
  0.030, as Ollaya documents for Vulkan vs CUDA.

### Where the B50's time goes

Prompt reading (prefill) is the whole cost: jevk5 never generates text. Through Ollaya the B50
reads ~630 tokens/s. `llama-bench` on the same file and card, with llama.cpp's own current build
(`2ed8d09`, official `full-vulkan` and `full-intel` images, `-ngl 99 -n 0 -r 5`):

| Prompt | Vulkan | SYCL |
|---|---|---|
| 172 tokens | 1,073 tok/s | 1,251 tok/s |
| 512 | 1,549 | 2,114 |
| 2,048 | 1,494 | 2,129 |
| 4,096 | 1,410 | 2,097 |

So current llama.cpp reads prompts ~2.3× faster than Ollaya's pinned b11146 does on Vulkan, and
SYCL another 17–49% faster than that. Whether the 2.3× comes from the older build or from
Ollaya's runner wasn't measured: the host had a kernel panic during that test (a corrupted timer
list in the kernel, cause unknown).
