---
name: update-and-regress
description: Update the bonsai stack (merge Renovate PRs for the llama.cpp fork, Bonsai-demo or base images, rebuild bonsai-arc) with a rollback image and a before/after regression check. Use when asked to update, rebuild, or regression-test the bonsai-arc image, or to merge Renovate PRs.
---

# Update and regression-test the bonsai stack

Runbook for taking upstream updates (usually Renovate PRs) into production
without losing the ability to roll back. It works as a human checklist too.
Measurements come from `bench/regress.sh`; captures land in `bench/out/`
(gitignored).

Work from the repo root. Production is the `bonsai` service on
`http://localhost:8095`; its image is `bonsai-arc:latest`.

## 1. Tag the current image for rollback

Do this **before** rebuilding. A rebuild moves the `latest` tag, and the old
image can be pruned. Tag the image the running container uses, which may not
be the one `latest` points to:

```sh
docker tag "$(docker inspect "$(docker compose ps -q bonsai)" --format '{{.Image}}')" bonsai-arc:prev
docker images bonsai-arc
```

If `bonsai-arc:prev` already holds an older known-good image you want to keep,
tag that one with a date first (`bonsai-arc:prev-YYYYMMDD`).

## 2. Capture a baseline

Takes ~10 minutes, with no downtime. Run it with the server otherwise idle:

```sh
bench/regress.sh capture before-YYYYMMDD
```

This records the image, repo and submodule SHAs and the exact `llama-server`
command line. It also records small-task latency (2 × 3 reps), temperature-0
answers for the 8 tasks, a vision smoke test, and a context sweep (3 runs at
2k/8k/16k).

## 3. Merge the open Renovate PRs

Merging is outward-facing: **list the PRs and confirm with the user before
merging.** If `gh auth status` fails, ask the user to merge on GitHub (or
to run `! gh auth login`), then continue with the pull below.

```sh
gh pr list --author 'app/renovate' --state open
gh pr view <n>                      # read the notes Renovate adds
gh pr merge <n> --merge --delete-branch
```

Then update the local checkout, **including the submodule working trees**.
The build uses whatever `prism-llama.cpp/` has checked out, not the recorded
SHA:

```sh
git pull --ff-only
git submodule update --init
git submodule status                # SHAs must match what the PRs set
```

Read what changed before rebuilding. It tells you where to look in step 5:

```sh
git -C prism-llama.cpp log --oneline <old>..<new>
git -C prism-llama.cpp diff --stat <old> <new> -- ggml/src/ggml-sycl src common tools/server
git -C Bonsai-demo diff --stat <old> <new> -- scripts/start_llama_server.sh scripts/common.sh
```

- **omix update:** `DNNL_PACKAGE` in both `Dockerfile` and
  `docker-compose.yaml` must move to the matching oneAPI release.
- **Bonsai-demo update:** a change to the launch scripts can change the
  `llama-server` flags; step 5 checks that.

## 4. Rebuild and restart

```sh
docker compose build bonsai         # ~6 min when only the fork changed
docker compose up -d bonsai
until curl -sf localhost:8095/health; do sleep 2; done
```

The runtime stage runs `apt-get upgrade`, but it's cached. To check whether the
GPU runtime packages changed too, look at the layer age in
`docker history bonsai-arc:latest`.

## 5. Capture a comparison

```sh
bench/regress.sh capture after-YYYYMMDD
bench/regress.sh compare before-YYYYMMDD after-YYYYMMDD
bench/regress.sh llama-bench        # bonsai-arc:latest vs :prev; stops production ~10 min
```

How to read it:

| Check | Pass | Notes |
|---|---|---|
| Launch command | identical | A difference means the Bonsai-demo scripts changed the flags; review it. |
| Temp-0 outputs | identical | A changed answer isn't automatically a bug, since SYCL isn't bit-deterministic. Look at the diff, and make sure tool calls still parse. |
| Vision | answers "Red" | |
| Small-task latency | within ~10% | Runs vary ±10%. Compare both runs, not one median. |
| Context sweep | — | **Noisy** (±20–40% between identical setups). Treat a drop here as a prompt to run `llama-bench`, never as proof. |
| `llama-bench` | within ± its own std | The decider for kernel speed. It alternates the images to cancel drift. A clean row has a small ± (pp ≲ ±5 tok/s, tg ≲ ±0.1); rows with large ± (tens to hundreds) are invalid, so rerun. |

### Noise on the B50

Long runs on the B50 get erratic, and this hits every image equally. The card
has a 70 W power cap. In the first ~15 s of load it runs into the PL2 limit at
~1.7 GHz. After that, power drops to 36–60 W with no throttle reason, and the
clock wanders between 400 and 2000 MHz, as if the GPU were waiting on
something. On 2026-11-27, the first `llama-bench` image was clean (pp2048
878 ± 1, tg32 25.45 ± 0.02) and every later run was not (± 50–290).

So:

- Start `llama-bench` with the GPU idle, and only compare rows with small ±.
- If only some rounds are clean, compare those, or rerun with `ROUNDS=1` after
  a pause.
- Throttle state while it runs:
  `cat /sys/class/drm/card0/device/tile0/gt0/freq0/{act_freq,throttle/reasons}`.

## Rolling back

Rolling back is quick, and doesn't touch git:

```sh
docker tag bonsai-arc:prev bonsai-arc:latest
docker compose up -d bonsai
```

If there's no `bonsai-arc:prev`, for example because the old image was pruned
before step 1, rebuild one from the previous fork commit (~6 min). The image
contains only the fork; Bonsai-demo is mounted at runtime.

```sh
git -C prism-llama.cpp worktree add --detach /tmp/prism-prev <old-sha>
docker build -f Dockerfile -t bonsai-arc:prev /tmp/prism-prev
git -C prism-llama.cpp worktree remove --force /tmp/prism-prev
```

To roll back for good, revert the merge commits (`git revert -m 1 <merge>`)
and run `git submodule update`, so the next rebuild doesn't pull the bad
version back in. Then push.

Report the outcome with the `compare` and `llama-bench` output. Say clearly
which differences are within noise and which are not.
