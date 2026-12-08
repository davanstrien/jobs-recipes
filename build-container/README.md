# Build a container image on Hugging Face Jobs

Build a `linux/amd64` container image from a `Dockerfile` inside a
[Hugging Face Job](https://huggingface.co/docs/huggingface_hub/guides/jobs) and push it to a
[Hugging Face Container Repo](https://huggingface.co/docs/hub/main/en/containers) (`cr.hf.co`). No local Docker daemon
and no multi-gigabyte uploads from your laptop.

Uses [`ghcr.io/osscontainertools/kaniko:v1.29.3-debug`](https://github.com/osscontainertools/kaniko) (the actively
maintained community fork of Kaniko, which runs entirely in userspace inside an unprivileged Job).

## Tested runs

| build | flavor | time (sched + run) | cost | output |
|---|---|---|---|---|
| `example/Dockerfile` (smoke) | `cpu-basic` | 18 s (6 s + 11 s) | <$0.01 | `sha256:66213f52...` |
| `uv-scripts/paddleocr-vl-1.8` (16.6 GB vLLM + PaddleOCR cu129) | `cpu-upgrade` | 11m 52s (5 s + 706 s) | ~$0.01 | `sha256:94c06493...` |
| `uv-scripts/minicpm-ocr` (16.7 GB vLLM nightly + SDK + layout) | `cpu-upgrade` | 12m 34s (4 s + 749 s) | ~$0.01 | `sha256:86824319...` |

## Before you start

1. **Enable Container Repos** in your personal or organization Account settings on the Hub.
2. **Create the destination container repository** before pushing (pushing to a missing repo fails with `NAME_UNKNOWN`):

   ```bash
   hf extensions install hf-containers
   hf containers create <owner>/<repo> --private
   # omit --private (or make public later) when sharing images with other users
   ```

   Or via the Hub UI at [huggingface.co/new-container](https://huggingface.co/new-container), or API:

   ```bash
   curl -X POST https://huggingface.co/api/containers/<owner>/<repo> \
     -H "Authorization: Bearer $HF_TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"private": true}'
   ```

3. **Visibility on HF Jobs:** HF Jobs pulls both **public** and **private** `cr.hf.co` images automatically — for
   private images, Jobs authenticates as the submitter using a short-lived credential scoped to that repo (no
   `HF_TOKEN` is injected into the container), provided you have read access to the repo or org. Build and smoke-test
   privately first, then make the repo public only if external users need to pull it.

## Run it

Run from the root of this repository. `-v` copies the recipe folder and your build context to `<you>/jobs-artifacts`
and mounts them read-only into the Job.

**1. Smoke test** (~20 s on `cpu-basic`, under $0.01):

```bash
hf jobs run --flavor cpu-basic --timeout 10m --secrets HF_TOKEN \
  -v ./build-container:/scripts:ro \
  -v ./build-container/example:/context:ro \
  -e DESTINATION=cr.hf.co/<owner>/<repo>:smoke \
  ghcr.io/osscontainertools/kaniko:v1.29.3-debug \
  /busybox/sh /scripts/build.sh
```

The log ends with `RESULT destination=... digest=sha256:...`.

**2. Build your own `Dockerfile`** (use `cpu-upgrade` or `cpu-performance` for large ML/CUDA base images):

```bash
hf jobs run --flavor cpu-upgrade --timeout 45m --secrets HF_TOKEN \
  -v ./build-container:/scripts:ro \
  -v ./path/to/context:/context:ro \
  -e DESTINATION=cr.hf.co/<owner>/<repo>:v1 \
  ghcr.io/osscontainertools/kaniko:v1.29.3-debug \
  /busybox/sh /scripts/build.sh
```

Pass extra Kaniko flags after `/scripts/build.sh` — for example a second tag (`--destination cr.hf.co/<owner>/<repo>:latest`)
or build arguments (`--build-arg UV_VERSION=0.13.6`).

### Settings

| variable | default | meaning |
|---|---|---|
| `DESTINATION` | required | target image reference, `cr.hf.co/<owner>/<repo>:<tag>` (lowercase) |
| `HF_TOKEN` | required (`--secrets`) | write token for `<owner>` |
| `DOCKERFILE` | `Dockerfile` | Dockerfile path inside `/context` |
| `CACHE_REPO` | unset | optional `cr.hf.co/<owner>/<cache-repo>` for `--cache=true` layer caching |

## Notes

- **Ephemeral disk limits:** `cpu-basic` and `cpu-upgrade` each have **50 GB** of ephemeral local storage (`hf jobs hardware`). `build.sh` sets `FF_KANIKO_SHARED_BASE_CACHE=false` by default so Kaniko doesn't keep a second ~10 GB copy of large base images on disk (which otherwise evicts 15+ GB vLLM/CUDA builds on `cpu-upgrade`). If a build still exceeds 50 GB (for example, large multi-stage or >20 GB images), switch to `cpu-xl` (1,000 GB storage, $1.00/hr).
- **CUDA builds without a GPU:** compiling CUDA extensions (`flash-attn`, `llama.cpp -DGGML_CUDA=ON`, PyTorch ops)
  only needs the CUDA toolkit (`nvcc` in a `-devel` base image), not a physical GPU. Build on `cpu-upgrade` /
  `cpu-performance` with `ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0"` and `ENV MAX_JOBS=4`.
- **When you need a live GPU or only want a thin overlay:** if a build must execute kernels on real GPU silicon
  (TensorRT engines, AOT FlashInfer/Triton caches) or only adds a single binary/venv onto a 15 GB base image, run the
  base image directly in a Job and append one layer with `crane append` instead of unpacking the whole base in Kaniko.
- **Moving or copying an existing `cr.hf.co` image across namespaces:** `cr.hf.co` supports server-side OCI cross-repo blob mounting. `crane copy cr.hf.co/<src>:<tag> cr.hf.co/<dst>:<tag>` copies a 17 GB image across namespaces in a few seconds with zero layer bytes transferred and preserves the exact digest.
- **Compressed layers and Jobs pull speed:** Kaniko pushes gzip-compressed OCI layers (unlike `hf containers build`,
  which stores uncompressed layers for Xet chunk dedup). Compressed layers keep storage smaller and currently pull
  faster on HF Jobs nodes.
