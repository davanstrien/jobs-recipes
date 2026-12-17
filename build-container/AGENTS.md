# Agent guide: build a container image on Hugging Face Jobs

Read `README.md` in this folder first; it has the commands and options. This file is the procedure, the checks and the
stop rules for an agent that runs the recipe for a user.

## Ask the user before you start

1. Path to the build context folder and `Dockerfile`.
2. Target image reference: `cr.hf.co/<owner>/<repo>:<tag>` (must be lowercase; prefer explicit version tags over
   `:latest` alone).
3. Visibility: private (default) or public. HF Jobs pulls private `cr.hf.co` images automatically as the submitter
   (short-lived single-repo credential, no `HF_TOKEN` inside the container) as long as the user has read access to the
   repo or org. Keep repos private while building and testing; ask explicitly before creating or making a repo public
   (only needed when external users must pull the image).
4. Whether to run a smoke Job against the built image afterward (works on both private and public `cr.hf.co` repos).

## Procedure

1. **Check the Dockerfile and build context before spending Job time.**
   - Run `hadolint` on the Dockerfile if installed (ignore `DL3002` root-user and `DL3008` apt-pin noise on ML/CUDA
     bases).
   - Check manually for:
     - No secrets (`HF_TOKEN`, tokens, `.netrc`) in `ARG`, `ENV`, or `COPY`.
     - Caches cleaned in the same `RUN` (`--no-cache-dir`, `uv pip install --no-cache`, `rm -rf /var/lib/apt/lists/*`).
     - Pinned base image tag or digest (avoid floating `:latest` for reproducible ML images).
     - `uv` installed on `PATH` if the image will be used with `hf jobs uv run`.
     - For CUDA extension builds on CPU: a `-devel` base image, explicit `TORCH_CUDA_ARCH_LIST` /
       `CMAKE_CUDA_ARCHITECTURES`, and bounded `MAX_JOBS`.
   - Check the size of the build context directory (`du -sh <context>`). `-v <context>:/context:ro` uploads the entire
     directory to `<you>/jobs-artifacts` first — do not mount a directory containing `.git`, model weights, or data.
2. **Ensure the destination container repository exists.**
   - Check `GET https://huggingface.co/api/containers/<owner>/<repo>`. If missing, create it (private unless the user
     approved public). If creation returns `403 Container publishing is not enabled`, stop and ask the user to toggle
     Container Repos on in their personal or organization Account settings.
3. **Pick a flavor and launch with `--detach`.**
   - `cpu-basic` (`--timeout 10m`, 50 GB disk) for small images (<2 GB, quick installs).
   - `cpu-upgrade` (`--timeout 45m`, 50 GB disk, $0.03/hr) for most 10-18 GB ML/CUDA single-stage images (relies on
     `FF_KANIKO_SHARED_BASE_CACHE=false` in `build.sh`).
   - `cpu-xl` (`--timeout 45m`, 1,000 GB disk, $1.00/hr) if a build is evicted for exceeding 50 GB ephemeral storage or
     needs a large multi-stage build.
   - Follow the Job with `hf jobs inspect <id>` and `hf jobs logs <id>`.
4. **Verify the built image.**
   - Confirm the log ends with `RESULT destination=... digest=sha256:...`.
   - Inspect metadata without downloading layers (if `crane` is available): verify `architecture == amd64`, check layer
     sizes for accidental multi-GB caches, and confirm no secrets appear in `Env` or `History`.
   - If the user asked for a smoke check, run a short `hf jobs run --flavor cpu-basic --timeout 3m <dest> -- <check-cmd>` (e.g. `uv --version` and key Python imports; works for both private and public `cr.hf.co` repos without passing `HF_TOKEN`).
5. **Report to the user.**
   - Return the image reference, exact `sha256:` digest, Hub page URL (`https://huggingface.co/containers/<owner>/<repo>`),
     Job id, flavor, duration, and cost.

## Stop and ask the user when

- Container Repos is not enabled for `<owner>` (`403`) or token lacks write permission (`401`/`403` — note OAuth tokens
  may lack container-create permissions; a `write` token is required).
- The build context is larger than ~100 MB (likely includes stray files, `.git`, or weights).
- The Job fails with OOM (exit 137 / `Killed`) or disk full: propose a larger CPU flavor (`cpu-upgrade` -> `cpu-performance`).
- A build needs a physical GPU at build time (TensorRT / AOT GPU kernel caches): stop and propose the `crane append`
  workflow on a GPU Job instead of Kaniko.
- The user wants to make a container repo public or overwrite an existing pinned tag.

## Rules

- Keep container repos private unless the user explicitly approves making them public.
- Never bake `HF_TOKEN` or credentials into an image layer, `ENV`, or `ARG`.
- Never echo `HF_TOKEN` in commands or logs.
- Always launch with `--detach`, monitor with `hf jobs inspect` / `hf jobs logs`, and report Job id, flavor, time, and cost.
