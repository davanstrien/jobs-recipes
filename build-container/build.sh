#!/busybox/sh
# Build a Dockerfile inside a Hugging Face Job with osscontainertools/kaniko
# and push to a Hugging Face Container Repo (cr.hf.co).
#
# Expected mounts:
#   /scripts  this recipe folder (read-only)
#   /context  the Docker build context containing Dockerfile (read-only)
#
# Required env / secrets:
#   DESTINATION  cr.hf.co/<owner>/<repo>:<tag> (container repo must already exist)
#   HF_TOKEN     write token for <owner> (pass via --secrets HF_TOKEN)
#
# Optional env:
#   DOCKERFILE   path relative to /context (default: Dockerfile)
#   CACHE_REPO   cr.hf.co/<owner>/<cache-repo> to enable registry layer caching
#
# Any extra arguments passed after build.sh are forwarded to /kaniko/executor
# (for example: --build-arg FOO=bar --target runtime --destination cr.hf.co/...:latest).
set -eu

: "${DESTINATION:?Set DESTINATION (e.g. cr.hf.co/owner/repo:tag)}"
: "${HF_TOKEN:?Pass --secrets HF_TOKEN}"

DOCKERFILE_PATH="/context/${DOCKERFILE:-Dockerfile}"
if [ ! -f "$DOCKERFILE_PATH" ]; then
  printf 'ERROR: Dockerfile not found at %s\n' "$DOCKERFILE_PATH" >&2
  exit 1
fi

AUTH=$(printf 'oauth2:%s' "$HF_TOKEN" | base64 | tr -d '\n')
mkdir -p /kaniko/.docker
printf '{"auths":{"cr.hf.co":{"auth":"%s"}}}\n' "$AUTH" > /kaniko/.docker/config.json

DIGEST_FILE="/tmp/image-digest"

# Single-stage builds on 50 GB CPU flavors (cpu-basic/cpu-upgrade) can hit
# ephemeral disk eviction if Kaniko keeps a second copy of large base images
# in its shared-base cache. Override with FF_KANIKO_SHARED_BASE_CACHE=true
# for multi-stage Dockerfiles that reuse the same base image.
export FF_KANIKO_SHARED_BASE_CACHE="${FF_KANIKO_SHARED_BASE_CACHE:-false}"

if [ -n "${CACHE_REPO:-}" ]; then
  /kaniko/executor \
    --context=/context \
    --dockerfile="$DOCKERFILE_PATH" \
    --destination="$DESTINATION" \
    --snapshot-mode=redo \
    --use-new-run \
    --cache=true \
    --cache-repo="$CACHE_REPO" \
    --digest-file="$DIGEST_FILE" \
    "$@"
else
  /kaniko/executor \
    --context=/context \
    --dockerfile="$DOCKERFILE_PATH" \
    --destination="$DESTINATION" \
    --snapshot-mode=redo \
    --use-new-run \
    --digest-file="$DIGEST_FILE" \
    "$@"
fi

DIGEST=$(cat "$DIGEST_FILE" 2>/dev/null || echo "unknown")
printf 'RESULT destination=%s digest=%s\n' "$DESTINATION" "$DIGEST"
