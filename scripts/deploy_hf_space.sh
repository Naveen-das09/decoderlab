#!/usr/bin/env bash
# One-command Hugging Face Spaces (Docker, Free CPU Tier) deployment helper.
# Usage:
#   hf auth login
#   bash scripts/deploy_hf_space.sh <your-hf-username> [space-name]

set -euo pipefail

HF_USER="${1:-}"
SPACE_NAME="${2:-decoderlab}"

if [[ -z "$HF_USER" ]]; then
  echo "Usage: bash scripts/deploy_hf_space.sh <your-hf-username> [space-name]"
  exit 1
fi

REPO_ID="${HF_USER}/${SPACE_NAME}"
STAGING="$(mktemp -d)"
trap 'rm -rf "$STAGING"' EXIT

echo "Staging clean Hugging Face Space bundle for https://huggingface.co/spaces/${REPO_ID}..."
cp Dockerfile pyproject.toml LICENSE "$STAGING/"
cp -R src recipes web "$STAGING/"
rm -rf "$STAGING/web/node_modules" "$STAGING/web/dist"
mkdir -p "$STAGING/bundles"
cp -R bundles/v1_seed "$STAGING/bundles/v1_seed"

# Prepend required Hugging Face Spaces YAML frontmatter to Space README.md
cat > "$STAGING/README.md" <<'EOF'
---
title: DecoderLab
emoji: 🧬
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Algebraic QEC, Equivariant Neural Decoders & INT8 Inference
---

EOF
cat README.md >> "$STAGING/README.md"

echo "Ensuring Space ${REPO_ID} exists (Docker SDK, public)..."
hf repo create "${SPACE_NAME}" --repo-type space --space-sdk docker --exist-ok

echo "Uploading DecoderLab Space files..."
hf upload "${REPO_ID}" "$STAGING" . --repo-type space --commit-message "Deploy DecoderLab v0.1.0 Docker Space"

echo ""
echo "Live Space building at: https://huggingface.co/spaces/${REPO_ID}"
