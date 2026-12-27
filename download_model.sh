#!/usr/bin/env bash
# One-time download of the open small model (Apache-2.0). After this, everything runs offline.
set -e
mkdir -p models
curl -L -o models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
  https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
ls -lh models/
