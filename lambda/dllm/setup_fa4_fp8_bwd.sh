#!/bin/bash
# Build the FP8-backward FlashAttention 4 used by presets cs18-cs23 (lambda/dllm/fa4_fp8_bwd.py):
# copy flash_attn from the NeMo 26.10.01 container and apply fa4_fp8_bwd.patch to flash_attn/cute.
# usage (inside the container, or with SRC pointing at an extracted copy of the container's flash_attn):
#   lambda/dllm/setup_fa4_fp8_bwd.sh <dest dir>      -> <dest dir>/flash_attn ; run with EXTRA_PYTHONPATH=<dest dir>
set -euo pipefail
DEST=${1:?dest dir}
SRC=${SRC:-/usr/local/lib/python3.12/dist-packages/flash_attn}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$DEST"
rm -rf "$DEST/flash_attn"
cp -r "$SRC" "$DEST/flash_attn"
find "$DEST/flash_attn" -name __pycache__ -prune -exec rm -rf {} +
patch -p3 -d "$DEST/flash_attn/cute" < "$HERE/fa4_fp8_bwd.patch"
echo "patched flash_attn in $DEST/flash_attn"
