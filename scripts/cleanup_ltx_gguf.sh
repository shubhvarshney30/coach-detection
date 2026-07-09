#!/usr/bin/env bash
# Remove LTX GGUF / ComfyUI POC and free disk on the Azure GPU VM.
# Already run once on 2026-07-09 — kept for reference/re-run.
set -euo pipefail

echo "=== Disk before ==="
df -h /

pkill -f ComfyUI 2>/dev/null || true
pkill -f ltx-poc 2>/dev/null || true

rm -rf ~/ltx-poc
rm -f ~/ltx-poc.tar.gz
rm -rf ~/.cache/huggingface

echo "=== Disk after ==="
df -h /
du -sh ~/* 2>/dev/null | sort -hr | head -10
