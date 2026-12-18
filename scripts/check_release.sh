#!/usr/bin/env bash
# Run from an activated development environment after building the native extension.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v node >/dev/null
cargo test --locked --workspace --release -- --test-threads=1
node scripts/wasm_hashes.cjs
node scripts/audio_runtime_test.mjs
# Test the binary served by the showcase even if a local Node package is installed.
unset KOTO_WASM_NODE_PKG
python -m pytest -q
