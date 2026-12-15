#!/usr/bin/env bash
# Build the Typst report engine (single-threaded WebAssembly) into web/pkg-report.
set -euo pipefail
cd "$(dirname "$0")/../.."
unset CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS
rustup run nightly wasm-pack build crates/fxreport --release --target web --out-dir ../../web/pkg-report --no-typescript
WASM_OPT="${WASM_OPT:-$(command -v wasm-opt || true)}"
if [ -n "$WASM_OPT" ]; then
  "$WASM_OPT" -Oz --enable-bulk-memory --enable-mutable-globals --enable-nontrapping-float-to-int --enable-sign-ext \
    web/pkg-report/fxreport_bg.wasm -o web/pkg-report/fxreport_bg.opt.wasm && mv web/pkg-report/fxreport_bg.opt.wasm web/pkg-report/fxreport_bg.wasm
fi
ls -la web/pkg-report/fxreport_bg.wasm
