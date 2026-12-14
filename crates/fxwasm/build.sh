#!/usr/bin/env bash
# Build the threaded (shared-memory + SIMD) WebAssembly engine into web/pkg.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="-C target-feature=+atomics,+bulk-memory,+mutable-globals,+simd128 -C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=4294967296 -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base --cfg getrandom_backend=\"wasm_js\""
rustup run nightly wasm-pack build crates/fxwasm --release --target web --out-dir ../../web/pkg --no-typescript \
  -- -Z build-std=std,panic_abort
# No-bundler fix: wasm-bindgen-rayon's worker helper imports the package
# directory ('../../..'); point it at the generated module explicitly.
sed -i "s#import('../../..')#import('../../../fxwasm.js')#" web/pkg/snippets/wasm-bindgen-rayon-*/src/workerHelpers.js
# Optional size/speed pass with binaryen (npm i binaryen); skipped if absent.
WASM_OPT="${WASM_OPT:-$(command -v wasm-opt || true)}"
if [ -n "$WASM_OPT" ]; then
  "$WASM_OPT" -O3 --enable-threads --enable-bulk-memory --enable-mutable-globals --enable-simd --enable-nontrapping-float-to-int --enable-sign-ext \
    web/pkg/fxwasm_bg.wasm -o web/pkg/fxwasm_bg.opt.wasm && mv web/pkg/fxwasm_bg.opt.wasm web/pkg/fxwasm_bg.wasm
fi
ls -la web/pkg/fxwasm_bg.wasm
