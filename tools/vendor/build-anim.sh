#!/usr/bin/env bash
# Bundle Motion + anime.js into web/vendor/anim.js (no CDN, no runtime build).
# Versions are pinned here; bump them and re-run to update.
set -euo pipefail
cd "$(dirname "$0")"
MOTION=15.0.3
ANIME=5.1.0
tmp=$(mktemp -d)
cp anim-entry.js "$tmp/"
( cd "$tmp" && npm init -y >/dev/null && npm i --silent "motion@$MOTION" "animejs@$ANIME" esbuild@0 >/dev/null \
  && npx esbuild anim-entry.js --bundle --format=esm --minify --target=es2020 --legal-comments=eof \
     --banner:js="/* fixelMEG animation bundle: motion@$MOTION (MIT, motion.dev) + animejs@$ANIME (MIT, animejs.com). Built by tools/vendor/build-anim.sh */" \
     --outfile=out.js )
cp "$tmp/out.js" ../../web/vendor/anim.js
rm -rf "$tmp"
ls -l ../../web/vendor/anim.js
