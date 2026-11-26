#!/bin/bash
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mkdir -p out/Release
PIONC="${PIONC:-pionc2}"
"$PIONC" build --release . -o out/Release/prismscale
ls -lh out/Release/prismscale
