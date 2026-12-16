#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
handoff=$(realpath -e -- "$1")
out=$2
image=local/vitis-ai-cpu:1.2.1
dcf="$handoff/tooling/axu3egb_B1152.dcf"
test "$(docker image inspect --format '{{.Id}}' "$image")" = sha256:b9d2842bf7328f07a0d3d9c4c80c783529fb8eeb27b0b1db2066b703e65fabae
printf '%s  %s\n' cbd84eb836ef0de8c16ee90fd59994cb83237995d56f81156f5cb30f3c98b1da "$dcf" | sha256sum -c -
mkdir -- "$out"
out=$(realpath -e -- "$out")
docker image inspect "$image" > "$out/docker_image.json"
docker run --rm --network none --entrypoint /bin/bash \
    -v "$out:/output" -v "$handoff:/handoff:ro" -v "$dcf:/target.dcf:ro" \
    -v "$src:/src:ro" -w /output "$image" /src/inside_compile.sh
