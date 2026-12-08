#!/usr/bin/env bash
# Usage: bash build_ps_central_admission.sh SDK_ENV DNNDK_LIB_DIR RELEASE RPC_HEADERS PS_RUNTIME NEW_BUILD
set -eo pipefail
[[ $# == 6 ]]
script=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
libs=$(realpath -e -- "$2")
models=$(realpath -e -- "$3")
rpc_headers=$(realpath -e -- "$4")
runtime=$(realpath -e -- "$5")
source "$1"
mkdir -- "$6"
build=$(cd -- "$6" && pwd)
src="$runtime/source"
deps="$runtime/build_deps"
elfs=("$models"/elf/dpu_*.elf)
test "${#elfs[@]}" -eq 18
duel=()
pipeline=()
if [[ -n "${FALCON_RESOURCE_PIPELINE:-}" ]]; then
    pipeline=(-DFALCON_RESOURCE_PIPELINE)
fi
if [[ -n "${FALCON_DUEL_ELFS:-}" ]]; then
    duel=(-DFALCON_DUEL -I"$models" -I"${DNNDK_HEADERS:?missing DNNDK headers}"
          "$FALCON_DUEL_ELFS/dpu_rb11_seg_a.elf" "$FALCON_DUEL_ELFS/dpu_rb11_seg_b.elf")
fi
$CXX -O2 -ffp-contract=off -std=c++14 -Wall -Wextra -pthread -I"$src" -I"$deps" -I"$rpc_headers" \
    "$script/ps_central_admission.cpp" "$src/features/features.cpp" "$deps/local_dpu.o" \
    "$deps/librpc.a" "${elfs[@]}" "${duel[@]}" "${pipeline[@]}" -L"$libs" -Wl,-rpath-link,"$libs" \
    -ln2cube -lhineon -ldpuaol -ldl -o "$build/ps_central_admission"
(cd "$build" && sha256sum ps_central_admission > SHA256SUMS.txt)
