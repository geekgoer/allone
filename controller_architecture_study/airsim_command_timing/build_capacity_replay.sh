#!/usr/bin/env bash
set -eo pipefail
[[ $# == 6 ]]
script=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
libs=$(realpath -e -- "$2")
models=$(realpath -e -- "$3")
runtime=$(realpath -e -- "$5")
source "$1"
mkdir -- "$6"
build=$(cd -- "$6" && pwd)
local_dpu=("$runtime/build_deps/local_dpu.o")
if [[ -n "${FALCON_SEVEN_MODEL_INTEGRATION:-}" ]]; then
    integration=$(realpath -e -- "$FALCON_SEVEN_MODEL_INTEGRATION")
    mapfile -t kernels < "$models/kernel_files.txt"
    test "${#kernels[@]}" -eq 7
    elfs=()
    for kernel in "${kernels[@]}"; do
        [[ "$kernel" =~ ^elf/dpu_[a-zA-Z0-9_]+\.elf$ ]]
        elfs+=("$models/$kernel")
    done
    local_dpu=(-I"$integration" -I"$models" -I"${DNNDK_HEADERS:?missing DNNDK headers}"
               "$integration/local_dpu.cpp")
else
    elfs=("$models"/elf/dpu_*.elf)
    test "${#elfs[@]}" -eq 18
fi
$CXX -O2 -ffp-contract=off -std=c++14 -pthread "${local_dpu[@]}" -I"$runtime/source" -I"$runtime/build_deps" \
    "$script/capacity_replay.cpp" "${elfs[@]}" \
    -L"$libs" -Wl,-rpath-link,"$libs" -ln2cube -lhineon -ldpuaol -ldl -o "$build/capacity_replay"
(cd "$build" && sha256sum capacity_replay > SHA256SUMS.txt)
