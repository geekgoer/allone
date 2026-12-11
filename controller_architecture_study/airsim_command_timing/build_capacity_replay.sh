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
elfs=("$models"/elf/dpu_*.elf)
test "${#elfs[@]}" -eq 18
$CXX -O2 -std=c++14 -pthread -I"$runtime/source" -I"$runtime/build_deps" \
    "$script/capacity_replay.cpp" "$runtime/build_deps/local_dpu.o" "${elfs[@]}" \
    -L"$libs" -Wl,-rpath-link,"$libs" -ln2cube -lhineon -ldpuaol -ldl -o "$build/capacity_replay"
(cd "$build" && sha256sum capacity_replay > SHA256SUMS.txt)
