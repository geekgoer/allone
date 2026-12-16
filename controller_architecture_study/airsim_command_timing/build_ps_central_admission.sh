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
local_dpu=("$deps/local_dpu.o")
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
               -DFALCON_SEVEN_MODELS "$integration/local_dpu.cpp")
    if [[ -n "${FALCON_SEVEN_SEGMENTS:-}" ]]; then
        compiled=$(realpath -e -- "$FALCON_SEVEN_SEGMENTS")
        mapfile -t parts < <(python3 - "$compiled/cuts.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
report = Path(sys.argv[1])
for cut in json.loads(report.read_text()):
    if "error" in cut:
        continue
    for key in ("front", "tail"):
        spec = cut[key]
        path = report.parent / spec["elf"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["elf_sha256"]:
            raise ValueError(f"changed segment ELF {path}")
        print(path)
PY
)
        test "${#parts[@]}" -gt 0
        elfs+=("${parts[@]}")
        local_dpu+=(-DFALCON_SEVEN_SEGMENTS -I"$script/seven_segment" -I"$compiled")
    fi
else
    elfs=("$models"/elf/dpu_*.elf)
    test "${#elfs[@]}" -eq 18
fi
duel=()
pipeline=()
if [[ -n "${FALCON_RESOURCE_PIPELINE:-}" ]]; then
    pipeline=(-DFALCON_RESOURCE_PIPELINE)
fi
if [[ -n "${FALCON_DUEL_ELFS:-}" ]]; then
    duel=(-DFALCON_DUEL -I"$models" -I"${DNNDK_HEADERS:?missing DNNDK headers}"
          "$FALCON_DUEL_ELFS/dpu_rb11_seg_a.elf" "$FALCON_DUEL_ELFS/dpu_rb11_seg_b.elf")
fi
$CXX -O2 -ffp-contract=off -std=c++14 -Wall -Wextra -pthread "${local_dpu[@]}" -I"$src" -I"$deps" -I"$rpc_headers" \
    "$script/ps_central_admission.cpp" "$src/features/features.cpp" \
    "$deps/librpc.a" "${elfs[@]}" "${duel[@]}" "${pipeline[@]}" -L"$libs" -Wl,-rpath-link,"$libs" \
    -ln2cube -lhineon -ldpuaol -ldl -o "$build/ps_central_admission"
(cd "$build" && sha256sum ps_central_admission > SHA256SUMS.txt)
