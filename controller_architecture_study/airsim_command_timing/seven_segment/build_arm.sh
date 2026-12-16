#!/usr/bin/env bash
set -eo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
compiled=$(realpath -e -- "$1")
handoff=$(realpath -e -- "$2")
out=$3
sdk=/home/cwc/dpu_work/axu3egb_sdk/environment-setup-aarch64-xilinx-linux
dnndk=/home/cwc/dpu_work/vitis_ai_dnndk_axu3egb
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH-}"
source "$sdk"
mkdir -- "$out"
out=$(realpath -e -- "$out")
cd "$handoff/board"
mapfile -t whole < kernel_files.txt
test "${#whole[@]}" = 7
grep -E ' (\./)?(elf/.*\.elf|pool237_runner.cc|pool237_config.h|kernel_files.txt)$' SHA256SUMS.txt |
    sha256sum --strict -c -
mapfile -t parts < <(python3 - "$compiled/cuts.json" <<'PY'
from pathlib import Path
import hashlib
import json
import sys

report = Path(sys.argv[1])
for cut in json.loads(report.read_text()):
    if "error" not in cut:
        for name in ["front", "tail"]:
            part = cut[name]
            elf = report.parent / part["elf"]
            if hashlib.sha256(elf.read_bytes()).hexdigest() != part["elf_sha256"]:
                raise SystemExit("changed segment ELF " + str(elf))
            print(elf)
PY
)
test "${#parts[@]}" -ge 2
flags=(-O2 -ffp-contract=off -std=c++14 -Wall -Wextra -I"$dnndk/n2cube/include" -I. -I"$compiled")
libs=(-L"$dnndk/n2cube/build" -Wl,-rpath-link,"$dnndk/n2cube/build" -ln2cube -lhineon -ldpuaol -lpthread -ldl)
$CXX --version
sha256sum "$sdk" "$dnndk/n2cube/include/dnndk/n2cube.h"
set -x
$CXX "${flags[@]}" "$src/test_activation_slot.cpp" -o "$out/test_activation_slot"
$CXX "${flags[@]}" "$src/board_probe.cpp" "${whole[@]}" "${parts[@]}" "${libs[@]}" -o "$out/segment_probe"
set +x
readelf -h -d "$out/segment_probe" > "$out/arm_readelf.txt"
readelf -SW "$out/segment_probe" > "$out/arm_sections.txt"
for elf in "${whole[@]}" "${parts[@]}"; do
    name=$(basename -- "$elf")
    name=${name#dpu_}
    name=${name%.elf}
    grep -F ".deephi.code.$name " "$out/arm_sections.txt"
    grep -F ".deephi.parameter.$name " "$out/arm_sections.txt"
done
(cd "$out" && sha256sum segment_probe test_activation_slot > SHA256SUMS.txt)
