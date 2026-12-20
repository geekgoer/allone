#!/bin/bash
# Run in the new temporary directory on vitis-vm.
set -eo pipefail
[[ "$PWD" =~ ^/tmp/tier3check_[[:alnum:]]+$ ]]
test ! -e result
mkdir result
tar -xf inputs.tar
(cd payload && sha256sum --check --quiet files.sha256)
cd payload
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH-}"
source /home/cwc/dpu_work/axu3egb_sdk/environment-setup-aarch64-xilinx-linux
dnndk=/home/cwc/dpu_work/vitis_ai_dnndk_axu3egb
mapfile -t elfs < kernel_files.txt
test "${#elfs[@]}" = 13
$CXX -O2 -ffp-contract=off -std=c++11 -Wall -Wextra -I"$dnndk/n2cube/include" -I. medium6_batch.cc "${elfs[@]}" \
 -L"$dnndk/n2cube/build" -Wl,-rpath-link,"$dnndk/n2cube/build" -ln2cube -lhineon -ldpuaol -lpthread -ldl -o tier3_batch
readelf -SW tier3_batch > ../result/sections.txt
for f in "${elfs[@]}"; do
  k=${f#elf/dpu_}
  for s in code parameter; do
    sec=.deephi.$s.${k%.elf}
    grep -F "$sec" ../result/sections.txt >/dev/null
    for obj in "$f" tier3_batch; do
      $OBJCOPY --dump-section "$sec=$obj.$s.bin" "$obj" copy.tmp
    done
    cmp "$f.$s.bin" "tier3_batch.$s.bin"
  done
done
echo '13 linked kernels checked'
sha256sum tier3_batch inputs.txt golden.expected *.schedule > ../result/board_files.sha256
cd ..
remote=/home/root/route_b_${PWD##*/}
echo "$remote" > result/board_path.txt
ssh -o BatchMode=yes axu3egb 'ps; df -h /home/root; free -m' > result/preflight.log
if grep -E 'ps_central|tier3_batch|medium6_batch|capacity_replay|tail_recovery|pool237|ps_obligation|segment_probe' result/preflight.log; then exit 2; fi
ssh -o BatchMode=yes axu3egb "test -c /dev/dpu && ! fuser /dev/dpu && mkdir $remote"
scp -q -o BatchMode=yes payload/tier3_batch payload/inputs.txt payload/golden.expected payload/*.schedule result/board_files.sha256 "axu3egb:$remote/"
echo "starting golden on $remote"
rc=0
ssh -o BatchMode=yes -o ServerAliveInterval=15 axu3egb "set -e; cd $remote; sha256sum -c board_files.sha256; ./tier3_batch inputs.txt golden.schedule golden.expected golden > golden.log 2>&1; cat golden.log; ./tier3_batch inputs.txt measure.schedule - measurements > measurements.log 2>&1; cat measurements.log; sha256sum *.csv *.log > data.sha256" || rc=$?
scp -q -o BatchMode=yes "axu3egb:$remote/*.log" "axu3egb:$remote/*.csv" result/ || rc=1
if [[ "$rc" = 0 ]]; then
  scp -q -o BatchMode=yes "axu3egb:$remote/data.sha256" result/
  (cd result && sha256sum -c data.sha256)
fi
exit "$rc"
