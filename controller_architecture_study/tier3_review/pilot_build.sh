#!/bin/bash
set -eo pipefail
[[ "$PWD" =~ ^/tmp/route_b_tier3_ps_[[:alnum:]]+$ ]]
tar xf source.tar
ln -s /tmp/route_b_fleet60_pSBqkE/ps_runtime ps_runtime
pack=/home/cwc/dpu_work/237D_work/medium6_board_20261216_001/handoff
sdk=/home/cwc/dpu_work/axu3egb_sdk/environment-setup-aarch64-xilinx-linux
libs=/home/cwc/dpu_work/axu3egb_dpu/build/tmp/sysroots-components/aarch64/falcon-dnndk/usr/lib
rpc=/home/cwc/dpu_work/windows_framework/route_b_ps_handoff_20261116/third_party_reference/AirSim/external/rpclib/rpclib-2.3.0/include
export LD_LIBRARY_PATH=''
export DNNDK_HEADERS=/home/cwc/dpu_work/vitis_ai_dnndk_axu3egb/n2cube/include
export FALCON_RESOURCE_PIPELINE=1 FALCON_SEVEN_MODEL_INTEGRATION="$pack/integration"
unset FALCON_SEVEN_SEGMENTS
bash source/build_ps_central_admission.sh "$sdk" "$libs" "$PWD/board" "$rpc" "$PWD/ps_runtime" build
source "$sdk"
for path in board/elf/*.elf; do
    kernel=${path##*/dpu_}; kernel=${kernel%.elf}
    for section in code parameter; do
        key=.deephi.$section.$kernel
        "$OBJCOPY" --dump-section "$key=expected.bin" "$path" obj.tmp
        "$OBJCOPY" --dump-section "$key=linked.bin" build/ps_central_admission obj.tmp
        cmp expected.bin linked.bin
    done
    echo "$kernel sections match"
done
cd build
sha256sum -c SHA256SUMS.txt
