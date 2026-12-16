#!/usr/bin/env bash
set -eo pipefail
source /opt/vitis_ai/conda/etc/profile.d/conda.sh
conda activate vitis-ai-caffe
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libglog.so.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum "$(command -v vai_c_caffe)" > compiler.txt
(vai_c_caffe --version || true) >> compiler.txt 2>&1
cat /etc/os-release >> compiler.txt
printf '{"target":"DPUCZDX8G","dcf":"/target.dcf","cpu_arch":"arm64"}\n' > arch.json
python -B /src/split_frozen.py
