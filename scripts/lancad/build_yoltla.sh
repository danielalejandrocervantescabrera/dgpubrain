#!/bin/bash
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

module purge
module load gcc/7.2.0
module load cmake/3.23
module load cuda/11.2

export CUDA_HOME="$(dirname "$(dirname "$(which nvcc)")")"
export GCC_LIB="$(dirname "$(g++ -print-file-name=libstdc++.so)")"
export LD_LIBRARY_PATH="$GCC_LIB:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

ARCHS="${DGPU_CUDA_ARCHITECTURES:-35;61}"

echo "===== DGPUBrain - LANCAD/Yoltla ====="
echo "Repository: $ROOT"
echo "CUDA architectures: $ARCHS"

g++ --version
nvcc --version
cmake --version

cmake -S "$ROOT/xyfixed_batch_solver" \
      -B "$ROOT/build-yoltla" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCUDAToolkit_ROOT="$CUDA_HOME" \
      -DCMAKE_CUDA_HOST_COMPILER="$(which g++)" \
      -DDGPU_CUDA_ARCHITECTURES="$ARCHS"

cmake --build "$ROOT/build-yoltla" -j 4

echo "===== Build completed ====="
ls -lh "$ROOT/bin/dgpubrain_anomdiff8_unit_mass_xyfixed"
