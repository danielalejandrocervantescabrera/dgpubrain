#!/bin/bash
#SBATCH --job-name=dgpubrain
#SBATCH --partition=gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=dgpubrain_%j.out
#SBATCH --error=dgpubrain_%j.err

set -e

module purge
module load gcc/7.2.0
module load cmake/3.23
module load cuda/11.2

export CUDA_HOME="$(dirname "$(dirname "$(which nvcc)")")"
export GCC_LIB="$(dirname "$(g++ -print-file-name=libstdc++.so)")"
export LD_LIBRARY_PATH="$GCC_LIB:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"

echo "===== DGPUBrain - LANCAD/Yoltla ====="
echo "Host: $(hostname)"
echo "Job: $SLURM_JOB_ID"
echo "Date: $(date)"

nvidia-smi

export N="${N:-31}"

bash ./run_example.sh

echo "===== Job completed ====="
date
