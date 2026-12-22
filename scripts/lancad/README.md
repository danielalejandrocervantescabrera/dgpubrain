# Running DGPUBrain on LANCAD - Yoltla

This directory provides compilation and execution scripts for
DGPUBrain on the Yoltla GPU cluster at UAM-Iztapalapa, part of
the Laboratorio Nacional de Computo de Alto Desempeno (LANCAD), Mexico.

## Computing environment

The scripts are based on the Yoltla computing environment
used during the 2026 research activities:

- GCC 7.2.0
- CMake 3.23
- CUDA 11.2
- SLURM workload manager
- GPU partition: gpus

## Compilation

From the repository root:

```bash
bash scripts/lancad/build_yoltla.sh
```

CUDA architectures can be specified according to the available hardware:

```bash
DGPU_CUDA_ARCHITECTURES="61" bash scripts/lancad/build_yoltla.sh
```

## Job submission

Submit the free-diffusion example from the repository root:

```bash
sbatch scripts/lancad/run_yoltla.slurm
```

To change the spatial resolution:

```bash
N=51 sbatch scripts/lancad/run_yoltla.slurm
```

## Job monitoring

```bash
squeue -u "$USER"
```

Simulation results are stored in:

```text
data/free_diffusion_example/
```

## Compatibility

These scripts have been adapted to the current public solver
from the original Yoltla compilation and SLURM configurations.
The updated scripts have not yet been revalidated on the cluster.
Module versions and GPU architectures may require adjustment.

## Acknowledgments

The authors gratefully acknowledge LANCAD for providing access
to its high-performance computing infrastructure.
