<p align="center">
  <img src="logo.png" alt="DGPUBrain synthetic substrate" width="700">
</p>

<h1 align="center">DGPUBrain</h1>

# DGPUBrain

GPU-accelerated discontinuous Galerkin solver for
three-dimensional diffusion in voxelized heterogeneous media.

## Authors

- Daniel A. Cervantes-Cabrera (INFOTEC, Mexico)
- Miguel A. Moreles-Vazquez (CIMAT, Mexico)

## Features

- Three-dimensional discontinuous Galerkin discretization.
- CUDA-based parallel computing.
- Homogeneous and heterogeneous diffusion.
- Localized unit-mass sources.
- Moment-based apparent diffusion tensor estimation.
- Mass and covariance diagnostics.

## Requirements

- Linux
- NVIDIA GPU
- CUDA Toolkit
- CMake 3.22 or newer
- Compatible C++ compiler

Tested on Ubuntu 22.04, CUDA 12.4, GCC 12.3,
and an NVIDIA GeForce RTX 3060 (12 GB).

## Compilation

For an NVIDIA RTX 3060:

```bash
CUDA_ARCH=86 ./xyfixed_batch_solver/build_xyfixed.sh
```

Adjust CUDA_ARCH according to your GPU architecture.

## Quick start

Run a self-contained free-diffusion experiment:

```bash
./run_example.sh
```

The default grid resolution is 31 x 31 x 31.

To increase the resolution:

```bash
N=101 ./run_example.sh
```

The results are saved in:

    data/free_diffusion_example/moments.csv

The example automatically generates a central point source.
No external tissue data are required.

## Reference solution

For homogeneous free diffusion with D0 = 1,
the theoretical apparent diffusion tensor is the identity matrix.

A 101 x 101 x 101 grid produced a mean diffusivity of 1.015706
in approximately 10.33 seconds on an RTX 3060.
The absolute relative mass variation was 0.2413%.

## Data availability

Microscopy-derived tissue substrates are not distributed
with this repository.

This initial release provides the numerical solver and
a self-contained free-diffusion example.

## Citation

Moment-Based Diffusion Tensor Estimation in
Three-Dimensional Axonal Tissue.

Daniel A. Cervantes-Cabrera and Miguel A. Moreles-Vazquez.


## High-performance computing: LANCAD / Yoltla

Compilation and SLURM submission scripts for the Yoltla GPU
cluster are available in [scripts/lancad](scripts/lancad/README.md).
