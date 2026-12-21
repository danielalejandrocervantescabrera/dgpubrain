# Solver batch corregido x/y

Este paquete se construyó directamente a partir de
`q_kernels_pl_explicit8_unit_mass.cu`, el código utilizado en las campañas.

## Correcciones

- `E/W` utiliza vecinos `k+1` y `k-1`, correspondientes a la dirección `x`.
- `N/S` utiliza vecinos `l+1` y `l-1`, correspondientes a la dirección `y`.
- Los promedios armónicos `kE`, `kW`, `kN` y `kS` usan las mismas caras.
- La exportación volumétrica utiliza las `K x L x M` celdas físicas y el
  desplazamiento `+1` de la capa fantasma.
- La opción `--moments-only` evita reconstruir y escribir volúmenes durante
  las campañas por lotes.

El cierre absorbente con elementos fantasma exteriores en cero no se cambió.

## Instalación en el proyecto

Desde la raíz de DGPUBrain:

```bash
unzip ~/Downloads/xyfixed_batch_solver.zip -d xyfixed_batch_solver
chmod +x xyfixed_batch_solver/build_xyfixed.sh
./xyfixed_batch_solver/build_xyfixed.sh
```

El ejecutable se genera en:

```text
bin/dgpubrain_anomdiff8_unit_mass_xyfixed
```

## Arquitectura CUDA

Por defecto se usa la GPU local:

```bash
CUDA_ARCH=native ./xyfixed_batch_solver/build_xyfixed.sh
```

Para una RTX 3060:

```bash
CUDA_ARCH=86 ./xyfixed_batch_solver/build_xyfixed.sh
```

Para compilar varias arquitecturas con un toolkit que todavía las soporte:

```bash
CUDA_ARCH='61;86' ./xyfixed_batch_solver/build_xyfixed.sh
```

## Verificación

```bash
bin/dgpubrain_anomdiff8_unit_mass_xyfixed --help |
grep -E -- '--deltas|--output|--moments-only'
```

## Campaña real en 100^3

```bash
SOLVER="$PWD/bin/dgpubrain_anomdiff8_unit_mass_xyfixed" \
OVERWRITE=1 \
./run_xyfix_real500_T002_final.sh
```
