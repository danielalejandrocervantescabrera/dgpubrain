#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOLVER="$ROOT/bin/dgpubrain_anomdiff8_unit_mass_xyfixed"
OUT="$ROOT/data/free_diffusion_example"

mkdir -p "$OUT"

N="${N:-31}"
CENTER=$((N / 2))

# Generate a central point source
echo "$CENTER $CENTER $CENTER 1" > "$OUT/deltas.dat"

# Run homogeneous free diffusion
"$SOLVER" \
    --bounds -1 1 -1 1 -1 1 \
    --grid "$N" "$N" "$N" \
    --diff 1.0 \
    --T 0.02 \
    --alpha 0.01 \
    --deltas "$OUT/deltas.dat" \
    --output "$OUT/moments.csv" \
    --output-dir "$OUT" \
    --run-name free_diffusion \
    --moments-only \
    --no-graph \
    --overwrite

echo "Results saved in $OUT/moments.csv"
