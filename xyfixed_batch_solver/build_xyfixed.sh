#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] Falló en la línea $LINENO." >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-xyfixed}"
CUDA_ARCH="${CUDA_ARCH:-native}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
EXE="$ROOT/bin/dgpubrain_anomdiff8_unit_mass_xyfixed"

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

command -v cmake >/dev/null || fail "No se encontró cmake."
command -v nvcc >/dev/null || fail "No se encontró nvcc en PATH."

[[ -f "$ROOT/include/num/Tensor.hpp" ]] || fail \
    "No se encontró $ROOT/include/num/Tensor.hpp"
[[ -f "$ROOT/include/num/Matrices2.hpp" ]] || fail \
    "No se encontró $ROOT/include/num/Matrices2.hpp"
[[ -f "$ROOT/include/utils/GNUplot.hpp" ]] || fail \
    "No se encontró $ROOT/include/utils/GNUplot.hpp"

echo "======================================================================"
echo "Compilación del solver batch corregido x/y"
echo "Proyecto      : $ROOT"
echo "Fuente        : $SCRIPT_DIR/q_kernels_pl_explicit8_unit_mass_xyfixed.cu"
echo "Build         : $BUILD_DIR"
echo "Arquitectura  : $CUDA_ARCH"
echo "Tipo          : $BUILD_TYPE"
echo "Ejecutable    : $EXE"
echo "======================================================================"

cmake \
    -S "$SCRIPT_DIR" \
    -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DDGPU_ROOT="$ROOT" \
    -DDGPU_CUDA_ARCHITECTURES="$CUDA_ARCH"

cmake --build "$BUILD_DIR" -j"$(nproc)"

[[ -x "$EXE" ]] || fail "No se generó $EXE"

HELP="$("$EXE" --help 2>&1 || true)"
grep -q -- '--deltas' <<<"$HELP" || fail "El ejecutable no contiene --deltas."
grep -q -- '--output' <<<"$HELP" || fail "El ejecutable no contiene --output."
grep -q -- '--moments-only' <<<"$HELP" || fail \
    "El ejecutable no contiene --moments-only."

echo
echo "[OK] Compilación terminada:"
echo "  $EXE"
echo
echo "[OK] Opciones batch verificadas:"
grep -E -- '--deltas|--output|--moments-only' <<<"$HELP"
