#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
venv=$(uv run --no-sync python -c '
import sys
if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
    sys.exit("This native build needs the Articraft uv environment on CPython 3.12.")
print(sys.prefix)
')

install_native() {
    local prefix="$venv/opt/articraft-$1"
    local action=create
    shift
    if [[ -d "$prefix/conda-meta" ]]; then
        action=install
    fi
    conda "$action" --yes --prefix "$prefix" --override-channels -c conda-forge 'python=3.12' "$@"
}

install_native freecad 'freecad=1.1.3=py312h76f9f69_0' 'viskores=*=cpu*'
install_native chrono 'pychrono=10.0.0=py312h3a49c4c_0' numpy
