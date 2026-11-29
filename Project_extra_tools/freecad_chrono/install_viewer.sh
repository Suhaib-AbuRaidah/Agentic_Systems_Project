#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
articraft_venv=$(uv run --no-sync python -c '
import sys
if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
    sys.exit("Run this installer in the Articraft CPython 3.12 uv environment.")
print(sys.prefix)
')

chrono_prefix="$articraft_venv/opt/articraft-chrono"
viewer_lib="$articraft_venv/opt/articraft-chrono-viewer/lib"
if [[ ! -f "$chrono_prefix/lib/libChrono_core.so" ]]; then
    echo "Install the native runtimes with bash Project_extra_tools/freecad_chrono/install_native.sh." >&2
    exit 1
fi

build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
cd "$build_dir"
apt-get download libirrlicht-dev libirrlicht1.8
for package in libirrlicht*.deb; do
    dpkg-deb -x "$package" deps
done
git clone --quiet --depth 1 --filter=blob:none --sparse --branch 10.0.0 \
    https://github.com/projectchrono/chrono.git source
git -C source sparse-checkout set src/chrono_irrlicht src/chrono_swig
ln -s "$chrono_prefix/include/chrono" source/src/chrono

compiler=${CXX:-g++}
irrlicht_include="$build_dir/deps/usr/include/irrlicht"
irrlicht_lib="$build_dir/deps/usr/lib/$("$compiler" -dumpmachine)"
chrono_source="$build_dir/source/src"
includes=(-I"$chrono_source" -I"$chrono_prefix/include" -I"$chrono_prefix/include/eigen3")
flags=(-std=c++17 -O1 -fPIC -fopenmp -DIGNORE_DEPRECATED_WARNING)
echo "Building Chrono's Irrlicht renderer and Python bindings."

swig -c++ -python -DCHRONO_IRRLICHT "${includes[@]}" -I"$irrlicht_include" \
    -outdir "$build_dir" -o wrapper.cpp \
    "$chrono_source/chrono_swig/chrono_python/ChModuleIrrlicht_python.i"
"$compiler" "${flags[@]}" "${includes[@]}" -isystem "$irrlicht_include" \
    -DCH_API_COMPILE_IRRLICHT -shared -Wl,-soname,libChrono_irrlicht.so \
    "$chrono_source"/chrono_irrlicht/*.cpp -L"$chrono_prefix/lib" -lChrono_core \
    -L"$irrlicht_lib" -lIrrlicht -o libChrono_irrlicht.so
"$compiler" "${flags[@]}" "${includes[@]}" -I"$chrono_prefix/include/python3.12" \
    -isystem "$irrlicht_include" -shared wrapper.cpp -L"$build_dir" -lChrono_irrlicht \
    -L"$chrono_prefix/lib" -lChrono_core -L"$irrlicht_lib" -lIrrlicht -o _irrlicht.so

LD_LIBRARY_PATH="$build_dir:$irrlicht_lib:$chrono_prefix/lib" \
    "$chrono_prefix/bin/python" - "$build_dir" <<'PY'
import sys
import pychrono

pychrono.__path__.append(sys.argv[1])
from pychrono.irrlicht import ChVisualSystemIrrlicht
PY
install -D -m 755 libChrono_irrlicht.so "$viewer_lib/libChrono_irrlicht.so"
install -D -m 755 "$irrlicht_lib/libIrrlicht.so.1.8" "$viewer_lib/libIrrlicht.so.1.8"
install -D -m 755 _irrlicht.so "$viewer_lib/pychrono/_irrlicht.so"
install -D -m 644 irrlicht.py "$viewer_lib/pychrono/irrlicht.py"
echo "Installed the Chrono viewer in $viewer_lib."
