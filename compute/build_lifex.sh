#!/usr/bin/env bash
set -euo pipefail

rm -rf /opt/lifex-src /tmp/lifex-build /opt/lifex
git clone --depth 1 --branch v2.1.0 https://gitlab.com/lifex/lifex-public.git /opt/lifex-src

# Locate deal.II installation inside dealii/dealii base image
DEAL_DIR="${DEAL_II_DIR:-}"
if [ -z "$DEAL_DIR" ]; then
  for cand in /usr/local /opt/dealii /usr; do
    if [ -f "$cand/lib/cmake/deal.II/deal.IIConfig.cmake" ] || [ -f "$cand/share/deal.II/macros/macro_deal_ii_initialize_cached_variables.cmake" ]; then
      DEAL_DIR="$cand"
      break
    fi
  done
fi
if [ -z "$DEAL_DIR" ]; then
  CFG_PATH=$(find / -maxdepth 5 -name "deal.IIConfig.cmake" 2>/dev/null | head -n 1 || true)
  if [ -n "$CFG_PATH" ]; then
    DEAL_DIR=$(dirname "$(dirname "$(dirname "$(dirname "$CFG_PATH")")")")
  fi
fi
echo "Detected DEAL_II_DIR=${DEAL_DIR}"

mkdir -p /tmp/lifex-build
cd /tmp/lifex-build

# Build genuine lifeX core + ALE + RIIS + FluidDynamics shared libraries
# Use parallel OpenMPI HDF5 matching deal.II's parallel HDF5 headers
cmake -GNinja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/opt/lifex \
  -DDEAL_II_DIR="${DEAL_DIR}" \
  -DLIFEX_DIM=3 \
  -DLIN_ALG=Trilinos \
  -DHDF5_PREFER_PARALLEL=ON \
  -DHDF5_C_COMPILER_EXECUTABLE=/usr/bin/h5pcc \
  -DCMAKE_CONFIGURE_APPIMAGE=OFF \
  /opt/lifex-src

# Build core + FluidDynamics (which transitively builds ALE + RIIS shared libraries)
ninja -j6 core physics_fluiddynamics

mkdir -p /opt/lifex/lib /opt/lifex/bin /opt/lifex/include
cp -a /tmp/lifex-build/lib/liblifex_*.so* /opt/lifex/lib/
cp -a /opt/lifex-src/source /opt/lifex/include/source
cp -a /opt/lifex-src/VERSION_lifex /opt/lifex/VERSION_lifex
echo "${DEAL_DIR}" > /opt/lifex/DEAL_II_DIR.txt

rm -rf /opt/lifex-src /tmp/lifex-build
echo "lifeX $(cat /opt/lifex/VERSION_lifex) installed cleanly to /opt/lifex!"
ls -lh /opt/lifex/lib/
