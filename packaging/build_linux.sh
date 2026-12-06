#!/usr/bin/env bash
set -euo pipefail

# Builds DanSim on Linux (x86_64 / arm64) and packages into .deb and .tar.gz
VERSION="${DANSIM_VERSION:-0.5.0}"
ARCH="$(dpkg --print-architecture 2>/dev/null || uname -m)"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build_linux"
STAGE_DIR="${ROOT_DIR}/build_deb_stage"
OUT_DEB="${ROOT_DIR}/DanSim-v${VERSION}-Linux-${ARCH}.deb"
OUT_TAR="${ROOT_DIR}/DanSim-v${VERSION}-Linux-${ARCH}.tar.gz"

echo "[1/3] Configuring & building DanSim for Linux (${ARCH})..."
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DDANSIM_ENABLE_MLX=OFF
cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo "[2/3] Staging Linux installation tree..."
rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/DEBIAN"
mkdir -p "${STAGE_DIR}/usr/local/bin"
mkdir -p "${STAGE_DIR}/usr/local/share/dansim/python"
mkdir -p "${STAGE_DIR}/usr/local/share/dansim/examples"
mkdir -p "${STAGE_DIR}/usr/local/share/dansim/ui"
mkdir -p "${STAGE_DIR}/usr/share/applications"

cp "${BUILD_DIR}/dansim" "${STAGE_DIR}/usr/local/bin/dansim"
chmod +x "${STAGE_DIR}/usr/local/bin/dansim"
cp "${ROOT_DIR}/python/dansim_bridge.py" "${STAGE_DIR}/usr/local/share/dansim/python/"
cp "${ROOT_DIR}/examples/"* "${STAGE_DIR}/usr/local/share/dansim/examples/"
cp "${ROOT_DIR}/ui/"* "${STAGE_DIR}/usr/local/share/dansim/ui/"

cat <<'EOF' > "${STAGE_DIR}/usr/local/bin/dansim-studio"
#!/usr/bin/env bash
exec python3 /usr/local/share/dansim/ui/server.py "$@"
EOF
chmod +x "${STAGE_DIR}/usr/local/bin/dansim-studio"

cat <<'EOF' > "${STAGE_DIR}/usr/share/applications/dansim.desktop"
[Desktop Entry]
Type=Application
Name=DanSim Studio
Comment=Training-Free Neural Architecture Simulator & Debugger by Danson Marketing
Exec=/usr/local/bin/dansim-studio
Terminal=false
Categories=Development;Science;
EOF

cat <<EOF > "${STAGE_DIR}/DEBIAN/control"
Package: dansim
Version: ${VERSION}
Section: devel
Priority: optional
Architecture: ${ARCH}
Maintainer: Danial Ahmed (Danson Marketing)
Depends: python3
Description: Training-Free Neural Architecture Simulator & Explainable Debugger
 Native C++20 engine for symbolic FLOPs/memory analysis, signal propagation,
 attention health diagnostics, and explainable PyTorch architecture debugging.
EOF

echo "[3/3] Creating Linux packages..."
if command -v dpkg-deb >/dev/null 2>&1; then
    dpkg-deb --build "${STAGE_DIR}" "${OUT_DEB}"
    echo "  Created Debian/Ubuntu installer: ${OUT_DEB}"
fi

tar -czf "${OUT_TAR}" -C "${STAGE_DIR}/usr/local" bin share
echo "  Created portable Linux archive:  ${OUT_TAR}"

rm -rf "${STAGE_DIR}"
echo "Done!"
