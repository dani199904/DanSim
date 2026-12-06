#!/usr/bin/env bash
set -euo pipefail

VERSION="${DANSIM_VERSION:-0.5.1}"
ARCH="$(uname -m)"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build_macos"
STAGE_DIR="${ROOT_DIR}/build_pkg_stage"
OUT_PKG="${ROOT_DIR}/DanSim-v${VERSION}-macOS-${ARCH}.pkg"

MLX_FLAG="OFF"
if [[ "${ARCH}" == "arm64" ]] && xcrun -sdk macosx metal --version >/dev/null 2>&1; then
echo "[Info] Apple Metal toolchain detected — enabling MLX Metal GPU backend."
MLX_FLAG="ON"
else
echo "[Info] Metal compiler not found — building Universal C++20 CPU backend."
fi

echo "[1/4] Configuring & building DanSim (MLX=${MLX_FLAG})..."
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
-DCMAKE_BUILD_TYPE=Release \
-DDANSIM_ENABLE_MLX="${MLX_FLAG}"
cmake --build "${BUILD_DIR}" -j"$(sysctl -n hw.ncpu)"

echo "[2/4] Staging CLI & shared assets..."
rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/usr/local/bin"
mkdir -p "${STAGE_DIR}/usr/local/share/dansim/python"
mkdir -p "${STAGE_DIR}/usr/local/share/dansim/examples"
mkdir -p "${STAGE_DIR}/usr/local/share/dansim/ui"
mkdir -p "${STAGE_DIR}/Applications/DanSim.app/Contents/MacOS"
mkdir -p "${STAGE_DIR}/Applications/DanSim.app/Contents/Resources"

cp "${BUILD_DIR}/dansim" "${STAGE_DIR}/usr/local/bin/dansim"
chmod +x "${STAGE_DIR}/usr/local/bin/dansim"

METALLIB_FILE="$(find "${BUILD_DIR}" -name "mlx.metallib" -print -quit 2>/dev/null || true)"
if [[ -n "${METALLIB_FILE}" && -f "${METALLIB_FILE}" ]]; then
echo "[Info] Found Metal library: ${METALLIB_FILE}"
cp "${METALLIB_FILE}" "${STAGE_DIR}/usr/local/bin/mlx.metallib"
cp "${METALLIB_FILE}" "${STAGE_DIR}/Applications/DanSim.app/Contents/MacOS/mlx.metallib"
else
echo "[Warn] mlx.metallib not found in ${BUILD_DIR}"
fi

cp "${ROOT_DIR}/python/dansim_bridge.py" "${STAGE_DIR}/usr/local/share/dansim/python/"
cp "${ROOT_DIR}/examples/"* "${STAGE_DIR}/usr/local/share/dansim/examples/"
cp "${ROOT_DIR}/ui/"* "${STAGE_DIR}/usr/local/share/dansim/ui/"

cat <<'EOF' > "${STAGE_DIR}/usr/local/bin/dansim-studio"
#!/usr/bin/env bash
exec python3 /usr/local/share/dansim/ui/server.py "$@"
