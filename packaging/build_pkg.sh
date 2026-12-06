#!/usr/bin/env bash
set -euo pipefail

# Builds DanSim for macOS (Apple Silicon / Intel) and creates a native .pkg installer
# Installs:
#   - /Applications/DanSim.app      (Click-to-launch app -> opens browser)
#   - /usr/local/bin/dansim         (Native C++20 / MLX Metal CLI engine)
#   - /usr/local/bin/dansim-studio  (CLI shortcut to open dashboard)
#   - /usr/local/share/dansim/      (UI, Python bridge, examples)

VERSION="${DANSIM_VERSION:-0.5.1}"
ARCH="$(uname -m)"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build_macos"
STAGE_DIR="${ROOT_DIR}/build_pkg_stage"
OUT_PKG="${ROOT_DIR}/DanSim-v${VERSION}-macOS-${ARCH}.pkg"

# Auto-detect whether Apple Metal compiler is available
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

# Copy mlx.metallib beside binary if MLX Metal was built
if [[ -f "${BUILD_DIR}/mlx.metallib" ]]; then
    cp "${BUILD_DIR}/mlx.metallib" "${STAGE_DIR}/usr/local/bin/mlx.metallib"
fi

cp "${ROOT_DIR}/python/dansim_bridge.py" "${STAGE_DIR}/usr/local/share/dansim/python/"
cp "${ROOT_DIR}/examples/"* "${STAGE_DIR}/usr/local/share/dansim/examples/"
cp "${ROOT_DIR}/ui/"* "${STAGE_DIR}/usr/local/share/dansim/ui/"

# Create CLI launcher `dansim-studio`
cat <<'EOF' > "${STAGE_DIR}/usr/local/bin/dansim-studio"
#!/usr/bin/env bash
exec python3 /usr/local/share/dansim/ui/server.py "$@"
EOF
chmod +x "${STAGE_DIR}/usr/local/bin/dansim-studio"

echo "[3/4] Creating /Applications/DanSim.app click-to-launch bundle..."
cat <<EOF > "${STAGE_DIR}/Applications/DanSim.app/Contents/Info.plist"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>DanSim</string>
    <key>CFBundleDisplayName</key>
    <string>DanSim Studio</string>
    <key>CFBundleIdentifier</key>
    <string>uk.co.dansonmarketing.dansim</string>
    <key>CFBundleVersion</key>
    <string>${VERSION}</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleExecutable</key>
    <string>DanSimLauncher</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>LSUIElement</key>
    <true/>
</dict>
</plist>
EOF

cat <<'EOF' > "${STAGE_DIR}/Applications/DanSim.app/Contents/MacOS/DanSimLauncher"
#!/usr/bin/env bash
# Find best Python 3 (preferring conda/miniforge/homebrew where PyTorch is usually installed)
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/miniconda3/bin:$HOME/miniforge3/bin:$HOME/anaconda3/bin:$HOME/.pyenv/shims:$PATH"

PYTHON_BIN=""
for cand in "$(command -v python3 2>/dev/null || true)" /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do
    if [[ -n "$cand" && -x "$cand" ]]; then
        if "$cand" -c "import torch" >/dev/null 2>&1; then
            PYTHON_BIN="$cand"
            break
        fi
        if [[ -z "$PYTHON_BIN" ]]; then
            PYTHON_BIN="$cand"
        fi
    fi
done

if [[ -z "$PYTHON_BIN" ]]; then
    osascript -e 'display dialog "Python 3 was not found. Please install Python 3 to run DanSim Studio." buttons {"OK"} with icon stop'
    exit 1
fi

LOG_FILE="/tmp/dansim_studio.log"
nohup "$PYTHON_BIN" /usr/local/share/dansim/ui/server.py >"$LOG_FILE" 2>&1 &
EOF
chmod +x "${STAGE_DIR}/Applications/DanSim.app/Contents/MacOS/DanSimLauncher"

echo "[4/4] Packaging native macOS installer: ${OUT_PKG}..."
pkgbuild \
    --root "${STAGE_DIR}" \
    --identifier "uk.co.dansonmarketing.dansim" \
    --version "${VERSION}" \
    --install-location "/" \
    "${OUT_PKG}"

rm -rf "${STAGE_DIR}"
echo "Done! Created: ${OUT_PKG}"
