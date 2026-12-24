#!/data/data/com.termux/files/usr/bin/bash
# ==============================================================================
# MorbLM v2.0 Mobile AI Chat — Termux Installer for Samsung Galaxy S26 Ultra (12 GB RAM)
# ==============================================================================
# Sets up:
#   1. Termux system packages (python, git, ffmpeg, sqlite, libjpeg-turbo, etc.)
#   2. Python packages for MorbLM v2.0 organs (zero FastAPI/uvicorn needed!)
#   3. Offline ZSU Statutes SQLite FTS5 database via build_zsu_statutes_db.py --fetch-rada
#   4. ~/bin/morblm-start launcher (12 GB mobile RAM hygiene + optional --lan for Fasolka/Tailscale)
#   5. Ready-to-run llama-server commands for Gemma 3 4B Q4_K_M & Lapa LLM 12B IQ3_XS
# ==============================================================================

set -euo pipefail

REPO_URL="${MORBLM_REPO_URL:-https://github.com/tspitbull1/morblm-evolution-stage0.git}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -f "${SCRIPT_DIR}/../mobile_app/backend/server.py" ]]; then
    MORBLM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
    MORBLM_DIR="${MORBLM_DIR:-$HOME/morblm-evolution-stage0}"
fi

DATA_DIR="${MORBLM_MOBILE_DATA_DIR:-$HOME/CGE_DATA/mobile_chat}"
MODELS_DIR="${CGE_DATA_DIR:-$HOME/CGE_DATA}/models"

echo "=================================================================="
echo "  MorbLM v2.0 Mobile AI Chat — S26 Ultra (12GB) Termux Setup"
echo "=================================================================="
echo "Repository dir : ${MORBLM_DIR}"
echo "Data dir       : ${DATA_DIR}"
echo "Models dir     : ${MODELS_DIR}"
echo ""

# ------------------------------------------------------------------------------
# 1. Termux system packages
# ------------------------------------------------------------------------------
if command -v pkg >/dev/null 2>&1; then
    echo "[1/5] Updating Termux packages and installing core dependencies..."
    pkg update -y && pkg upgrade -y
    pkg install -y \
        python \
        git \
        ffmpeg \
        sqlite \
        libjpeg-turbo \
        libpng \
        zlib \
        clang \
        cmake
    # Install prebuilt ARM64 Termux wheels where available to avoid long native builds
    pkg install -y python-numpy python-pillow 2>/dev/null || true
    pkg install -y opencv-python 2>/dev/null || true
else
    echo "[1/5] WARNING: 'pkg' not found (non-Termux environment). Skipping Termux pkg install."
fi

# ------------------------------------------------------------------------------
# 2. Clone or update MorbLM repository
# ------------------------------------------------------------------------------
if [[ ! -d "${MORBLM_DIR}/.git" && ! -f "${MORBLM_DIR}/mobile_app/backend/server.py" ]]; then
    echo "[2/5] Cloning MorbLM repository (branch ${MORBLM_BRANCH:-feat/morblm-mobile-app}) into ${MORBLM_DIR}..."
    git clone --depth 1 -b "${MORBLM_BRANCH:-feat/morblm-mobile-app}" "${REPO_URL}" "${MORBLM_DIR}"
else
    echo "[2/5] Using existing MorbLM repository at ${MORBLM_DIR}"
fi

cd "${MORBLM_DIR}"

# ------------------------------------------------------------------------------
# 3. Python dependencies (pure stdlib HTTP server + document/vision organs)
# ------------------------------------------------------------------------------
echo "[3/5] Installing Python dependencies..."
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-cache-dir \
    python-docx \
    openpyxl \
    pypdf

# Install pillow/numpy via pip only if Termux prebuilt packages were not already installed
python -c "import PIL" 2>/dev/null || python -m pip install --no-cache-dir pillow
python -c "import numpy" 2>/dev/null || python -m pip install --no-cache-dir --only-binary=:all: numpy || true

# OpenCV is strictly optional (FFmpeg handles video decoding/keyframes on Termux ARM64).
# Never build opencv from source on Android; only accept a prebuilt wheel if one exists.
python -c "import cv2" 2>/dev/null || python -m pip install --no-cache-dir --only-binary=:all: opencv-python-headless 2>/dev/null || \
    echo "NOTE: cv2 not installed (optional — FFmpeg handles video analysis cleanly on Termux ARM64)."

# ------------------------------------------------------------------------------
# 4. Build Offline ZSU Statutes SQLite FTS5 Knowledge Base
# ------------------------------------------------------------------------------
echo "[4/5] Building Offline ZSU Statutes FTS5 KB (with Rada fetch + offline fallback)..."
mkdir -p "${DATA_DIR}" "${MODELS_DIR}"
python scripts/build_zsu_statutes_db.py --fetch-rada --verify

# ------------------------------------------------------------------------------
# 5. Create ~/bin/morblm-start launcher
# ------------------------------------------------------------------------------
echo "[5/5] Creating executable launcher at $HOME/bin/morblm-start..."
mkdir -p "$HOME/bin"

cat > "$HOME/bin/morblm-start" <<EOF
#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

export MORBLM_MOBILE_DATA_DIR="\${MORBLM_MOBILE_DATA_DIR:-${DATA_DIR}}"
export CGE_DATA_DIR="\${CGE_DATA_DIR:-$HOME/CGE_DATA}"

# Connect automatically to local llama-server if running on port 8080
if [[ -z "\${MORBLM_OPENAI_URL:-}" ]]; then
    if command -v curl >/dev/null 2>&1 && curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; then
        export MORBLM_OPENAI_URL="http://127.0.0.1:8080"
    fi
fi

cd "${MORBLM_DIR}"
echo "Starting MorbLM v2.0 Mobile AI Chat (S26 Ultra --mobile-12gb mode)..."
echo "Open in browser or MorbLM APK: http://127.0.0.1:8765"
echo "Tip: Pass --lan to expose on Wi-Fi / Tailscale / Fasolka LAN (0.0.0.0:8765)"
exec python -m mobile_app.backend.server --mobile-12gb --port 8765 "\$@"
EOF

chmod +x "$HOME/bin/morblm-start"

# Ensure ~/bin is in PATH for future Termux shells
if [[ -f "$HOME/.bashrc" ]]; then
    grep -q 'export PATH="$HOME/bin:$PATH"' "$HOME/.bashrc" || echo 'export PATH="$HOME/bin:$PATH"' >> "$HOME/.bashrc"
else
    echo 'export PATH="$HOME/bin:$PATH"' > "$HOME/.bashrc"
fi

echo ""
echo "=================================================================="
echo "  MorbLM v2.0 Mobile AI Chat installed successfully!"
echo "=================================================================="
echo ""
echo "Start MorbLM backend (Tier-0 ZSU/Docs/Vision/Video + PWA UI):"
echo "  ~/bin/morblm-start"
echo "  # Or for LAN / Tailscale access:"
echo "  ~/bin/morblm-start --lan"
echo ""
echo "------------------------------------------------------------------"
echo "Optional Tier-1 Local LLM (llama.cpp llama-server on S26 Ultra 12GB)"
echo "------------------------------------------------------------------"
echo ""
echo "Option A — Gemma 3 4B Q4_K_M (~3.2 GB RAM, fast 16K context):"
echo "  llama-server \\"
echo "    -m \"${MODELS_DIR}/gemma-3-4b-it-Q4_K_M.gguf\" \\"
echo "    --host 127.0.0.1 --port 8080 \\"
echo "    --ctx-size 16384 --threads 6 --batch-size 512 --mlock"
echo "  # Then start MorbLM with:"
echo "  MORBLM_OPENAI_URL=http://127.0.0.1:8080 MORBLM_TIER1_MODEL=gemma-3-4b-it ~/bin/morblm-start"
echo ""
echo "Option B — Lapa LLM 12B IQ3_XS (~5.8 GB RAM, best Ukrainian, 4K context):"
echo "  llama-server \\"
echo "    -m \"${MODELS_DIR}/lapa-v0.1.2-instruct-IQ3_XS.gguf\" \\"
echo "    --host 127.0.0.1 --port 8080 \\"
echo "    --ctx-size 4096 --threads 6 --batch-size 256 --cache-type-k q8_0 --cache-type-v q8_0"
echo "  # Then start MorbLM with:"
echo "  MORBLM_OPENAI_URL=http://127.0.0.1:8080 MORBLM_TIER1_MODEL=lapa-12b ~/bin/morblm-start"
echo ""
echo "Tip: Run 'termux-setup-storage' once to grant Termux access to Android Downloads/Photos."
