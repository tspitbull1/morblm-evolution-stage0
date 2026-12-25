#!/usr/bin/env bash
# ==============================================================================
# MorbLM v2.0 One-Command LLM + Mobile Chat Launcher (Termux / Linux)
# ==============================================================================
# Usage:
#   morblm-start-llm              # Gemma 3 4B Q4_K_M (2.49 GB, fast, 16K ctx) [default]
#   morblm-start-llm gemma        # Same as above
#   morblm-start-llm lapa         # Lapa LLM v0.1.2 12B Q4_K_S (6.94 GB, best Ukrainian, 4K ctx)
#   morblm-start-llm /path/to.gguf
#   morblm-start-llm gemma --lan  # Expose MorbLM on Wi-Fi / Tailscale (0.0.0.0:8765)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/../mobile_app/backend/server.py" ]]; then
    MORBLM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
    MORBLM_DIR="${MORBLM_DIR:-$HOME/morblm-evolution-stage0}"
fi

DATA_DIR="${MORBLM_MOBILE_DATA_DIR:-$HOME/CGE_DATA/mobile_chat}"
MODELS_DIR="${CGE_DATA_DIR:-$HOME/CGE_DATA}/models"
LLAMA_PORT="${MORBLM_LLAMA_PORT:-8080}"
MORBLM_PORT="${MORBLM_PORT:-8765}"
THREADS="${MORBLM_LLAMA_THREADS:-6}"

MODEL_CHOICE="gemma"
EXTRA_SERVER_ARGS=()

for arg in "$@"; do
    case "$arg" in
        gemma|gemma3|gemma-3-4b)
            MODEL_CHOICE="gemma"
            ;;
        lapa|lapa12b|lapa-12b)
            MODEL_CHOICE="lapa"
            ;;
        -h|--help)
            echo "Використання: morblm-start-llm [gemma | lapa | /шлях/до/моделі.gguf] [--lan]"
            echo ""
            echo "  gemma  — Gemma 3 4B Q4_K_M (2.49 ГБ, ~3.2 ГБ RAM, 16K контекст) [за замовчуванням]"
            echo "  lapa   — Lapa LLM 12B Q4_K_S (6.94 ГБ, найкраща українська, 4K контекст)"
            echo "  --lan  — Відкрити MorbLM Chat по Wi-Fi / Tailscale (0.0.0.0:${MORBLM_PORT})"
            exit 0
            ;;
        --*)
            EXTRA_SERVER_ARGS+=("$arg")
            ;;
        *.gguf)
            MODEL_CHOICE="$arg"
            ;;
        *)
            EXTRA_SERVER_ARGS+=("$arg")
            ;;
    esac
done

mkdir -p "${DATA_DIR}" "${MODELS_DIR}"

# ------------------------------------------------------------------------------
# 1. Ensure llama-server & curl are installed
# ------------------------------------------------------------------------------
if ! command -v llama-server >/dev/null 2>&1; then
    if command -v pkg >/dev/null 2>&1; then
        echo "[1/3] Встановлюю llama-cpp та curl у Termux..."
        pkg update -y
        pkg install -y llama-cpp curl
    else
        echo "ПОМИЛКА: 'llama-server' не знайдено в PATH. Встановіть llama.cpp (напр. 'pkg install llama-cpp')."
        exit 1
    fi
fi

# ------------------------------------------------------------------------------
# 2. Resolve & download selected GGUF model (resumable via curl -C -)
# ------------------------------------------------------------------------------
LLAMA_EXTRA_FLAGS=()

if [[ "${MODEL_CHOICE}" == "gemma" ]]; then
    MODEL_NAME="gemma-3-4b-it"
    MODEL_FILE="${MODELS_DIR}/gemma-3-4b-it-Q4_K_M.gguf"
    MODEL_URL="https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf"
    CTX_SIZE="${MORBLM_TIER1_CTX:-16384}"
    LLAMA_EXTRA_FLAGS=(--batch-size 512)
elif [[ "${MODEL_CHOICE}" == "lapa" ]]; then
    MODEL_NAME="lapa-v0.1.2-12b"
    MODEL_FILE="${MODELS_DIR}/lapa-v0.1.2-instruct-Q4_K_S.gguf"
    MODEL_URL="https://huggingface.co/lapa-llm/lapa-v0.1.2-instruct-GGUF/resolve/main/lapa-v0.1.2-instruct-Q4_K_S.gguf"
    CTX_SIZE="${MORBLM_TIER1_CTX:-4096}"
    LLAMA_EXTRA_FLAGS=(--batch-size 256 --cache-type-k q8_0 --cache-type-v q8_0)
else
    MODEL_FILE="${MODEL_CHOICE}"
    MODEL_NAME="$(basename "${MODEL_FILE}" .gguf)"
    MODEL_URL=""
    CTX_SIZE="${MORBLM_TIER1_CTX:-4096}"
    LLAMA_EXTRA_FLAGS=(--batch-size 256)
fi

if [[ ! -s "${MODEL_FILE}" ]]; then
    if [[ -z "${MODEL_URL}" ]]; then
        echo "ПОМИЛКА: файл моделі не знайдено: ${MODEL_FILE}"
        exit 1
    fi
    echo "[2/3] Завантажую ${MODEL_NAME} у ${MODEL_FILE}..."
    echo "      (Підтримує докачку: якщо перерветься — просто повторіть команду.)"
    curl -fL -C - --progress-bar -o "${MODEL_FILE}.part" "${MODEL_URL}"
    mv "${MODEL_FILE}.part" "${MODEL_FILE}"
    echo "      Завантаження завершено!"
else
    echo "[2/3] Використовую локальну модель: ${MODEL_FILE}"
fi

# ------------------------------------------------------------------------------
# 3. Start llama-server in background (with clean shutdown on Ctrl+C)
# ------------------------------------------------------------------------------
LLAMA_PID=""
LLAMA_LOG="${DATA_DIR}/llama-server.log"

cleanup() {
    if [[ -n "${LLAMA_PID}" ]] && kill -0 "${LLAMA_PID}" 2>/dev/null; then
        echo ""
        echo "Зупиняю llama-server (PID ${LLAMA_PID})..."
        kill "${LLAMA_PID}" 2>/dev/null || true
        wait "${LLAMA_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if curl -sf "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
    echo "[3/3] llama-server уже працює на порту ${LLAMA_PORT} — підключаюсь до нього."
else
    echo "[3/3] Запускаю llama-server (${MODEL_NAME}, ctx=${CTX_SIZE}, threads=${THREADS})..."
    llama-server \
        -m "${MODEL_FILE}" \
        --host 127.0.0.1 \
        --port "${LLAMA_PORT}" \
        --ctx-size "${CTX_SIZE}" \
        --threads "${THREADS}" \
        "${LLAMA_EXTRA_FLAGS[@]}" \
        >"${LLAMA_LOG}" 2>&1 &
    LLAMA_PID=$!

    echo -n "      Очікую завантаження моделі в RAM"
    READY=0
    for _ in $(seq 1 90); do
        if ! kill -0 "${LLAMA_PID}" 2>/dev/null; then
            echo ""
            echo "ПОМИЛКА: llama-server завершився передчасно. Останні рядки логу (${LLAMA_LOG}):"
            tail -n 25 "${LLAMA_LOG}" || true
            exit 1
        fi
        if curl -sf "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
            READY=1
            break
        fi
        echo -n "."
        sleep 1
    done
    echo ""
    if [[ "${READY}" -ne 1 ]]; then
        echo "ПОПЕРЕДЖЕННЯ: llama-server ще вантажиться (лог: ${LLAMA_LOG}). MorbLM підхопить його автоматично."
    else
        echo "      llama-server готовий на http://127.0.0.1:${LLAMA_PORT}!"
    fi
fi

# ------------------------------------------------------------------------------
# 4. Launch MorbLM v2.0 Mobile Chat Server connected to llama-server
# ------------------------------------------------------------------------------
export MORBLM_MOBILE_DATA_DIR="${DATA_DIR}"
export CGE_DATA_DIR="${CGE_DATA_DIR:-$HOME/CGE_DATA}"
export MORBLM_OPENAI_URL="http://127.0.0.1:${LLAMA_PORT}"
export MORBLM_TIER1_MODEL="${MODEL_NAME}"
export MORBLM_TIER1_CTX="${CTX_SIZE}"

cd "${MORBLM_DIR}"
echo ""
echo "=================================================================="
echo "  MorbLM v2.0 + ${MODEL_NAME} запущено!"
echo "  Відкрий додаток MorbLM Chat (http://127.0.0.1:${MORBLM_PORT})"
echo "  Зупинити обидва сервери: Ctrl+C"
echo "=================================================================="
python -m mobile_app.backend.server --mobile-12gb --port "${MORBLM_PORT}" "${EXTRA_SERVER_ARGS[@]}"
