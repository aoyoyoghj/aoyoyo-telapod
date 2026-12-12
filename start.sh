#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  Aoyoyo TelaPod — Bare-Metal C++/CUDA MiniMax-H3 Worker"
echo "============================================================"
echo "[boot] TELA_MODELS=${TELA_MODELS:-/workspace/tela_models}"
echo "[boot] MODELS=${MODELS:-h3core,aoyoyoh3}"
echo "[boot] START_SERVER=${START_SERVER:-true} PORT=${TELA_PORT:-8765}"

mkdir -p "${TELA_MODELS:-/workspace/tela_models}" /workspace/outputs /workspace/inputs

# 1. Setup RunPod SSH key if provided
if [[ -n "${PUBLIC_KEY:-}" ]]; then
    mkdir -p /root/.ssh
    chmod 700 /root/.ssh
    echo "${PUBLIC_KEY}" >> /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
fi
/usr/sbin/sshd || true

# 2. Hardware & tela diagnostics
echo "[boot] Running nvidia-smi & tela doctor..."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
tela doctor || true

# 3. Atomic model download (blocks before server if START_SERVER=true so checkpoint exists)
if [[ -n "${MODELS:-}" ]]; then
    echo "[boot] Downloading model packs: ${MODELS}"
    python3 /opt/aoyoyo-tela/scripts/download_models.py \
        --models "${MODELS}" \
        --models-dir "${TELA_MODELS:-/workspace/tela_models}"
fi

# 4. Launch tela serve (OpenAI-compatible /v1/* HTTP API) or stay idle for SSH CLI benchmark
if [[ "${START_SERVER:-true}" == "true" ]]; then
    CKPT="${TELA_CHECKPOINT:-aoyoyo_h3_v2_int8.safetensors}"
    CKPT_PATH="${TELA_MODELS:-/workspace/tela_models}/diffusion_models/${CKPT}"
    if [[ ! -f "${CKPT_PATH}" ]]; then
        echo "[boot] WARN: Checkpoint ${CKPT_PATH} not found; checking any .safetensors in diffusion_models..."
        FIRST_CKPT="$(ls -1 "${TELA_MODELS:-/workspace/tela_models}/diffusion_models"/*.safetensors 2>/dev/null | head -n 1 || true)"
        if [[ -n "${FIRST_CKPT}" ]]; then
            CKPT="$(basename "${FIRST_CKPT}")"
            echo "[boot] Fallback checkpoint: ${CKPT}"
        else
            echo "[boot] ERROR: No diffusion checkpoint found. Dropping to sleep loop for SSH debugging."
            exec tail -f /dev/null
        fi
    fi

    echo "[boot] Starting tela serve on 0.0.0.0:${TELA_PORT:-8765} with checkpoint=${CKPT}"
    # shellcheck disable=SC2086
    exec tela serve \
        --checkpoint "${CKPT}" \
        --quant dit=int8 --quant text=nvfp4 --quant vae-video-dec=int8 \
        --listen "0.0.0.0:${TELA_PORT:-8765}" \
        ${TELA_EXTRA_ARGS:-}
else
    echo "[boot] START_SERVER=false -> Ready for SSH / CLI benchmark (python3 /opt/aoyoyo-tela/scripts/bench_tela.py)."
    exec tail -f /dev/null
fi