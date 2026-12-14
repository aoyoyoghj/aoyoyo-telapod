#!/usr/bin/env bash
set -euo pipefail

TELA_MODELS_DIR="${TELA_MODELS:-/workspace/tela_models}"
QUANT_DIT="${TELA_QUANT_DIT:-nvfp4a8}"
QUANT_TEXT="${TELA_QUANT_TEXT:-nvfp4}"
QUANT_VAE="${TELA_QUANT_VAE:-int8}"
AUTO_QUANTIZE="${TELA_AUTO_QUANTIZE:-true}"

echo "============================================================"
echo "  Aoyoyo TelaPod — Bare-Metal C++/CUDA MiniMax-H3 Worker"
echo "============================================================"
echo "[boot] TELA_MODELS=${TELA_MODELS_DIR}"
echo "[boot] MODELS=${MODELS:-h3core,aoyoyoh3}"
echo "[boot] QUANT: dit=${QUANT_DIT} text=${QUANT_TEXT} vae=${QUANT_VAE} auto_quantize=${AUTO_QUANTIZE}"
echo "[boot] START_SERVER=${START_SERVER:-true} PORT=${TELA_PORT:-8765}"

mkdir -p "${TELA_MODELS_DIR}" /workspace/outputs /workspace/inputs /workspace/tela_work

# Ensure non-interactive & interactive SSH sessions always inherit TELA_MODELS
if grep -q '^TELA_MODELS=' /etc/environment 2>/dev/null; then
    sed -i "s|^TELA_MODELS=.*|TELA_MODELS=${TELA_MODELS_DIR}|" /etc/environment
else
    echo "TELA_MODELS=${TELA_MODELS_DIR}" >> /etc/environment
fi
printf 'export TELA_MODELS="%s"\n' "${TELA_MODELS_DIR}" > /etc/profile.d/tela_env.sh
chmod 644 /etc/profile.d/tela_env.sh
export TELA_MODELS="${TELA_MODELS_DIR}"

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

# 3. Atomic model download (blocks before server so checkpoints exist)
if [[ -n "${MODELS:-}" ]]; then
    echo "[boot] Downloading model packs: ${MODELS}"
    python3 /opt/aoyoyo-tela/scripts/download_models.py \
        --models "${MODELS}" \
        --models-dir "${TELA_MODELS_DIR}"
fi

# 4. Auto-quantize Aoyoyo H3 v2 INT8 -> Blackwell NVFP4 if requested and missing
INT8_CKPT="${TELA_MODELS_DIR}/diffusion_models/aoyoyo_h3_v2_int8.safetensors"
NVFP4_CKPT="${TELA_MODELS_DIR}/diffusion_models/aoyoyo_h3_v2_nvfp4.safetensors"

if [[ "${AUTO_QUANTIZE}" == "true" ]] && [[ "${QUANT_DIT}" == "nvfp4" || "${QUANT_DIT}" == "nvfp4a8" ]]; then
    if [[ ! -f "${NVFP4_CKPT}" ]] && [[ -f "${INT8_CKPT}" ]]; then
        echo "[boot] Quantizing aoyoyo_h3_v2_int8.safetensors -> aoyoyo_h3_v2_nvfp4.safetensors (Blackwell NVFP4)..."
        python3 -c '
import json, pathlib
p = pathlib.Path("/tmp/aoyoyo_telapod_models_status.json")
st = json.loads(p.read_text()) if p.exists() else {}
st["status"] = "quantizing_nvfp4"
p.write_text(json.dumps(st, indent=2))
' || true
        TMP_NVFP4="${NVFP4_CKPT}.quantizing"
        rm -f "${TMP_NVFP4}"
        if tela quantize --format nvfp4 --in "${INT8_CKPT}" -o "${TMP_NVFP4}"; then
            mv -f "${TMP_NVFP4}" "${NVFP4_CKPT}"
            echo "[boot] NVFP4 READY: $(du -h "${NVFP4_CKPT}" | cut -f1)"
            python3 -c '
import json, pathlib
p = pathlib.Path("/tmp/aoyoyo_telapod_models_status.json")
st = json.loads(p.read_text()) if p.exists() else {}
st["status"] = "ready"
st["nvfp4_ready"] = True
p.write_text(json.dumps(st, indent=2))
' || true
        else
            rm -f "${TMP_NVFP4}"
            echo "[boot] WARN: tela quantize NVFP4 failed; falling back to INT8."
            QUANT_DIT="int8"
            python3 -c '
import json, pathlib
p = pathlib.Path("/tmp/aoyoyo_telapod_models_status.json")
st = json.loads(p.read_text()) if p.exists() else {}
st["status"] = "ready"
st["nvfp4_ready"] = False
p.write_text(json.dumps(st, indent=2))
' || true
        fi
    elif [[ -f "${NVFP4_CKPT}" ]]; then
        echo "[boot] NVFP4 checkpoint already exists: ${NVFP4_CKPT}"
    fi
fi

# 5. Launch tela serve (OpenAI-compatible /v1/* HTTP API) or stay idle for SSH CLI benchmark
if [[ "${START_SERVER:-true}" == "true" ]]; then
    if [[ "${QUANT_DIT}" == "int8" ]]; then
        DEFAULT_CKPT="aoyoyo_h3_v2_int8.safetensors"
    else
        DEFAULT_CKPT="aoyoyo_h3_v2_nvfp4.safetensors"
    fi
    CKPT="${TELA_CHECKPOINT:-${DEFAULT_CKPT}}"
    CKPT_PATH="${TELA_MODELS_DIR}/diffusion_models/${CKPT}"

    if [[ ! -f "${CKPT_PATH}" ]]; then
        if [[ -f "${TELA_MODELS_DIR}/diffusion_models/${DEFAULT_CKPT}" ]]; then
            CKPT="${DEFAULT_CKPT}"
            CKPT_PATH="${TELA_MODELS_DIR}/diffusion_models/${CKPT}"
        else
            echo "[boot] WARN: Checkpoint ${CKPT_PATH} not found; checking any .safetensors in diffusion_models..."
            FIRST_CKPT="$(ls -1 "${TELA_MODELS_DIR}/diffusion_models"/*.safetensors 2>/dev/null | head -n 1 || true)"
            if [[ -n "${FIRST_CKPT}" ]]; then
                CKPT="$(basename "${FIRST_CKPT}")"
                echo "[boot] Fallback checkpoint: ${CKPT}"
            else
                echo "[boot] ERROR: No diffusion checkpoint found. Dropping to sleep loop for SSH debugging."
                exec tail -f /dev/null
            fi
        fi
    fi

    echo "[boot] Starting tela serve on 0.0.0.0:${TELA_PORT:-8765} with checkpoint=${CKPT} (dit=${QUANT_DIT}, text=${QUANT_TEXT}, vae=${QUANT_VAE})"
    # shellcheck disable=SC2086
    exec tela serve \
        --checkpoint "${CKPT}" \
        --quant "dit=${QUANT_DIT}" --quant "text=${QUANT_TEXT}" --quant "vae-video-dec=${QUANT_VAE}" \
        --listen "0.0.0.0:${TELA_PORT:-8765}" \
        --work-dir /workspace/tela_work \
        --allow-local-paths \
        ${TELA_EXTRA_ARGS:-}
else
    echo "[boot] START_SERVER=false -> Ready for SSH / CLI benchmark (python3 /opt/aoyoyo-tela/scripts/bench_tela.py)."
    exec tail -f /dev/null
fi
