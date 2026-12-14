# ==============================================================================
# Aoyoyo GHJ — RunPod TelaPod (Bare-Metal C++/CUDA MiniMax-H3 Benchmark & Worker)
# Zero-PyTorch, Zero-Volume, Blackwell RTX PRO 4500 (sm_120) Ready
# Ports:
#   8765 : tela serve (OpenAI-compatible /v1/* HTTP API)
#   22   : SSH (RunPod standard)
# ==============================================================================
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

LABEL org.opencontainers.image.title="Aoyoyo TelaPod"
LABEL org.opencontainers.image.description="Zero-PyTorch bare-metal C++/CUDA MiniMax-H3 (sfumato-ai/tela) worker & benchmark pod for RunPod Blackwell"
LABEL org.opencontainers.image.authors="Aoyoyo GHJ"

ARG TELA_VERSION=v0.5.20
ARG TELA_CUDA=cu128

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    TELA_MODELS=/workspace/tela_models \
    APP_DIR=/opt/aoyoyo-tela \
    MODELS="h3core,aoyoyoh3" \
    START_SERVER="true" \
    TELA_PORT="8765" \
    TELA_QUANT_DIT="nvfp4a8" \
    TELA_QUANT_TEXT="nvfp4" \
    TELA_QUANT_VAE="int8" \
    TELA_AUTO_QUANTIZE="true" \
    TELA_CHECKPOINT="aoyoyo_h3_v2_nvfp4.safetensors" \
    TELA_EXTRA_ARGS=""

# 1. Lightweight system tools (NO PyTorch / NO ComfyUI bloat)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv \
    curl wget aria2 jq ca-certificates tar \
    ffmpeg openssh-server tini procps htop \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/run/sshd

# Lightweight venv only for HF downloads & benchmark helper
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:/usr/local/bin:${PATH}"
RUN pip install --upgrade pip && \
    pip install huggingface_hub hf_transfer

# 2. Install official sfumato-ai/tela prebuilt Linux fatbin (sm_86/sm_89/sm_120)
RUN set -eux; \
    url="https://github.com/sfumato-ai/tela/releases/download/${TELA_VERSION}/tela-linux-x86_64-${TELA_CUDA}.tar.gz"; \
    curl -fsSL --retry 3 --retry-delay 2 "$url" -o /tmp/tela.tar.gz; \
    tar -xzf /tmp/tela.tar.gz -C /usr/local; \
    rm -f /tmp/tela.tar.gz; \
    chmod +x /usr/local/bin/tela; \
    /usr/local/bin/tela --help >/dev/null

# 3. Copy Aoyoyo TelaPod scripts
WORKDIR ${APP_DIR}
COPY scripts/download_models.py ${APP_DIR}/scripts/download_models.py
COPY scripts/bench_tela.py ${APP_DIR}/scripts/bench_tela.py
COPY start.sh ${APP_DIR}/start.sh

RUN sed -i 's/\r$//' ${APP_DIR}/start.sh ${APP_DIR}/scripts/*.py && \
    chmod +x ${APP_DIR}/start.sh ${APP_DIR}/scripts/*.py && \
    echo "TELA_MODELS=${TELA_MODELS}" >> /etc/environment && \
    printf 'export TELA_MODELS="%s"\n' "${TELA_MODELS}" > /etc/profile.d/tela_env.sh && \
    chmod 644 /etc/profile.d/tela_env.sh

EXPOSE 8765 22

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/opt/aoyoyo-tela/start.sh"]