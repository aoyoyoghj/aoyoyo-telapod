# Aoyoyo TelaPod — Bare-Metal C++/CUDA MiniMax-H3 Worker (NVFP4A8 + Warm `tela serve`)

Zero-PyTorch, Zero-Volume RunPod Docker template powered by [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) (`v0.6.0`, CUDA 12.8 `sm_86/sm_89/sm_120`), optimized for **Google Colab L4** and **NVIDIA RTX PRO 4500 Blackwell (`$0.72/hr`)** with optional native 2D/3D upscaling (`relayvsr`, `seedvr2`, `seedvr2-7b`).

## Image
- `ghcr.io/aoyoyoghj/aoyoyo-telapod:latest`

## Verified Benchmark (`RTX PRO 4500 Blackwell SE`)
- **Cold Boot + 4 Models Download:** `2.92–3.50 min` (~3× faster than ComfyPod `8–12 min`)
- **NVFP4 Auto-Quantize:** `aoyoyo_h3_v2_int8.safetensors` → `aoyoyo_h3_v2_nvfp4.safetensors` (`12.83 GB`)
- **Warm `tela serve` Engine:** DiT load `19.65 s`, Text encode `0.67 s`
- **Render Speed & Resolution:** `736×1312` (`1.64×` sharper than ComfyPod `576×1024`) in `7.24 min`, VRAM peak `16.9 GB` (vs INT8 `24.6 GB`), zero frame `0–9` ref-freeze bug
- **Voice Reference V2 (`dit=nvfp4a8` + `32kHz` raw voice `<Audio 1>` + 6-section `<d>[Thai] ... </d>`):** Typhoon ASR **96.2%**, crisp Thai lip-sync, 100% face/body identity lock, crisp `Aoyoyo GHJ` chest logo

## RunPod Template Settings
- **Container Image:** `ghcr.io/aoyoyoghj/aoyoyo-telapod:latest`
- **Container Disk:** `50 GB` (Volume Disk `60 GB` or `0 GB` if using `/workspace` ephemeral)
- **Expose HTTP Ports:** `8765` (`tela serve` OpenAI-compatible `/v1/*` API)
- **Expose TCP Ports:** `22` (SSH — `TELA_MODELS=/workspace/tela_models` is persisted in `/etc/environment` and `/etc/profile.d/tela_env.sh`)
- **Environment Variables:**
  - `MODELS=h3core,aoyoyoh3` (add `,relayvsr` or `,seedvr2` or `,seedvr2-7b` for native 2× upscaling to `1472×2624`)
  - `TELA_QUANT_DIT=nvfp4a8` (`nvfp4a8` | `nvfp4` | `int8`, default `nvfp4a8` for clearest Thai speech)
  - `TELA_QUANT_TEXT=nvfp4`
  - `TELA_QUANT_VAE=int8`
  - `TELA_AUTO_QUANTIZE=true` (auto-bakes `aoyoyo_h3_v2_nvfp4.safetensors` from INT8 on boot)
  - `TELA_CHECKPOINT=aoyoyo_h3_v2_nvfp4.safetensors`
  - `START_SERVER=true` (set `false` for SSH CLI benchmark only)

## Quick Control (Local Windows)
```bash
# Deploy NVFP4 + Warm tela serve (keeps pod alive for QC)
python D:\aoyoyo-telapod\telapod_ctrl.py up

# Check active pod + RunPod balance
python D:\aoyoyo-telapod\telapod_ctrl.py status

# Stop + Terminate after QC passes
python D:\aoyoyo-telapod\telapod_ctrl.py down
```

## Example HTTP Request (`tela serve` + `audio=forced`)
```bash
curl -s -X POST "https://<POD_ID>-8765.proxy.runpod.net/v1/videos" \
  -F "prompt=<PROMPT>" \
  -F "size=736x1312" \
  -F "frames=241" \
  -F "steps=8" \
  -F "seed=42" \
  -F "options=audio=forced" \
  -F "input_reference=@ref.png" \
  -F "input_reference=@voice.wav"
```
