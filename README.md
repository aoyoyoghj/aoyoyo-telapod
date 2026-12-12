# Aoyoyo TelaPod — Bare-Metal C++/CUDA MiniMax-H3 Benchmark & Worker

Zero-PyTorch, Zero-Volume RunPod Docker template powered by [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) (`v0.5.20`, CUDA 12.8 `sm_86/sm_89/sm_120`) for benchmarking speed, video quality, and Thai speech audio against `aoyoyo-comfypod` (ComfyUI) on **NVIDIA RTX PRO 4500 Blackwell**.

## Image
- `ghcr.io/aoyoyoghj/aoyoyo-telapod:latest`

## RunPod Template Settings
- **Container Image:** `ghcr.io/aoyoyoghj/aoyoyo-telapod:latest`
- **Container Disk:** `50 GB` (Volume Disk `0 GB`)
- **Expose HTTP Ports:** `8765` (`tela serve` OpenAI-compatible `/v1/*` API)
- **Expose TCP Ports:** `22` (SSH)
- **Environment Variables:**
  - `MODELS=h3core,aoyoyoh3` (or `h3core,h3ref2va` for official INT8 + AnyFlow2 4-step LoRA)
  - `TELA_CHECKPOINT=aoyoyo_h3_v2_int8.safetensors`
  - `START_SERVER=true` (set `false` for pure SSH CLI benchmark mode)

## Quick Benchmark Command (inside Pod via SSH)
```bash
python3 /opt/aoyoyo-tela/scripts/bench_tela.py \
  --checkpoint aoyoyo_h3_v2_int8.safetensors \
  --ref /workspace/inputs/ref.png \
  --prompt-file /workspace/inputs/prompt.txt \
  --size 736x1312 --frames 241 --steps 8 --spark off --audio generate \
  --out /workspace/outputs/bench_tela.mp4
```

Outputs `/workspace/outputs/bench_tela.mp4` and `/workspace/outputs/bench_tela.bench.json` (exact elapsed time + `ffprobe` streams) for direct comparison with `aoyoyo-comfypod` + Typhoon ASR QC.