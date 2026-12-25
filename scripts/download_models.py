#!/usr/bin/env python3
"""
Aoyoyo TelaPod — Atomic Model Downloader for sfumato-ai/tela
Downloads MiniMax-H3 models into $TELA_MODELS using *.downloading + atomic rename.

Supported MODELS packs:
  - h3core          : Qwen3-VL 32B NVFP4 + Video VAE INT8-ConvRot + Audio VAE FP32
  - aoyoyoh3        : Aoyoyo H3 v2 Realistic Fine-Tune INT8 (auto-includes h3core)
  - h3ref2va        : Official MiniMax H3 Ref2VA INT8-ConvRot + AnyFlow2 4-step LoRA (auto-includes h3core)
  - relayvsr        : RelayVSR x2 INT8-ConvRot + Flash VAE x2 FP32 (5.29 GB · fast 2K upscaler for ads)
  - seedvr2         : SeedVR2 3B INT8-ConvRot + EMA VAE FP16 (3.96 GB · natural skin/3D temporal upscaler)
  - seedvr2-7b      : SeedVR2 7B Sharp INT8-ConvRot + EMA VAE FP16 (8.83 GB · hero 2K/4K film upscaler)
  - seedvr2-7b-fp16 : SeedVR2 7B Sharp FP16 + EMA VAE FP16 (16.98 GB · optional BF16 opt-out)
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

STATUS_FILE = pathlib.Path("/tmp/aoyoyo_telapod_models_status.json")

MODEL_PACKS = {
    "h3core": {
        "label": "MiniMax H3 Core for Tela (Qwen3-VL NVFP4 + Video/Audio VAE)",
        "size_gb": 20.5,
        "requires": [],
        "files": [
            (
                "Comfy-Org/MiniMax-H3",
                "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            ),
            (
                "Comfy-Org/MiniMax-H3",
                "vae/minimax_h3_video_vae_int8_convrot.safetensors",
                "vae/minimax_h3_video_vae_int8_convrot.safetensors",
            ),
            (
                "Comfy-Org/MiniMax-H3",
                "vae/minimax_h3_audio_vae_fp32.safetensors",
                "vae/minimax_h3_audio_vae_fp32.safetensors",
            ),
        ],
    },
    "aoyoyoh3": {
        "label": "Aoyoyo H3 v2 (AiAngelH3-v2-int8 · Apples-to-Apples vs ComfyPod)",
        "size_gb": 19.5,
        "requires": ["h3core"],
        "files": [
            (
                "AiAngelGallery/AiAngelH3",
                "AiAngelH3-v2-int8.safetensors",
                "diffusion_models/aoyoyo_h3_v2_int8.safetensors",
            ),
        ],
    },
    "h3ref2va": {
        "label": "Official MiniMax H3 Ref2VA INT8-ConvRot + AnyFlow2 4-step LoRA",
        "size_gb": 22.5,
        "requires": ["h3core"],
        "files": [
            (
                "Comfy-Org/MiniMax-H3",
                "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            ),
            (
                "sfumato-ai/AnyFlow2-H3-safetensors",
                "anyflow2_h3_ref2va_33b_4step_bf16.safetensors",
                "loras/anyflow2_h3_ref2va_33b_4step_bf16.safetensors",
            ),
        ],
    },
    "relayvsr": {
        "label": "RelayVSR x2 INT8-ConvRot + Flash VAE x2 (Fast 2x/2K Upscaler for Ads)",
        "size_gb": 5.3,
        "requires": [],
        "files": [
            (
                "Comfy-Org/RelayVSR",
                "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors",
                "upscale_models/relayvsr_x2_lightx2v_int8_convrot.safetensors",
            ),
            (
                "Comfy-Org/RelayVSR",
                "vae/relayvsr_flash_vae_x2_fp32.safetensors",
                "vae/relayvsr_flash_vae_x2_fp32.safetensors",
            ),
        ],
    },
    "seedvr2": {
        "label": "SeedVR2 3B INT8-ConvRot + EMA VAE FP16 (3D Temporal Upscaler)",
        "size_gb": 4.0,
        "requires": [],
        "files": [
            (
                "Comfy-Org/SeedVR2",
                "diffusion_models/seedvr2_3b_int8_convrot.safetensors",
                "upscale_models/seedvr2_3b_int8_convrot.safetensors",
            ),
            (
                "Comfy-Org/SeedVR2",
                "vae/seedvr2_ema_vae_fp16.safetensors",
                "vae/seedvr2_ema_vae_fp16.safetensors",
            ),
        ],
    },
    "seedvr2-7b": {
        "label": "SeedVR2 7B Sharp INT8-ConvRot + EMA VAE FP16 (Hero 2K/4K Film Upscaler)",
        "size_gb": 8.8,
        "requires": [],
        "files": [
            (
                "Comfy-Org/SeedVR2",
                "diffusion_models/seedvr2_7b_sharp_int8_convrot.safetensors",
                "upscale_models/seedvr2_7b_sharp_int8_convrot.safetensors",
            ),
            (
                "Comfy-Org/SeedVR2",
                "vae/seedvr2_ema_vae_fp16.safetensors",
                "vae/seedvr2_ema_vae_fp16.safetensors",
            ),
        ],
    },
    "seedvr2-7b-fp16": {
        "label": "SeedVR2 7B Sharp FP16 + EMA VAE FP16 (BF16 Opt-Out Upscaler)",
        "size_gb": 17.0,
        "requires": [],
        "files": [
            (
                "Comfy-Org/SeedVR2",
                "diffusion_models/seedvr2_7b_sharp_fp16.safetensors",
                "upscale_models/seedvr2_7b_sharp_fp16.safetensors",
            ),
            (
                "Comfy-Org/SeedVR2",
                "vae/seedvr2_ema_vae_fp16.safetensors",
                "vae/seedvr2_ema_vae_fp16.safetensors",
            ),
        ],
    },
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_status(data: dict) -> None:
    tmp = STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(STATUS_FILE)


def expand_packs(raw: str) -> list[str]:
    ordered: list[str] = []

    def add(name: str) -> None:
        key = name.strip().lower()
        if not key or key not in MODEL_PACKS:
            return
        for dep in MODEL_PACKS[key]["requires"]:
            add(dep)
        if key not in ordered:
            ordered.append(key)

    for token in raw.split(","):
        add(token)
    return ordered


def download_hf_file(repo_id: str, remote_path: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        print(f"[models] SKIP (exists): {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
        return

    tmp_dest = dest.with_suffix(dest.suffix + ".downloading")
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    url = f"https://huggingface.co/{repo_id}/resolve/main/{remote_path}"

    if shutil.which("aria2c"):
        cmd = [
            "aria2c",
            "-x", "16",
            "-s", "16",
            "-k", "1M",
            "--file-allocation=none",
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            "--max-tries=5",
            "--retry-wait=3",
            "-d", str(tmp_dest.parent),
            "-o", tmp_dest.name,
        ]
        if hf_token:
            cmd.extend(["--header", f"Authorization: Bearer {hf_token}"])
        cmd.append(url)
        print(f"[models] GET {repo_id}/{remote_path} -> {dest}", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc == 0 and tmp_dest.exists() and tmp_dest.stat().st_size > 0:
            tmp_dest.replace(dest)
            print(f"[models] READY: {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
            return
        print(f"[models] WARN: aria2c exited {rc}, falling back to huggingface_hub...", flush=True)

    from huggingface_hub import hf_hub_download

    cached = hf_hub_download(
        repo_id=repo_id,
        filename=remote_path,
        token=hf_token or None,
        local_dir=str(tmp_dest.parent / ".hf_stage"),
    )
    shutil.move(cached, str(tmp_dest))
    tmp_dest.replace(dest)
    print(f"[models] READY (hf_hub): {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Aoyoyo TelaPod Atomic Model Downloader")
    parser.add_argument("--models", default=os.environ.get("MODELS", "h3core,aoyoyoh3"))
    parser.add_argument("--models-dir", default=os.environ.get("TELA_MODELS", "/workspace/tela_models"))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        print(json.dumps(MODEL_PACKS, indent=2))
        return 0

    packs = expand_packs(args.models)
    models_root = pathlib.Path(args.models_dir)
    queue: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    for p in packs:
        for repo, remote, rel_dest in MODEL_PACKS[p]["files"]:
            if rel_dest not in seen:
                seen.add(rel_dest)
                queue.append((p, repo, remote, rel_dest))

    state = {
        "status": "downloading" if queue else "ready",
        "packs": packs,
        "started_at": now_iso(),
        "updated_at": now_iso(),
        "total_files": len(queue),
        "completed_files": 0,
        "errors": [],
    }
    write_status(state)

    t0 = time.time()
    for pack, repo, remote, rel_dest in queue:
        try:
            download_hf_file(repo, remote, models_root / rel_dest)
            state["completed_files"] += 1
        except Exception as exc:
            err = f"{repo}/{remote}: {exc}"
            print(f"[models] ERROR: {err}", flush=True)
            state["errors"].append(err)
        state["updated_at"] = now_iso()
        write_status(state)

    state["status"] = "error" if state["errors"] else "ready"
    state["elapsed_sec"] = round(time.time() - t0, 1)
    state["updated_at"] = now_iso()
    write_status(state)
    print(f"[models] Done ({state['status']}) in {state['elapsed_sec']}s", flush=True)
    return 1 if state["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())