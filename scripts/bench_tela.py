#!/usr/bin/env python3
"""
Aoyoyo TelaPod — Apples-to-Apples Benchmark Runner
Runs a single MiniMax-H3 render via `tela render`, measures exact wall-clock time,
probes output MP4 (resolution, fps, duration, audio stream), and writes a JSON report.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time
from datetime import datetime, timezone


def probe_gpu() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def probe_video(mp4: pathlib.Path) -> dict:
    if not mp4.exists():
        return {"exists": False}
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
                "-of", "json", str(mp4),
            ],
            text=True,
        )
        return json.loads(out)
    except Exception as exc:
        return {"exists": True, "probe_error": str(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark tela render vs ComfyUI H3")
    parser.add_argument("--checkpoint", default="aoyoyo_h3_v2_nvfp4.safetensors")
    parser.add_argument("--ref", required=True, help="Path to reference image (e.g. /workspace/inputs/ref.png)")
    parser.add_argument("--audio-ref", default="", help="Optional WAV/MP3 path for --audio forced (Audio-First mode)")
    parser.add_argument("--prompt-file", required=True, help="Path to plain-text prompt file")
    parser.add_argument("--size", default="736x1312", help="WxH (default 9:16 736x1312)")
    parser.add_argument("--frames", type=int, default=241, help="Frame count (241 ~= 10s @ 24fps)")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora", default="none", help="LoRA spec or 'none'")
    parser.add_argument("--quant-dit", default="nvfp4a8", choices=["nvfp4a8", "nvfp4", "int8"])
    parser.add_argument("--quant-text", default="nvfp4")
    parser.add_argument("--spark", default="off", choices=["on", "off"])
    parser.add_argument("--audio", default="generate", choices=["generate", "forced", "none", "off"])
    parser.add_argument("--out", default="/workspace/outputs/bench_tela.mp4")
    args = parser.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = out_path.with_suffix(".bench.json")

    audio_arg = "none" if args.audio == "off" else args.audio
    cmd = [
        "tela", "render",
        "--checkpoint", args.checkpoint,
        "--quant", f"dit={args.quant_dit}",
        "--quant", f"text={args.quant_text}",
        "--quant", "vae-video-dec=int8",
        "--spark", args.spark,
        "--lora", args.lora,
        "--ref", f"{args.ref}:0.92mp",
    ]
    if args.audio_ref:
        cmd.extend(["--ref", args.audio_ref])
    cmd.extend([
        "--size", args.size,
        "--frames", str(args.frames),
        "--steps", str(args.steps),
        "--audio", audio_arg,
        "--seed", str(args.seed),
        "--prompt", f"@{args.prompt_file}",
        "-o", str(out_path),
    ])

    print("[bench] GPU:", probe_gpu(), flush=True)
    print("[bench] CMD:", " ".join(cmd), flush=True)

    t0 = time.perf_counter()
    rc = subprocess.run(cmd).returncode
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": probe_gpu(),
        "returncode": rc,
        "elapsed_sec": elapsed,
        "elapsed_min": round(elapsed / 60.0, 2),
        "cmd": cmd,
        "output_path": str(out_path),
        "ffprobe": probe_video(out_path),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[bench] EXIT={rc} | ELAPSED={elapsed}s ({report['elapsed_min']} min) | REPORT={report_path}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())