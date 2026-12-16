"""Download and run CVPR 2026 VOSR-0.5B (one-step Vision-Only DiT SR) at 2x scale."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download

from config import BENCHMARK_DIR, INPUT_DIR, PROJECT_ROOT

VOSR_DIR = PROJECT_ROOT / "third_party" / "VOSR"
CKPTS_DIR = VOSR_DIR / "preset" / "ckpts"


def download_vosr_05b() -> None:
    CKPTS_DIR.mkdir(parents=True, exist_ok=True)
    if (CKPTS_DIR / "VOSR_0.5B_os" / "checkpoints" / "ema_model.safetensors").exists():
        print("[VOSR] Cached weights found, skipping download.")
        return
    print("[VOSR] Downloading VOSR_0.5B_os, sd21_lwdecoder.pth, and SD2.1 VAE from CSWRY/VOSR...")
    snapshot_download(
        repo_id="CSWRY/VOSR",
        local_dir=str(CKPTS_DIR),
        allow_patterns=[
            "VOSR_0.5B_os/*",
            "VOSR_0.5B_os/**",
            "sd21_lwdecoder.pth",
            "stable-diffusion-2-1-base/*",
            "stable-diffusion-2-1-base/**",
            "torch_cache/*",
            "torch_cache/**",
        ],
    )
    print("[VOSR] Weights ready.")


def run_vosr_2x(
    tile_size: int = 1024,
    tile_overlap: int = 128,
    vae_tile_size: int = 1024,
) -> float:
    download_vosr_05b()
    out_dir = BENCHMARK_DIR / "vosr_05b"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "inference_vosr_onestep.py",
        "--checkpoint",
        "preset/ckpts/VOSR_0.5B_os",
        "--input",
        str(INPUT_DIR),
        "--output",
        str(out_dir),
        "--upscale",
        "2",
        "--tile_size",
        str(tile_size),
        "--tile_overlap",
        str(tile_overlap),
        "--vae_tile_size",
        str(vae_tile_size),
        "--align_method",
        "wavelet",
    ]
    env = os.environ.copy()
    env["TORCHDYNAMO_DISABLE"] = "1"
    print("[VOSR] Executing:", " ".join(cmd))
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(VOSR_DIR), env=env, check=True)
    elapsed = time.perf_counter() - t0
    print(f"[VOSR] Finished 5 images in {elapsed:.1f}s")
    return elapsed


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--tile-overlap", type=int, default=128)
    parser.add_argument("--vae-tile-size", type=int, default=1024)
    args = parser.parse_args()
    if args.download_only:
        download_vosr_05b()
    else:
        run_vosr_2x(
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            vae_tile_size=args.vae_tile_size,
        )
