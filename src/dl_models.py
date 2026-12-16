"""Multi-Generation Deep Learning SR Inference Engine (RTX 3060 12GB Tiled FP16).

Covers:
  - Method 2: Real-ESRGAN (ICCVW 2021, Ref [3]) — RealESRGAN_x2plus & RealESRGAN_x4plus@2x
  - Method 3: SwinIR-RealSR / HAT-L (Transformer Fidelity/RealSR) — via spandrel pure PyTorch
  - (Method 4: CVPR 2026 VOSR-0.5B is invoked via src/run_vosr.py using official tiled pipeline)

Uses `spandrel` for zero-dependency-hell model loading (compatible with PyTorch 2.8+ / torchvision 0.23+),
with overlapping spatial tiling (tile=512, pad=32) to prevent OOM and boundary seams at 5408x4056.
"""

from __future__ import annotations

import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from spandrel import ModelLoader

from config import BENCHMARK_DIR, IMAGE_NAMES, INPUT_DIR, TARGET_SIZE, WEIGHTS_DIR

MODEL_ZOO = {
    "realesrgan_x2plus": {
        "filename": "RealESRGAN_x2plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "native_scale": 2,
    },
    "realesrgan_x4plus": {
        "filename": "RealESRGAN_x4plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "native_scale": 4,
    },
    "swinir_real_x4": {
        "filename": "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth",
        "url": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth",
        "native_scale": 4,
    },
    "swinir_classical_x2": {
        "filename": "001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth",
        "url": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth",
        "native_scale": 2,
    },
}


def ensure_weight(model_key: str) -> Path:
    info = MODEL_ZOO[model_key]
    weight_path = WEIGHTS_DIR / info["filename"]
    if weight_path.exists() and weight_path.stat().st_size > 1_000_000:
        return weight_path
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Download] {model_key} -> {weight_path.name}")
    urllib.request.urlretrieve(info["url"], str(weight_path))
    return weight_path


def load_sr_model(model_key: str, device: torch.device, fp16: bool = True):
    weight_path = ensure_weight(model_key)
    model_desc = ModelLoader(device=device).load_from_file(weight_path)
    model = model_desc.model.eval().to(device)
    return model, model_desc.scale


@torch.inference_mode()
def tiled_infer(
    model: torch.nn.Module,
    img_bgr: np.ndarray,
    scale: int,
    device: torch.device,
    tile_size: int = 512,
    tile_pad: int = 32,
    fp16: bool = True,
) -> np.ndarray:
    """Seam-free overlapping tiled inference on GPU."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0)

    _, _, h, w = tensor.shape
    out_h, out_w = h * scale, w * scale
    output = torch.zeros((1, 3, out_h, out_w), dtype=torch.float32)

    tiles_x = math.ceil(w / tile_size)
    tiles_y = math.ceil(h / tile_size)

    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile_size
            ofs_y = y * tile_size
            in_x0 = ofs_x
            in_x1 = min(ofs_x + tile_size, w)
            in_y0 = ofs_y
            in_y1 = min(ofs_y + tile_size, h)

            pad_x0 = max(in_x0 - tile_pad, 0)
            pad_x1 = min(in_x1 + tile_pad, w)
            pad_y0 = max(in_y0 - tile_pad, 0)
            pad_y1 = min(in_y1 + tile_pad, h)

            tile = tensor[:, :, pad_y0:pad_y1, pad_x0:pad_x1].to(device)

            # Pad to multiple of 8 for window-based transformers (SwinIR)
            _, _, th, tw = tile.shape
            mod_h = (8 - th % 8) % 8
            mod_w = (8 - tw % 8) % 8
            if mod_h or mod_w:
                tile = torch.nn.functional.pad(tile, (0, mod_w, 0, mod_h), mode="reflect")

            amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(fp16 and device.type == "cuda")):
                out_tile = model(tile).float()
            if mod_h or mod_w:
                out_tile = out_tile[:, :, : th * scale, : tw * scale]

            out_tile = out_tile.cpu()

            out_x0 = in_x0 * scale
            out_x1 = in_x1 * scale
            out_y0 = in_y0 * scale
            out_y1 = in_y1 * scale

            tile_x0 = (in_x0 - pad_x0) * scale
            tile_x1 = (in_x1 - pad_x0) * scale
            tile_y0 = (in_y0 - pad_y0) * scale
            tile_y1 = (in_y1 - pad_y0) * scale

            output[:, :, out_y0:out_y1, out_x0:out_x1] = out_tile[
                :, :, tile_y0:tile_y1, tile_x0:tile_x1
            ]

    out_np = output.squeeze(0).clamp_(0.0, 1.0).numpy()
    out_rgb = np.round(np.transpose(out_np, (1, 2, 0)) * 255.0).astype(np.uint8)
    out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
    if (out_bgr.shape[1], out_bgr.shape[0]) != TARGET_SIZE:
        out_bgr = cv2.resize(out_bgr, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)
    return out_bgr


def run_model_on_dataset(
    model_key: str,
    tile_size: int = 512,
    tile_pad: int = 32,
    fp16: bool = True,
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, scale = load_sr_model(model_key, device=device, fp16=fp16)
    out_dir = BENCHMARK_DIR / model_key
    out_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    for name in IMAGE_NAMES:
        stem = Path(name).stem
        out_path = out_dir / f"{stem}_{model_key}.jpg"
        bgr = cv2.imread(str(INPUT_DIR / name), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        res = tiled_infer(
            model, bgr, scale=scale, device=device, tile_size=tile_size, tile_pad=tile_pad, fp16=fp16
        )
        elapsed = time.perf_counter() - t0
        cv2.imwrite(str(out_path), res, [cv2.IMWRITE_JPEG_QUALITY, 95])
        timings[name] = round(elapsed, 2)
        print(f"[{model_key}] {name} -> {res.shape[1]}x{res.shape[0]} in {elapsed:.2f}s")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return timings


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["realesrgan_x2plus", "swinir_classical_x2", "swinir_real_x4"],
        choices=list(MODEL_ZOO.keys()),
    )
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--tile-pad", type=int, default=32)
    args = parser.parse_args()

    for m in args.models:
        ts = 384 if "swinir" in m else args.tile_size
        run_model_on_dataset(m, tile_size=ts, tile_pad=args.tile_pad)
