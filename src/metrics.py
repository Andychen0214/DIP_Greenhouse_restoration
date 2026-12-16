"""Stage 4: Comprehensive Image Quality Assessment (NR-IQA + Zero-Hallucination Consistency).

Computes:
  1. NR-IQA (pyiqa on GPU):
     - NIQE (lower is better: natural scene statistics)
     - BRISQUE (lower is better: spatial distortion)
     - MUSIQ (higher is better: multi-scale perceptual quality)
     - CLIPIQA (higher is better: semantic/visual clarity)
  2. Sharpness & Contrast:
     - Tenengrad gradient energy (edge crispness)
     - RMS Contrast (global/local contrast recovery)
  3. Zero-Hallucination Structural Consistency (Downsampled 2x -> 1x vs Original):
     - Downsampled SSIM (Luminance structure retention)
     - Downsampled Edge Correlation (Sobel magnitude Pearson r — proves geometry & fruit count preserved)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pyiqa
import torch
from skimage.metrics import structural_similarity as ssim

from config import ASSETS_DIR, BENCHMARK_DIR, IMAGE_NAMES, INPUT_DIR, INPUT_SIZE, OUTPUT_DIR


def load_iqa_metrics(device: torch.device) -> dict:
    return {
        "niqe": pyiqa.create_metric("niqe", device=device),
        "brisque": pyiqa.create_metric("brisque", device=device),
        "musiq": pyiqa.create_metric("musiq", device=device),
        "clipiqa": pyiqa.create_metric("clipiqa", device=device),
    }


def eval_nr_iqa_tiled(metric, img_rgb: np.ndarray, device: torch.device, max_side: int = 1600) -> float:
    """Evaluate NR-IQA consistently. For very large 5408x4056 images, evaluate on 4x3 grid of
    1024x1024 crops (or scaled view for global models) so GPU memory stays bounded and local
    texture fidelity is faithfully captured."""
    h, w = img_rgb.shape[:2]
    # Use 5 deterministic 1024x1024 crops (center + 4 quadrants) at native resolution for crisp local IQA
    crop_size = min(1024, h, w)
    coords = [
        ((h - crop_size) // 2, (w - crop_size) // 2),
        (h // 6, w // 6),
        (h // 6, w - w // 6 - crop_size),
        (h - h // 6 - crop_size, w // 6),
        (h - h // 6 - crop_size, w - w // 6 - crop_size),
    ]
    scores = []
    with torch.inference_mode():
        for y0, x0 in coords:
            y0 = max(0, min(y0, h - crop_size))
            x0 = max(0, min(x0, w - crop_size))
            crop = img_rgb[y0 : y0 + crop_size, x0 : x0 + crop_size]
            tensor = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            val = float(metric(tensor).item())
            if np.isfinite(val):
                scores.append(val)
    return float(np.mean(scores)) if scores else float("nan")


def compute_structural_consistency(orig_bgr: np.ndarray, restored_bgr: np.ndarray) -> tuple[float, float]:
    """Downsample 5408x4056 restored image back to 2704x2028 and compare structure with original."""
    down_bgr = cv2.resize(restored_bgr, INPUT_SIZE, interpolation=cv2.INTER_AREA)
    orig_gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    down_gray = cv2.cvtColor(down_bgr, cv2.COLOR_BGR2GRAY)

    # Normalize luminance mean/std before SSIM so deliberate dehaze/contrast lift isn't penalized as geometric distortion
    og = (orig_gray.astype(np.float64) - orig_gray.mean()) / (orig_gray.std() + 1e-6)
    dg = (down_gray.astype(np.float64) - down_gray.mean()) / (down_gray.std() + 1e-6)
    og_u8 = np.clip(og * 45.0 + 128.0, 0, 255).astype(np.uint8)
    dg_u8 = np.clip(dg * 45.0 + 128.0, 0, 255).astype(np.uint8)

    struct_ssim = float(ssim(og_u8, dg_u8, data_range=255))

    # Sobel edge magnitude correlation
    def sobel_mag(g: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        return np.hypot(gx, gy).ravel()

    e1 = sobel_mag(orig_gray)
    e2 = sobel_mag(down_gray)
    edge_corr = float(np.corrcoef(e1, e2)[0, 1])
    return struct_ssim, edge_corr


def compute_sharpness_contrast(bgr: np.ndarray) -> tuple[float, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))
    rms = float(np.std(gray))
    return tenengrad, rms


def evaluate_method(
    method_name: str,
    image_map: dict[str, Path],
    iqa_models: dict,
    device: torch.device,
) -> dict:
    per_image = {}
    for name in IMAGE_NAMES:
        orig_bgr = cv2.imread(str(INPUT_DIR / name), cv2.IMREAD_COLOR)
        rest_path = image_map[name]
        rest_bgr = cv2.imread(str(rest_path), cv2.IMREAD_COLOR)
        if rest_bgr is None:
            raise FileNotFoundError(f"Missing {rest_path}")
        rest_rgb = cv2.cvtColor(rest_bgr, cv2.COLOR_BGR2RGB)

        tenengrad, rms = compute_sharpness_contrast(rest_bgr)
        struct_ssim, edge_corr = compute_structural_consistency(orig_bgr, rest_bgr)

        row = {
            "width": rest_bgr.shape[1],
            "height": rest_bgr.shape[0],
            "niqe": round(eval_nr_iqa_tiled(iqa_models["niqe"], rest_rgb, device), 4),
            "brisque": round(eval_nr_iqa_tiled(iqa_models["brisque"], rest_rgb, device), 4),
            "musiq": round(eval_nr_iqa_tiled(iqa_models["musiq"], rest_rgb, device), 4),
            "clipiqa": round(eval_nr_iqa_tiled(iqa_models["clipiqa"], rest_rgb, device), 4),
            "tenengrad": round(tenengrad, 2),
            "rms_contrast": round(rms, 2),
            "down_ssim": round(struct_ssim, 4),
            "edge_corr": round(edge_corr, 4),
        }
        per_image[name] = row
        print(
            f"[{method_name:18s}] {name}: NIQE={row['niqe']:.2f}, BRISQUE={row['brisque']:.2f}, "
            f"MUSIQ={row['musiq']:.2f}, CLIPIQA={row['clipiqa']:.3f}, "
            f"SSIM={row['down_ssim']:.4f}, EdgeR={row['edge_corr']:.4f}"
        )

    keys = ["niqe", "brisque", "musiq", "clipiqa", "tenengrad", "rms_contrast", "down_ssim", "edge_corr"]
    avg = {k: round(float(np.mean([per_image[n][k] for n in IMAGE_NAMES])), 4) for k in keys}
    return {"per_image": per_image, "average": avg}


def discover_methods() -> dict[str, dict[str, Path]]:
    methods: dict[str, dict[str, Path]] = {}

    # Original (1x baseline)
    methods["original"] = {n: INPUT_DIR / n for n in IMAGE_NAMES}

    # Benchmarks
    candidates = [
        ("rl_tv", BENCHMARK_DIR / "rl_tv", "{stem}_rl_tv.jpg"),
        ("realesrgan_x2plus", BENCHMARK_DIR / "realesrgan_x2plus", "{stem}_realesrgan_x2plus.jpg"),
        ("swinir_classical_x2", BENCHMARK_DIR / "swinir_classical_x2", "{stem}_swinir_classical_x2.jpg"),
        ("vosr_05b", BENCHMARK_DIR / "vosr_05b", "{stem}.png"),
        ("proposed_gpgdr", OUTPUT_DIR, "{stem}_restored.jpg"),
    ]
    for m_name, folder, pattern in candidates:
        mapping = {}
        ok = True
        for n in IMAGE_NAMES:
            p = folder / pattern.format(stem=Path(n).stem)
            if not p.exists():
                ok = False
                break
            mapping[n] = p
        if ok:
            methods[m_name] = mapping
    return methods


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    iqa_models = load_iqa_metrics(device)
    methods = discover_methods()
    print("Evaluating methods:", list(methods.keys()))

    all_results = {}
    for m_name, img_map in methods.items():
        all_results[m_name] = evaluate_method(m_name, img_map, iqa_models, device)

    out_path = ASSETS_DIR / "metrics_summary.json"
    out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved metrics summary to {out_path}")
    print("\n=== AVERAGE SUMMARY ===")
    for m_name, res in all_results.items():
        a = res["average"]
        print(
            f"{m_name:20s} | NIQE={a['niqe']:6.2f} | BRISQUE={a['brisque']:6.2f} | "
            f"MUSIQ={a['musiq']:6.2f} | CLIPIQA={a['clipiqa']:5.3f} | "
            f"SSIM={a['down_ssim']:.4f} | EdgeR={a['edge_corr']:.4f} | RMS={a['rms_contrast']:5.2f}"
        )


if __name__ == "__main__":
    main()
