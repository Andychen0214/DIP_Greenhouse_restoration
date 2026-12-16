"""Stage 0: Quantitative Degradation Profiling for the 5 greenhouse tomato images.

Measures:
- Resolution, file size, bits-per-pixel (bpp)
- High-frequency noise estimate (Immerkaer fast noise variance / MAD wavelet proxy)
- Blur / sharpness metrics (Laplacian variance, Tenengrad gradient energy)
- Veiling glare / haze proxy (Dark Channel Prior mean & p90, RMS contrast, dynamic range)
- Color cast & saturation statistics (Lab a*/b* shift, HSV saturation)
- JPEG 8x8 blockiness index (Wang et al. boundary-vs-interior gradient ratio)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from config import ASSETS_DIR, IMAGE_NAMES, INPUT_DIR


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer (1996) fast noise standard deviation estimator."""
    h, w = gray.shape
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), cv2.CV_64F, kernel)
    sigma = np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2))
    return float(sigma)


def compute_tenengrad(gray: np.ndarray) -> float:
    gx = cv2.Sobel(gray.astype(np.float64), cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float64), cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def compute_dark_channel(bgr: np.ndarray, patch: int = 15) -> tuple[float, float]:
    min_rgb = np.min(bgr.astype(np.float32) / 255.0, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    dark = cv2.erode(min_rgb, kernel)
    return float(np.mean(dark)), float(np.percentile(dark, 90))


def compute_jpeg_blockiness(gray: np.ndarray) -> float:
    """Ratio of absolute differences across 8x8 block boundaries vs interior pixels."""
    g = gray.astype(np.float64)
    h_diff = np.abs(g[:, 1:] - g[:, :-1])
    v_diff = np.abs(g[1:, :] - g[:-1, :])
    h_b = h_diff[:, 7::8].mean()
    h_i = np.delete(h_diff, np.arange(7, h_diff.shape[1], 8), axis=1).mean()
    v_b = v_diff[7::8, :].mean()
    v_i = np.delete(v_diff, np.arange(7, v_diff.shape[0], 8), axis=0).mean()
    return float(0.5 * (h_b / (h_i + 1e-8) + v_b / (v_i + 1e-8)))


def profile_image(path: Path) -> dict:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read {path}")
    h, w = bgr.shape[:2]
    file_bytes = path.stat().st_size
    bpp = (file_bytes * 8.0) / (w * h)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float64)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    tenengrad = compute_tenengrad(gray)
    noise_sigma = estimate_noise_sigma(gray)
    dcp_mean, dcp_p90 = compute_dark_channel(bgr)
    blockiness = compute_jpeg_blockiness(gray)

    rms_contrast = float(np.std(gray.astype(np.float64)))
    l_p05, l_p95 = np.percentile(gray, [5, 95])

    return {
        "name": path.name,
        "width": w,
        "height": h,
        "size_mb": round(file_bytes / (1024 * 1024), 3),
        "bpp": round(bpp, 3),
        "noise_sigma": round(noise_sigma, 3),
        "laplacian_var": round(lap_var, 2),
        "tenengrad": round(tenengrad, 2),
        "rms_contrast": round(rms_contrast, 2),
        "dyn_range_p05_p95": [round(float(l_p05), 1), round(float(l_p95), 1)],
        "dark_channel_mean": round(dcp_mean, 4),
        "dark_channel_p90": round(dcp_p90, 4),
        "jpeg_blockiness": round(blockiness, 4),
        "lab_a_shift": round(float(lab[:, :, 1].mean() - 128.0), 2),
        "lab_b_shift": round(float(lab[:, :, 2].mean() - 128.0), 2),
        "mean_saturation": round(float(hsv[:, :, 1].mean()), 2),
    }


def main() -> None:
    results = [profile_image(INPUT_DIR / name) for name in IMAGE_NAMES]
    out_path = ASSETS_DIR / "degradation_profile.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved degradation profile to {out_path}")
    for r in results:
        print(
            f"{r['name']}: bpp={r['bpp']}, noise={r['noise_sigma']}, "
            f"LapVar={r['laplacian_var']}, RMS={r['rms_contrast']}, "
            f"DCP={r['dark_channel_mean']}, Block={r['jpeg_blockiness']}, "
            f"Lab(a,b)=({r['lab_a_shift']},{r['lab_b_shift']}), Sat={r['mean_saturation']}"
        )


if __name__ == "__main__":
    main()
