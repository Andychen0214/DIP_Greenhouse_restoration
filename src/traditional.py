"""Method 1: Traditional Image Restoration Baseline (Richardson-Lucy + Total Variation).

Inspired by Reference [1]:
  "Richardson-Lucy Iterative Blind Deconvolution with Gaussian Total Variation
   Constraints for Space Extended Object Images", Photonics, 2024.

Implements iterative Richardson-Lucy deconvolution regularized by isotropic Total
Variation (TV) divergence penalty (Dey et al., 2006), followed by 2x Lanczos
upsampling and subtle bilateral chroma denoising.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from config import BENCHMARK_DIR, IMAGE_NAMES, INPUT_DIR, TARGET_SIZE


def gaussian_psf(ksize: int = 7, sigma: float = 1.0) -> np.ndarray:
    ax = np.arange(-(ksize // 2), ksize // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    psf /= psf.sum()
    return psf


def tv_divergence(img: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute div(grad(u) / (|grad(u)| + eps)) using forward/backward differences."""
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, :-1] = img[:, 1:] - img[:, :-1]
    gy[:-1, :] = img[1:, :] - img[:-1, :]
    norm = np.sqrt(gx * gx + gy * gy + eps * eps)
    nx = gx / norm
    ny = gy / norm

    div = np.zeros_like(img)
    div[:, 0] = nx[:, 0]
    div[:, 1:-1] = nx[:, 1:-1] - nx[:, :-2]
    div[:, -1] = -nx[:, -2]

    div[0, :] += ny[0, :]
    div[1:-1, :] += ny[1:-1, :] - ny[:-2, :]
    div[-1, :] += -ny[-2, :]
    return div


def richardson_lucy_tv(
    bgr: np.ndarray,
    iterations: int = 10,
    psf_ksize: int = 7,
    psf_sigma: float = 0.95,
    lambda_tv: float = 0.008,
) -> np.ndarray:
    """Apply RL-TV deconvolution on luminance channel in YCrCb to avoid chromatic ringing."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32) / 255.0
    psf = gaussian_psf(psf_ksize, psf_sigma)
    psf_flip = psf[::-1, ::-1].copy()

    est = np.clip(y.copy(), 1e-4, 1.0)
    eps = 1e-5
    for _ in range(iterations):
        conv = cv2.filter2D(est, cv2.CV_32F, psf, borderType=cv2.BORDER_REFLECT)
        ratio = y / (conv + eps)
        corr = cv2.filter2D(ratio, cv2.CV_32F, psf_flip, borderType=cv2.BORDER_REFLECT)
        div = tv_divergence(est)
        denom = np.clip(1.0 - lambda_tv * div, 0.5, 1.5)
        est = np.clip((est / denom) * corr, 0.0, 1.0)

    ycrcb[:, :, 0] = np.round(est * 255.0).astype(np.uint8)
    # Mild chroma smoothing to suppress JPEG color subsampling artifacts
    ycrcb[:, :, 1] = cv2.bilateralFilter(ycrcb[:, :, 1], d=5, sigmaColor=12, sigmaSpace=12)
    ycrcb[:, :, 2] = cv2.bilateralFilter(ycrcb[:, :, 2], d=5, sigmaColor=12, sigmaSpace=12)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def run_traditional_baseline(
    input_path: Path,
    output_path: Path,
    iterations: int = 10,
    psf_sigma: float = 0.95,
    lambda_tv: float = 0.008,
) -> float:
    t0 = time.perf_counter()
    bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    restored_1x = richardson_lucy_tv(
        bgr, iterations=iterations, psf_sigma=psf_sigma, lambda_tv=lambda_tv
    )
    out_2x = cv2.resize(restored_1x, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), out_2x, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return time.perf_counter() - t0


def main() -> None:
    out_dir = BENCHMARK_DIR / "rl_tv"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in IMAGE_NAMES:
        stem = Path(name).stem
        elapsed = run_traditional_baseline(INPUT_DIR / name, out_dir / f"{stem}_rl_tv.jpg")
        print(f"[RL-TV] {name} -> {elapsed:.2f}s")


if __name__ == "__main__":
    main()
