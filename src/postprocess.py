"""Stage 3: Structure-Preserving Fusion & Greenhouse Optical Tone Restoration.

Designed specifically for greenhouse tomato photography suffering from:
  1. Semi-transparent roof film scattering (mild veiling glare / low local contrast)
  2. Slight warm-gray ambient cast
  3. Residual perceptual-vs-fidelity trade-off between SR models

Modules:
  - guided_filter: O(N) edge-preserving box-filter implementation (He et al., 2013)
  - mild_dcp_dehaze: Conservative Dark Channel Prior dehazing with guided transmission
  - lab_clahe_and_wb: Gentle white-balance alignment + Lab L-channel CLAHE + subtle vibrance
  - structure_preserving_blend: Weighted / high-frequency aware fusion between fidelity SR
    and perceptual SR to eliminate GAN/diffusion hallucinations while keeping crisp edges.
"""

from __future__ import annotations

import cv2
import numpy as np


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 40, eps: float = 1e-3) -> np.ndarray:
    """Fast O(N) guided filter (float32 in [0, 1])."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return mean_a * guide + mean_b


def mild_dcp_dehaze(
    bgr: np.ndarray,
    omega: float = 0.30,
    t_min: float = 0.45,
    patch_size: int = 21,
    guided_radius: int = 45,
) -> np.ndarray:
    """Conservative guided-filter DCP dehazing tuned for greenhouse veiling glare.

    Computes transmission at 1/2 resolution for speed and smooth global atmospheric light,
    then upsamples transmission smoothly to full 5408x4056 resolution.
    """
    img = bgr.astype(np.float32) / 255.0
    h, w = img.shape[:2]

    # Estimate transmission at half resolution (fast & immune to micro-noise)
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    min_ch = np.min(small, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(min_ch, kernel)

    # Top 0.1% brightest pixels in dark channel -> atmospheric light A
    num_top = max(1, int(dark.size * 0.001))
    flat_dark = dark.ravel()
    indices = np.argpartition(flat_dark, -num_top)[-num_top:]
    flat_small = small.reshape(-1, 3)
    A = np.max(flat_small[indices], axis=0)
    A = np.clip(A, 0.75, 0.98)

    norm_small = small / (A[None, None, :] + 1e-6)
    dark_norm = cv2.erode(np.min(norm_small, axis=2), kernel)
    t_coarse = 1.0 - omega * dark_norm
    guide_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    t_refined = guided_filter(guide_gray, t_coarse, radius=guided_radius, eps=1e-3)
    t_refined = np.clip(t_refined, t_min, 1.0)

    t_full = cv2.resize(t_refined, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
    recovered = (img - A[None, None, :]) / t_full + A[None, None, :]
    return np.clip(np.round(recovered * 255.0), 0, 255).astype(np.uint8)


def greenhouse_tone_enhance(
    bgr: np.ndarray,
    dehaze_omega: float = 0.28,
    clahe_clip: float = 1.4,
    clahe_grid: int = 8,
    wb_strength: float = 0.35,
    sat_gain: float = 1.12,
    gamma: float = 0.97,
) -> np.ndarray:
    """Apply conservative greenhouse optical restoration:
    1. Mild guided-filter DCP dehazing
    2. Subtle percentile white-balance correction (blended by wb_strength)
    3. Lab L-channel CLAHE + gentle gamma lift
    4. Subtle HSV saturation/vibrance recovery (avoiding clipping on red tomatoes)
    """
    out = bgr
    if dehaze_omega > 0.0:
        out = mild_dcp_dehaze(out, omega=dehaze_omega)

    # Subtle percentile white-balance (99th percentile anchor, blended conservatively)
    if wb_strength > 0.0:
        f = out.astype(np.float32)
        p99 = np.percentile(f.reshape(-1, 3), 99, axis=0)
        target = float(np.mean(p99))
        gains = np.clip(target / (p99 + 1e-5), 0.90, 1.12)
        blended_gains = 1.0 + wb_strength * (gains - 1.0)
        f = np.clip(f * blended_gains[None, None, :], 0, 255)
        out = f.astype(np.uint8)

    # Lab L-channel CLAHE + gentle gamma
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    if clahe_clip > 0.0:
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid))
        l_clahe = clahe.apply(l_ch)
        # Blend 75% CLAHE + 25% original L to keep natural tonal roll-off
        l_ch = cv2.addWeighted(l_clahe, 0.75, l_ch, 0.25, 0)
    if abs(gamma - 1.0) > 1e-3:
        lut = np.clip(np.round(((np.arange(256) / 255.0) ** gamma) * 255.0), 0, 255).astype(np.uint8)
        l_ch = cv2.LUT(l_ch, lut)
    out = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # Gentle vibrance (boosts muted greens/oranges more than already-saturated pixels)
    if abs(sat_gain - 1.0) > 1e-3:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        s = hsv[:, :, 1] / 255.0
        # Vibrance curve: less boost on already-saturated pixels
        boost = 1.0 + (sat_gain - 1.0) * (1.0 - 0.5 * s)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * boost, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return out


def structure_preserving_blend(
    fidelity_bgr: np.ndarray,
    perceptual_bgr: np.ndarray,
    alpha_perceptual: float = 0.55,
    color_lock: bool = True,
) -> np.ndarray:
    """Fuse fidelity-oriented SR with perceptual SR.

    When color_lock=True, transfers chroma (Cr, Cb) predominantly from fidelity_bgr
    to prevent any diffusion/GAN color drift, while blending luminance (Y) smoothly.
    """
    assert fidelity_bgr.shape == perceptual_bgr.shape, (
        f"Shape mismatch: {fidelity_bgr.shape} vs {perceptual_bgr.shape}"
    )
    if not color_lock:
        return cv2.addWeighted(
            perceptual_bgr, alpha_perceptual, fidelity_bgr, 1.0 - alpha_perceptual, 0
        )

    ycrcb_fid = cv2.cvtColor(fidelity_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    ycrcb_per = cv2.cvtColor(perceptual_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)

    out = np.empty_like(ycrcb_fid)
    out[:, :, 0] = alpha_perceptual * ycrcb_per[:, :, 0] + (1.0 - alpha_perceptual) * ycrcb_fid[:, :, 0]
    # Lock chroma 80% to fidelity branch to prevent hallucinated color shifts
    chroma_alpha = min(0.25, alpha_perceptual * 0.4)
    out[:, :, 1] = chroma_alpha * ycrcb_per[:, :, 1] + (1.0 - chroma_alpha) * ycrcb_fid[:, :, 1]
    out[:, :, 2] = chroma_alpha * ycrcb_per[:, :, 2] + (1.0 - chroma_alpha) * ycrcb_fid[:, :, 2]
    return cv2.cvtColor(np.clip(np.round(out), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)
