"""Domain-Specific Self-Supervised Fine-Tuning for Greenhouse Tomato Super-Resolution.

Instead of blindly relying on off-the-shelf weights trained on generic datasets (DIV2K/Flickr2K),
this script adapts RRDBNet-x2 directly to the greenhouse tomato domain using internal-image
self-supervised learning (inspired by ZSSR / Real-World Degradation Modeling):
  1. Extracts high-detail HR patches from the 5 greenhouse images (tomatoes, stems, clips,
     white nylon trellis strings, serrated leaves) with light pre-cleaning.
  2. Synthesizes realistic greenhouse LR degradations matching Stage 0 profiling:
     anisotropic/isotropic blur + bicubic/area 2x downsampling + JPEG compression (QF 65-88)
     + mild sensor noise.
  3. Fine-tunes RRDBNet-x2 with a composite structure-preserving loss:
       L = L_Charbonnier + 0.25 * L_SobelEdge + 0.08 * L_FFT + 0.02 * L_Anchor
     where L_Anchor softly regularizes toward pretrained RRDBNet weights to prevent forgetting
     or hallucination while sharpening greenhouse-specific edges and fine strings.

Output:
  weights/greenhouse_rrdb_x2_adapted.pth
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from spandrel import ModelLoader

from config import ASSETS_DIR, IMAGE_NAMES, INPUT_DIR, WEIGHTS_DIR


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synthesize_greenhouse_lr(hr_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic greenhouse degradation matching Stage 0 measurements."""
    h, w = hr_bgr.shape[:2]
    img = hr_bgr

    # 1. Mild optical / defocus blur (matching Laplacian variance drop)
    if rng.random() < 0.85:
        sigma = float(rng.uniform(0.45, 1.15))
        ksize = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma)

    # 2. 2x downsampling with mixed kernel
    interp = cv2.INTER_AREA if rng.random() < 0.6 else cv2.INTER_CUBIC
    lr = cv2.resize(img, (w // 2, h // 2), interpolation=interp)

    # 3. Realistic JPEG compression (matching Stage 0 blockiness 1.27-1.35)
    if rng.random() < 0.90:
        qf = int(rng.integers(64, 88))
        ok, enc = cv2.imencode(".jpg", lr, [int(cv2.IMWRITE_JPEG_QUALITY), qf])
        if ok:
            lr = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    # 4. Mild sensor noise (matching Stage 0 sigma ~0.9-1.4)
    if rng.random() < 0.70:
        noise_std = float(rng.uniform(0.6, 2.0))
        noise = rng.normal(0.0, noise_std, size=lr.shape).astype(np.float32)
        lr = np.clip(lr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return lr


def collect_greenhouse_patches(patch_size: int = 192, patches_per_img: int = 96) -> list[np.ndarray]:
    """Sample texture-rich patches from all 5 greenhouse images (preferring fruits, leaves, strings)."""
    rng = np.random.default_rng(42)
    patches: list[np.ndarray] = []

    for name in IMAGE_NAMES:
        bgr = cv2.imread(str(INPUT_DIR / name), cv2.IMREAD_COLOR)
        # Light bilateral pre-clean on HR targets so the network learns clean edges, not input JPEG blocks
        bgr_clean = cv2.bilateralFilter(bgr, d=5, sigmaColor=14, sigmaSpace=14)
        h, w = bgr_clean.shape[:2]
        gray = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2GRAY)
        grad = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2

        candidates = []
        for _ in range(patches_per_img * 4):
            y = int(rng.integers(0, h - patch_size))
            x = int(rng.integers(0, w - patch_size))
            score = float(np.mean(grad[y : y + patch_size, x : x + patch_size]))
            candidates.append((score, x, y))

        # Keep top-scoring 70% (rich edges/fruits/strings) + 30% random (flat trays/stems for smoothness)
        candidates.sort(key=lambda t: t[0], reverse=True)
        n_top = int(patches_per_img * 0.72)
        selected = candidates[:n_top] + random.sample(candidates[n_top:], patches_per_img - n_top)
        for _sc, x, y in selected:
            patches.append(bgr_clean[y : y + patch_size, x : x + patch_size].copy())

    return patches


class SobelEdgeLoss(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device)
        ky = kx.t()
        self.register_buffer("kx", kx.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("ky", ky.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        px = F.conv2d(pred, self.kx, padding=1, groups=3)
        py = F.conv2d(pred, self.ky, padding=1, groups=3)
        tx = F.conv2d(target, self.kx, padding=1, groups=3)
        ty = F.conv2d(target, self.ky, padding=1, groups=3)
        return F.l1_loss(px, tx) + F.l1_loss(py, ty)


def fft_amplitude_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pf = torch.fft.rfft2(pred.float(), norm="ortho")
    tf = torch.fft.rfft2(target.float(), norm="ortho")
    return F.l1_loss(torch.abs(pf), torch.abs(tf))


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    return torch.mean(torch.sqrt(diff * diff + eps * eps))


def train_domain_adapted_rrdb(
    steps: int = 240,
    batch_size: int = 8,
    patch_size: int = 192,
    lr: float = 4e-5,
) -> dict:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_weight = WEIGHTS_DIR / "RealESRGAN_x2plus.pth"
    if not base_weight.exists():
        raise FileNotFoundError(f"Base weight missing: {base_weight}")

    print(f"[DomainSR] Loading base RRDBNet-x2 from {base_weight} on {device}...")
    model_desc = ModelLoader(device=device).load_from_file(base_weight)
    model = model_desc.model.to(device)
    model.train()

    # Keep frozen anchor parameters (last upsampling & conv layers + full EMA anchor)
    # Fine-tune all conv layers gently with anchor regularization so pretrained prior is preserved
    anchor_params = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }

    patches = collect_greenhouse_patches(patch_size=patch_size, patches_per_img=100)
    print(f"[DomainSR] Collected {len(patches)} greenhouse training patches ({patch_size}x{patch_size}).")

    edge_criterion = SobelEdgeLoss(device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=5e-6)

    rng = np.random.default_rng(123)
    t0 = time.perf_counter()
    loss_history = []

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for step in range(1, steps + 1):
        hr_batch = []
        lr_batch = []
        idxs = rng.integers(0, len(patches), size=batch_size)
        for idx in idxs:
            hr = patches[int(idx)]
            # Geometric augmentation (flip / 90-deg rot)
            if rng.random() < 0.5:
                hr = cv2.flip(hr, 1)
            if rng.random() < 0.5:
                hr = cv2.flip(hr, 0)
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                hr = np.rot90(hr, k_rot).copy()

            lr_im = synthesize_greenhouse_lr(hr, rng)
            hr_rgb = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            lr_rgb = cv2.cvtColor(lr_im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            hr_batch.append(np.transpose(hr_rgb, (2, 0, 1)))
            lr_batch.append(np.transpose(lr_rgb, (2, 0, 1)))

        hr_t = torch.from_numpy(np.stack(hr_batch)).to(device)
        lr_t = torch.from_numpy(np.stack(lr_batch)).to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pred = model(lr_t)
            l_charb = charbonnier_loss(pred, hr_t)
            l_edge = edge_criterion(pred, hr_t)
            l_fft = fft_amplitude_loss(pred, hr_t)

            # Elastic anchor regularization toward pretrained weights
            l_anchor = torch.tensor(0.0, device=device)
            for name, p in model.named_parameters():
                if p.requires_grad:
                    l_anchor = l_anchor + F.mse_loss(p, anchor_params[name], reduction="mean")
            l_anchor = l_anchor / max(1, len(anchor_params))

            loss = l_charb + 0.22 * l_edge + 0.06 * l_fft + 2.0 * l_anchor

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        loss_val = float(loss.item())
        loss_history.append(loss_val)
        if step == 1 or step % 40 == 0 or step == steps:
            print(
                f"[DomainSR] Step {step:3d}/{steps} | total={loss_val:.4f} "
                f"(charb={l_charb.item():.4f}, edge={l_edge.item():.4f}, fft={l_fft.item():.4f}) "
                f"| elapsed={time.perf_counter()-t0:.1f}s"
            )

    elapsed = round(time.perf_counter() - t0, 2)
    out_weight = WEIGHTS_DIR / "greenhouse_rrdb_x2_adapted.pth"
    torch.save({"params_ema": model.state_dict()}, str(out_weight))
    print(f"[DomainSR] Saved domain-adapted weight -> {out_weight} ({elapsed}s)")

    summary = {
        "base_weight": base_weight.name,
        "output_weight": out_weight.name,
        "steps": steps,
        "batch_size": batch_size,
        "patch_size": patch_size,
        "num_patches": len(patches),
        "learning_rate": lr,
        "train_time_sec": elapsed,
        "initial_loss": round(loss_history[0], 5),
        "final_loss": round(float(np.mean(loss_history[-10:])), 5),
    }
    (ASSETS_DIR / "domain_adaptation_log.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    train_domain_adapted_rrdb()
