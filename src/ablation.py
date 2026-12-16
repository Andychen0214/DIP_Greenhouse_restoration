"""Ablation study for G-PGDR (Greenhouse Physics-Guided & Frequency-Decoupled Restoration)
on image_3.jpg, quantifying each custom module's contribution:
  1. Baseline: Real-ESRGAN x2plus (off-the-shelf)
  2. + Frequency-Decoupled Structure-Tensor Fusion (× SwinIR-M)
  3. + Iterative Back-Projection (IBP Geometric Consistency)
  4. + Dehaze & Lab White Balance only (no dual-scale detail)
  5. + Full G-PGDR (Dehaze + WB + Structure-Tensor Dual-Scale Detail & Vibrance)
"""

from __future__ import annotations

import json

import cv2
import torch

from config import ASSETS_DIR, BENCHMARK_DIR, INPUT_DIR, OUTPUT_DIR
from greenhouse_restorer import (
    frequency_structure_fusion,
    greenhouse_optical_and_detail_restore,
    iterative_back_projection,
)
from metrics import (
    compute_sharpness_contrast,
    compute_structural_consistency,
    eval_nr_iqa_tiled,
    load_iqa_metrics,
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    iqa = load_iqa_metrics(device)

    orig_bgr = cv2.imread(str(INPUT_DIR / "image_3.jpg"), cv2.IMREAD_COLOR)
    esr_bgr = cv2.imread(str(BENCHMARK_DIR / "realesrgan_x2plus" / "image_3_realesrgan_x2plus.jpg"), cv2.IMREAD_COLOR)
    swin_bgr = cv2.imread(str(BENCHMARK_DIR / "swinir_classical_x2" / "image_3_swinir_classical_x2.jpg"), cv2.IMREAD_COLOR)
    final_bgr = cv2.imread(str(OUTPUT_DIR / "image_3_restored.jpg"), cv2.IMREAD_COLOR)

    fused_bgr = frequency_structure_fusion(esr_bgr, swin_bgr, hf_swin_weight=0.18, base_swin_weight=0.15)
    ibp_bgr = iterative_back_projection(fused_bgr, orig_bgr, iterations=2, step_size=0.18)
    optical_only_bgr = greenhouse_optical_and_detail_restore(
        ibp_bgr,
        dehaze_omega=0.38,
        wb_strength=0.62,
        b_neutralize=4.2,
        clahe_clip=1.75,
        local_detail_gain=0.0,
        mid_contrast_gain=0.0,
        vibrance=1.42,
        gamma=0.93,
    )
    no_ibp_final = greenhouse_optical_and_detail_restore(
        fused_bgr,
        dehaze_omega=0.38,
        wb_strength=0.62,
        b_neutralize=4.2,
        clahe_clip=1.75,
        local_detail_gain=0.52,
        mid_contrast_gain=0.20,
        vibrance=1.42,
        gamma=0.93,
    )

    stages = [
        ("(1) Real-ESRGAN x2plus (單一基線)", esr_bgr),
        ("(2) + 頻域結構張量融合 (× SwinIR-M)", fused_bgr),
        ("(3) + 迭代反投影約束 (IBP 幾何鎖定)", ibp_bgr),
        ("(4) + 溫室物理去霧與白平衡 (無微細節)", optical_only_bgr),
        ("(5) 無 IBP 之完整光學與微細節重建", no_ibp_final),
        ("(6) 完整 G-PGDR 最終方案 (全部模組)", final_bgr),
    ]

    rows = []
    for label, img in stages:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tenengrad, rms = compute_sharpness_contrast(img)
        d_ssim, e_corr = compute_structural_consistency(orig_bgr, img)
        row = {
            "label": label,
            "niqe": round(eval_nr_iqa_tiled(iqa["niqe"], rgb, device), 4),
            "brisque": round(eval_nr_iqa_tiled(iqa["brisque"], rgb, device), 4),
            "musiq": round(eval_nr_iqa_tiled(iqa["musiq"], rgb, device), 4),
            "clipiqa": round(eval_nr_iqa_tiled(iqa["clipiqa"], rgb, device), 4),
            "tenengrad": round(tenengrad, 2),
            "rms_contrast": round(rms, 2),
            "down_ssim": round(d_ssim, 4),
            "edge_corr": round(e_corr, 4),
        }
        rows.append(row)
        print(
            f"[Ablation] {label:36s} | NIQE={row['niqe']:.2f} | BRISQUE={row['brisque']:.2f} | "
            f"MUSIQ={row['musiq']:.2f} | Tenengrad={row['tenengrad']:.0f} | "
            f"SSIM={row['down_ssim']:.4f} | Edge={row['edge_corr']:.4f} | RMS={row['rms_contrast']:.2f}"
        )

    out_path = ASSETS_DIR / "ablation_summary.json"
    out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved ablation summary to {out_path}")


if __name__ == "__main__":
    main()
