"""Generate publication-grade figures with large, crisp typography
(Times New Roman for English/digits + DFKai-SB / 標楷體 for Traditional Chinese):
  - 5 annotated full-image comparisons + 20 identical-size ROI pairs
  - Figure 1: G-PGDR 4-stage architecture diagram (300 DPI)
  - Figure 2: Stage progression strip on image_3.jpg
  - Figure 3: Multi-generation benchmark ROI grid (Original / RL-TV / Real-ESRGAN / SwinIR-M / VOSR-0.5B / Proposed G-PGDR)
  - Figure 4: Quantitative metrics & Perception-Fidelity Pareto chart
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from config import (
    ASSETS_DIR,
    BENCHMARK_DIR,
    FIGURES_DIR,
    IMAGE_NAMES,
    IMAGE_ROIS,
    INPUT_DIR,
    OUTPUT_DIR,
    SCALE,
    STAGES_DIR,
)

# Register & configure Windows Times New Roman (EN/digits) + DFKai-SB / 標楷體 (CJK)
for _fp in [
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
    r"C:\Windows\Fonts\timesi.ttf",
    r"C:\Windows\Fonts\timesbi.ttf",
    r"C:\Windows\Fonts\kaiu.ttf",
]:
    if Path(_fp).exists():
        font_manager.fontManager.addfont(_fp)

plt.rcParams["font.family"] = ["Times New Roman", "DFKai-SB"]
plt.rcParams["font.serif"] = ["Times New Roman", "DFKai-SB"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False


def draw_roi_boxes(img_bgr: np.ndarray, rois: list, scale: int = 1) -> np.ndarray:
    """Draw bold yellow ROI boxes with large, crisp Times New Roman Bold number badges."""
    canvas = img_bgr.copy()
    thick = max(6, 7 * scale)
    badge_w = int(96 * scale)
    badge_h = int(96 * scale)
    for idx, (x, y, w, h, _label) in enumerate(rois, start=1):
        x0, y0, x1, y1 = x * scale, y * scale, (x + w) * scale, (y + h) * scale
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 215, 255), thick)
        cv2.rectangle(canvas, (x0, y0), (x0 + badge_w, y0 + badge_h), (0, 215, 255), -1)

    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font_size = int(76 * scale)
    times_bold = Path(r"C:\Windows\Fonts\timesbd.ttf")
    font = ImageFont.truetype(str(times_bold), font_size) if times_bold.exists() else ImageFont.load_default()
    for idx, (x, y, w, h, _label) in enumerate(rois, start=1):
        x0, y0 = x * scale, y * scale
        txt = str(idx)
        bbox = draw.textbbox((0, 0), txt, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = x0 + (badge_w - tw) / 2 - bbox[0]
        ty = y0 + (badge_h - th) / 2 - bbox[1]
        draw.text((tx, ty), txt, fill=(15, 15, 15), font=font)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def generate_full_and_roi_comparisons() -> dict:
    manifest = {}
    full_dir = FIGURES_DIR / "full"
    roi_dir = FIGURES_DIR / "rois"
    full_dir.mkdir(parents=True, exist_ok=True)
    roi_dir.mkdir(parents=True, exist_ok=True)

    for name in IMAGE_NAMES:
        stem = Path(name).stem
        orig = cv2.imread(str(INPUT_DIR / name), cv2.IMREAD_COLOR)
        rest = cv2.imread(str(OUTPUT_DIR / f"{stem}_restored.jpg"), cv2.IMREAD_COLOR)
        if orig is None or rest is None:
            raise FileNotFoundError(f"Missing original or restored image for {name}")

        rois = IMAGE_ROIS[name]
        orig_box = draw_roi_boxes(orig, rois, scale=1)
        rest_box = draw_roi_boxes(rest, rois, scale=SCALE)

        p_orig_full = full_dir / f"{stem}_orig_annotated.jpg"
        p_rest_full = full_dir / f"{stem}_rest_annotated.jpg"
        cv2.imwrite(
            str(p_orig_full),
            cv2.resize(orig_box, (1400, 1050), interpolation=cv2.INTER_AREA),
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
        cv2.imwrite(
            str(p_rest_full),
            cv2.resize(rest_box, (1400, 1050), interpolation=cv2.INTER_AREA),
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )

        roi_entries = []
        for idx, (x, y, w, h, label) in enumerate(rois, start=1):
            c_orig = orig[y : y + h, x : x + w]
            c_rest = rest[y * SCALE : (y + h) * SCALE, x * SCALE : (x + w) * SCALE]
            c_orig_eq = cv2.resize(c_orig, (512, 512), interpolation=cv2.INTER_CUBIC)
            c_rest_eq = cv2.resize(c_rest, (512, 512), interpolation=cv2.INTER_AREA)

            p_o = roi_dir / f"{stem}_roi{idx}_orig.jpg"
            p_r = roi_dir / f"{stem}_roi{idx}_rest.jpg"
            cv2.imwrite(str(p_o), c_orig_eq, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(p_r), c_rest_eq, [cv2.IMWRITE_JPEG_QUALITY, 95])
            roi_entries.append(
                {
                    "idx": idx,
                    "label": label,
                    "coords": [x, y, w, h],
                    "orig_path": str(p_o.relative_to(ASSETS_DIR)).replace("\\", "/"),
                    "rest_path": str(p_r.relative_to(ASSETS_DIR)).replace("\\", "/"),
                }
            )

        manifest[name] = {
            "orig_full": str(p_orig_full.relative_to(ASSETS_DIR)).replace("\\", "/"),
            "rest_full": str(p_rest_full.relative_to(ASSETS_DIR)).replace("\\", "/"),
            "rois": roi_entries,
        }

    (FIGURES_DIR / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Visualize] Generated 5 full comparisons + 20 ROI pairs in {FIGURES_DIR}")
    return manifest


def generate_benchmark_crop_grid() -> None:
    """Create side-by-side multi-generation benchmark comparison grid on image_3.jpg ROIs with large labels."""
    target_name = "image_3.jpg"
    stem = "image_3"
    rois = IMAGE_ROIS[target_name]

    method_specs = [
        ("原始影像 (1×)", INPUT_DIR / target_name, 1),
        ("RL-TV (2024)", BENCHMARK_DIR / "rl_tv" / f"{stem}_rl_tv.jpg", 2),
        ("Real-ESRGAN\n(2021)", BENCHMARK_DIR / "realesrgan_x2plus" / f"{stem}_realesrgan_x2plus.jpg", 2),
        ("SwinIR-M\n(Transformer)", BENCHMARK_DIR / "swinir_classical_x2" / f"{stem}_swinir_classical_x2.jpg", 2),
        ("VOSR-0.5B\n(CVPR'26)", BENCHMARK_DIR / "vosr_05b" / f"{stem}.png", 2),
        ("Proposed G-PGDR\n(最終方案)", OUTPUT_DIR / f"{stem}_restored.jpg", 2),
    ]
    available = [(lbl, p, sc) for lbl, p, sc in method_specs if p.exists()]
    imgs = [(lbl, cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB), sc) for lbl, p, sc in available]

    fig, axes = plt.subplots(len(rois), len(imgs), figsize=(len(imgs) * 2.85, len(rois) * 2.85), dpi=200)
    for r_idx, (x, y, w, h, roi_label) in enumerate(rois):
        for c_idx, (m_label, rgb, sc) in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            crop = rgb[y * sc : (y + h) * sc, x * sc : (x + w) * sc]
            crop = cv2.resize(crop, (380, 380), interpolation=cv2.INTER_CUBIC if sc == 1 else cv2.INTER_AREA)
            ax.imshow(crop)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(
                    m_label,
                    fontsize=15.5,
                    fontweight="bold",
                    pad=10,
                    color="#0f766e" if "G-PGDR" in m_label else "#0f172a",
                )
            if c_idx == 0:
                ax.set_ylabel(roi_label, fontsize=15.5, fontweight="bold", rotation=90, labelpad=10)

    plt.tight_layout(pad=0.8)
    out_path = FIGURES_DIR / "benchmark_roi_grid.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Visualize] Saved benchmark grid -> {out_path}")


def generate_stage_progression() -> None:
    """Visualize G-PGDR 4-stage progression on image_3 ROI 1 & 2 with large crisp titles."""
    stage_files = [
        ("原始輸入\n(2704×2028)", INPUT_DIR / "image_3.jpg", 1),
        ("Stage 1\n雙分支超解析基底", STAGES_DIR / "image_3_stage_primary.jpg", 2),
        ("Stage 2\n頻域結構張量融合", STAGES_DIR / "image_3_stage_fused.jpg", 2),
        ("Stage 3\nIBP 幾何一致性約束", STAGES_DIR / "image_3_stage_ibp.jpg", 2),
        ("Stage 4\n溫室光學與細節重建", OUTPUT_DIR / "image_3_restored.jpg", 2),
    ]
    available = [(lbl, p, sc) for lbl, p, sc in stage_files if p.exists()]
    if len(available) < 3:
        return

    rois = IMAGE_ROIS["image_3.jpg"][:2]
    fig, axes = plt.subplots(len(rois), len(available), figsize=(len(available) * 3.1, len(rois) * 3.0), dpi=200)
    for r_idx, (x, y, w, h, roi_label) in enumerate(rois):
        for c_idx, (lbl, p, sc) in enumerate(available):
            rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            crop = rgb[y * sc : (y + h) * sc, x * sc : (x + w) * sc]
            crop = cv2.resize(crop, (380, 380), interpolation=cv2.INTER_CUBIC if sc == 1 else cv2.INTER_AREA)
            ax = axes[r_idx, c_idx]
            ax.imshow(crop)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(
                    lbl,
                    fontsize=15.0,
                    fontweight="bold",
                    pad=10,
                    color="#0f766e" if "Stage 4" in lbl else "#0f172a",
                )
            if c_idx == 0:
                ax.set_ylabel(roi_label, fontsize=15.0, fontweight="bold", labelpad=10)
    plt.tight_layout(pad=0.8)
    out_path = FIGURES_DIR / "stage_progression.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Visualize] Saved stage progression -> {out_path}")


def generate_metric_charts() -> None:
    """Plot high-legibility quantitative charts from metrics_summary.json."""
    m_path = ASSETS_DIR / "metrics_summary.json"
    if not m_path.exists():
        return
    data = json.loads(m_path.read_text(encoding="utf-8"))

    label_map = {
        "original": "Original\n(1×)",
        "rl_tv": "RL-TV\n(2024)",
        "realesrgan_x2plus": "Real-\nESRGAN",
        "swinir_classical_x2": "SwinIR-M\n(Fidelity)",
        "vosr_05b": "VOSR-0.5B\n(CVPR'26)",
        "proposed_gpgdr": "Proposed\nG-PGDR",
    }
    order = [k for k in label_map if k in data]
    labels = [label_map[k] for k in order]
    colors = ["#94a3b8" for _ in order]
    if "vosr_05b" in order:
        colors[order.index("vosr_05b")] = "#f97316"  # Orange highlight (high NR-IQA but low SSIM hallucination)
    if "proposed_gpgdr" in order:
        colors[order.index("proposed_gpgdr")] = "#0f766e"  # Teal hero

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=240)

    # 1. NIQE (lower is better)
    niqe = [data[k]["average"]["niqe"] for k in order]
    bars = axes[0].bar(labels, niqe, color=colors, width=0.58, edgecolor="#1e293b", linewidth=0.8)
    axes[0].set_title("NIQE ↓ (越低越自然)", fontsize=15.5, fontweight="bold", pad=10)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].tick_params(axis="x", labelsize=11.5)
    axes[0].tick_params(axis="y", labelsize=11.5)
    axes[0].set_ylim(0, max(niqe) * 1.18)
    for b, v in zip(bars, niqe):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold")

    # 2. RMS Contrast (higher is better clarity / dehazing)
    rms = [data[k]["average"]["rms_contrast"] for k in order]
    bars = axes[1].bar(labels, rms, color=colors, width=0.58, edgecolor="#1e293b", linewidth=0.8)
    axes[1].set_title("RMS 對比度 ↑ (去霧與清透度)", fontsize=15.5, fontweight="bold", pad=10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].tick_params(axis="x", labelsize=11.5)
    axes[1].tick_params(axis="y", labelsize=11.5)
    axes[1].set_ylim(40, max(rms) * 1.12)
    for b, v in zip(bars, rms):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold")

    # 3. Clarity (Tenengrad or RMS) vs Zero-Hallucination Fidelity (Downsampled SSIM)
    ssims = [data[k]["average"]["down_ssim"] for k in order]
    edges = [data[k]["average"]["edge_corr"] for k in order]
    offsets = {
        "vosr_05b": (14, 12),
        "proposed_gpgdr": (-10, -20),
        "original": (-8, -22),
        "realesrgan_x2plus": (-56, 2),
        "rl_tv": (-4, 12),
        "swinir_classical_x2": (-72, -8),
    }
    for i, k in enumerate(order):
        sz = 220 if k == "proposed_gpgdr" else 110
        marker = "*" if k == "proposed_gpgdr" else "o"
        axes[2].scatter(ssims[i], rms[i], s=sz, c=colors[i], marker=marker, edgecolors="#0f172a", linewidths=1.0, zorder=4)
        clean_lbl = label_map[k].replace("-\n", "-").replace("\n", " ")
        use_arrow = dict(arrowstyle="-", color="#94a3b8", lw=0.8) if k in ("realesrgan_x2plus", "swinir_classical_x2") else None
        axes[2].annotate(
            clean_lbl,
            (ssims[i], rms[i]),
            textcoords="offset points",
            xytext=offsets.get(k, (0, 10)),
            ha="center",
            fontsize=10.5,
            fontweight="bold" if k == "proposed_gpgdr" else "normal",
            color="#0f766e" if k == "proposed_gpgdr" else "#0f172a",
            arrowprops=use_arrow,
        )
    axes[2].set_title("清透對比度 vs 零幻覺結構保真度", fontsize=15.5, fontweight="bold", pad=10)
    axes[2].set_xlabel("Downsampled Structural SSIM ↑ (零幻覺)", fontsize=12.5, fontweight="bold")
    axes[2].set_ylabel("RMS 對比度 ↑", fontsize=12.5, fontweight="bold")
    axes[2].tick_params(axis="both", labelsize=11.5)
    axes[2].set_xlim(min(ssims) - 0.03, 1.03)
    axes[2].set_ylim(min(rms) - 3.0, max(rms) + 3.5)
    axes[2].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(pad=1.2)
    out_path = FIGURES_DIR / "metrics_comparison.png"
    plt.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Visualize] Saved metric comparison chart -> {out_path}")


def generate_pipeline_diagram() -> None:
    """Render high-DPI G-PGDR 4-stage architecture diagram with large, bold DFKai-SB + Times New Roman."""
    cfg_path = ASSETS_DIR / "pipeline_config.json"
    p = json.loads(cfg_path.read_text(encoding="utf-8"))["params"] if cfg_path.exists() else {
        "hf_swin_weight": 0.18,
        "ibp_iters": 2,
        "dehaze_omega": 0.38,
        "b_neutralize": 4.2,
        "clahe_clip": 1.75,
        "local_detail_gain": 0.52,
        "vibrance": 1.42,
    }

    fig, ax = plt.subplots(figsize=(13.6, 3.6), dpi=300)
    ax.set_xlim(0, 1080)
    ax.set_ylim(0, 260)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")

    def draw_box(x, y, w, h, fc, ec, lw, lines):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=10",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
        ax.add_patch(box)
        cx = x + w / 2.0
        for dy, text, color, fs, fw in lines:
            ax.text(cx, y + dy, text, color=color, fontsize=fs, fontweight=fw,
                    ha="center", va="center", zorder=3)

    # Input
    draw_box(12, 82, 132, 96, "#0f172a", "#0f172a", 1.4, [
        (68, "輸入影像", "#ffffff", 13.0, "bold"),
        (41, "2704 × 2028", "#e2e8f0", 11.0, "bold"),
        (17, "Stage 0 退化診斷", "#5eead4", 10.2, "bold"),
    ])

    # Stage 1A: Real-ESRGAN x2plus
    draw_box(180, 148, 206, 94, "#dbeafe", "#2563eb", 1.8, [
        (68, "Branch A：盲去壓縮主力", "#1e3a8a", 12.0, "bold"),
        (41, "Real-ESRGAN x2plus", "#1d4ed8", 10.8, "bold"),
        (17, "去 JPEG 塊效應 · 平坦區零噪", "#1e40af", 9.8, "normal"),
    ])

    # Stage 1B: SwinIR-M
    draw_box(180, 18, 206, 94, "#e2e8f0", "#475569", 1.8, [
        (68, "Branch B：幾何保真錨點", "#0f172a", 12.0, "bold"),
        (41, "SwinIR-M x2 (BF16)", "#334155", 10.8, "bold"),
        (17, "SSIM=0.9979 · 亞像素邊緣", "#0f766e", 9.8, "normal"),
    ])

    # Stage 2 + 3: Fusion + IBP
    draw_box(426, 62, 240, 136, "#ccfbf1", "#0f766e", 2.0, [
        (108, "Stage 2 & 3：頻域融合＋IBP", "#0f172a", 12.2, "bold"),
        (77, "結構張量遮罩自適應融合", "#0f766e", 10.6, "bold"),
        (49, f"高頻 SwinIR 權重 = {p.get('hf_swin_weight', 0.18):.2f}", "#134e4a", 10.2, "normal"),
        (21, f"迭代反投影 IBP ({p.get('ibp_iters', 2)} 次幾何鎖定)", "#134e4a", 10.0, "normal"),
    ])

    # Stage 4: Greenhouse Optical + Detail
    draw_box(704, 62, 232, 136, "#fef3c7", "#d97706", 2.0, [
        (108, "Stage 4：溫室物理光學重建", "#78350f", 12.2, "bold"),
        (77, f"亮部保護去霧 (ω={p.get('dehaze_omega', 0.38):.2f})＋Lab 校色", "#92400e", 10.2, "bold"),
        (49, f"雙尺度結構張量細節 (g={p.get('local_detail_gain', 0.52):.2f})", "#92400e", 10.0, "normal"),
        (21, f"CLAHE {p.get('clahe_clip', 1.75):.2f} · Vibrance {p.get('vibrance', 1.42):.2f}", "#92400e", 10.0, "normal"),
    ])

    # Output
    draw_box(968, 82, 102, 96, "#0f766e", "#0f766e", 1.4, [
        (68, "最終輸出", "#ffffff", 12.5, "bold"),
        (41, "5408×4056", "#ccfbf1", 10.8, "bold"),
        (17, "零幻覺驗收", "#99f6e4", 10.0, "bold"),
    ])

    arrow_kw = dict(arrowstyle="-|>,head_width=0.45,head_length=0.65", color="#334155", lw=2.0, zorder=1)
    for (x1, y1), (x2, y2) in [
        ((144, 146), (179, 195)),
        ((144, 114), (179, 65)),
        ((386, 195), (425, 146)),
        ((386, 65), (425, 114)),
        ((666, 130), (703, 130)),
        ((936, 130), (967, 130)),
    ]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=arrow_kw)

    out_path = FIGURES_DIR / "pipeline_diagram.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#f8fafc")
    plt.close(fig)
    print(f"[Visualize] Saved pipeline diagram -> {out_path}")


def main() -> None:
    generate_full_and_roi_comparisons()
    generate_benchmark_crop_grid()
    generate_stage_progression()
    generate_metric_charts()
    generate_pipeline_diagram()


if __name__ == "__main__":
    main()
