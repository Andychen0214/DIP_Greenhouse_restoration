"""Global configuration for DIP Final Project: Low-Quality Image Restoration & 2x Super-Resolution."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "example_input"
OUTPUT_DIR = PROJECT_ROOT / "example_output"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
ASSETS_DIR = PROJECT_ROOT / "report_assets"
BENCHMARK_DIR = ASSETS_DIR / "benchmarks"
STAGES_DIR = ASSETS_DIR / "stages"
FIGURES_DIR = ASSETS_DIR / "figures"
REPORT_DIR = PROJECT_ROOT / "report"

# Metadata for report cover
STUDENT_ID = "YOUR_STUDENT_ID"
STUDENT_NAME = "YOUR_NAME"
REPORT_TITLE = "低品質影像復原與超解析度重建"
REPORT_SUBTITLE = "Low-Quality Image Restoration and Super-Resolution: Greenhouse Physics-Guided & Frequency-Decoupled Pipeline (G-PGDR)"

IMAGE_NAMES = [f"image_{i}.jpg" for i in range(1, 6)]
INPUT_SIZE = (2704, 2028)   # (W, H)
TARGET_SIZE = (5408, 4056)  # (W, H) = 2x
SCALE = 2

# 4 representative ROIs per image in original (2704 x 2028) coordinates: (x, y, w, h, label)
# Each ROI covers: 1=果實, 2=莖條與固定夾, 3=果串, 4=葉片與白繩網格
IMAGE_ROIS = {
    "image_1.jpg": [
        (580, 1180, 320, 320, "1. 果實"),
        (1320, 560, 320, 320, "2. 莖條與固定夾"),
        (1140, 1480, 320, 320, "3. 果串"),
        (2320, 960, 320, 320, "4. 葉片與枝條"),
    ],
    "image_2.jpg": [
        (180, 1020, 320, 320, "1. 果實"),
        (780, 340, 320, 320, "2. 莖條與固定夾"),
        (1840, 1520, 320, 320, "3. 果串"),
        (1160, 1620, 320, 320, "4. 葉片與網格"),
    ],
    "image_3.jpg": [
        (360, 520, 360, 360, "1. 果實"),
        (1460, 540, 360, 360, "2. 莖條與固定夾"),
        (1700, 920, 420, 420, "3. 果串"),
        (1660, 1580, 360, 360, "4. 葉片"),
    ],
    "image_4.jpg": [
        (1940, 820, 340, 340, "1. 果實"),
        (1620, 680, 320, 320, "2. 莖條與固定夾"),
        (980, 1620, 340, 340, "3. 果串"),
        (2280, 1320, 340, 340, "4. 葉片與果實"),
    ],
    "image_5.jpg": [
        (520, 520, 340, 340, "1. 果實"),
        (360, 880, 320, 320, "2. 莖條與固定夾"),
        (1400, 940, 360, 360, "3. 果串"),
        (1940, 1380, 360, 360, "4. 葉片與果串"),
    ],
}

# Ensure base directories exist
for d in [OUTPUT_DIR, WEIGHTS_DIR, ASSETS_DIR, BENCHMARK_DIR, STAGES_DIR, FIGURES_DIR, REPORT_DIR]:
    d.mkdir(parents=True, exist_ok=True)
