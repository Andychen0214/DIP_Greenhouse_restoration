# Greenhouse Tomato Image Restoration & 2× Super-Resolution (G-PGDR)

> 本專案為**國立陽明交通大學（National Yang Ming Chiao Tung University, NYCU）歐陽蒙教授**所開設之**「影像處理（Digital Image Processing）」**課程期末專題研究。

- **任務目標**：針對 5 張實地拍攝之低品質溫室番茄影像（`2704×2028`），在嚴格保留果實、葉片、枝條、固定夾與白色懸吊網格幾何結構與數量的前提下，完成去霧、去噪、消除 JPEG 壓縮失真與 **2× 超解析度重建**（輸出 `5408×4056`）。

---

## 視覺復原成果範例（Original `2704×2028` vs. Proposed G-PGDR `5408×4056`）

所有 5 張原始範例影像位於 [`example_input/`](example_input/)，對應之 `5408×4056` 復原成果位於 [`example_output/`](example_output/)。以下以溫室霧感與模糊最顯著的 `image_3.jpg` 為範例展示復原前後對照：

### 全圖對照（含 4 組代表性 ROI 標註）

| 原始影像（`2704×2028`） | Proposed G-PGDR 復原重建（`5408×4056`） |
| :---: | :---: |
| ![Original Full](assets/image_3_orig_annotated.jpg) | ![Restored Full](assets/image_3_rest_annotated.jpg) |
| 明顯棚膜散射霧感、暖黃色偏、對比不足與 JPEG 模糊 | 霧感徹底消除、白繩純白筆直、果實透亮飽滿、葉脈立體清晰 |

### 四組局部特寫（同尺寸並排：原始 1× vs. 復原重建 2×）

| 觀察區域 | 原始影像 (1×) | Proposed G-PGDR (2×) | 復原改善重點 |
| :---: | :---: | :---: | :--- |
| **1. 果實** | <img src="assets/image_3_roi1_orig.jpg" width="240"/> | <img src="assets/image_3_roi1_rest.jpg" width="240"/> | 果皮光滑飽滿零噪點、細莖輪廓清晰、白色背景純白無黑斑 |
| **2. 莖條與固定夾** | <img src="assets/image_3_roi2_orig.jpg" width="240"/> | <img src="assets/image_3_roi2_rest.jpg" width="240"/> | 藍色固定夾鮮明銳利、白色尼龍懸吊細繩筆直乾淨、零振鈴光暈 |
| **3. 果串** | <img src="assets/image_3_roi3_orig.jpg" width="240"/> | <img src="assets/image_3_roi3_rest.jpg" width="240"/> | 成熟／未熟果實立體層次分明、果實數量與位置 100% 保留 |
| **4. 葉片與栽培袋** | <img src="assets/image_3_roi4_orig.jpg" width="240"/> | <img src="assets/image_3_roi4_rest.jpg" width="240"/> | 鋸齒葉緣與葉脈清晰銳利、下方白色栽培袋平整純白零偽紋理 |

---

## 為什麼我們的方法比單一開源 SOTA 模型更好？

在溫室農業場景中，直接套用現成開源超解析模型會遇到嚴重的領域落差。我們橫向實測跨越 **2021–2026 四個世代**之模型（`RL-TV`、`Real-ESRGAN x2plus`、`SwinIR-M x2`、CVPR 2026 `VOSR-0.5B`），並透過局部特寫與雙重指標揭露關鍵原因：

![Multi-Generation Benchmark ROI Grid](assets/benchmark_roi_grid.png)

### 關鍵分析（Why G-PGDR Wins）
1. **戳破擴散模型與 NR-IQA 指標的盲點（為何棄用純 `VOSR-0.5B`）**：
   - CVPR 2026 `VOSR-0.5B` 雖在無參考指標（`NIQE=3.08`, `BRISQUE=22.89`）看似極佳，但從上圖第 5 欄可清楚看到：潛空間擴散模型會在密集葉片與白色栽培袋上**幻覺出大量「碎裂迷彩偽紋理與黑斑」**，導致下採樣結構保真度 `SSIM` 暴跌至 **`0.8396`**、`Edge Correlation` 跌至 **`0.7787`**，嚴重破壞農業影像的真實幾何。
2. **傳統方法與單一 SR 模型的侷限**：
   - `RL-TV (2024)` 僅做輕微去卷積銳化，無法消除低解析模糊與霧感。
   - `Real-ESRGAN x2plus (2021)` 去壓縮乾淨但缺乏溫室物理光學校正，畫面仍灰黃偏軟。
   - `SwinIR-M x2` 幾何保真度最高（`SSIM=0.9979`），但對真實世界 JPEG 壓縮與模糊恢復有限。
3. **G-PGDR 的物理＋頻域專屬解法**：
   - **結構張量（Structure Tensor）自適應頻域融合**：平坦栽培袋與光滑果皮遮罩 $M(x) \approx 0$（100% 鎖定零噪平滑），只在葉脈、白繩與固定夾邊緣精準融合 `SwinIR-M` 幾何微邊緣。
   - **迭代反投影幾何約束（IBP）**：強制 `5408×4056` 輸出下採樣回 `2704×2028` 後與原圖結構對齊，物理層面鎖死果實數量與支架拓撲（`SSIM=0.9506`、`Edge Corr=0.9541`）。
   - **溫室專屬光學與無振鈴微細節重建**：針對 Stage 0 診斷出的棚膜散射霧感（DCP 0.14–0.21）與暖黃色偏（Lab `b* +11.4~+13.4`），施以**亮部保護引導濾波暗通道去霧**（防白袋發灰）、**Lab 中性區減黃**與**`tanh` 軟截斷雙尺度細節增強**，讓清晰度梯度（Tenengrad）較 Real-ESRGAN 基線提升 **+90.9%**、RMS 對比度達全場最高 **`64.75`**（+17.3%），同時維持零光暈與零幻覺。

---

## 核心架構與階段演進（G-PGDR Pipeline）

![G-PGDR Architecture](assets/pipeline_diagram.png)

![Stage Progression](assets/stage_progression.png)

---

## 量化評估與消融實驗

### 1. 跨世代模型基準比較（5 張影像平均）

![Metrics Comparison & Pareto](assets/metrics_comparison.png)

| 方法與世代 | NIQE ↓ | BRISQUE ↓ | Down. SSIM ↑ (零幻覺) | Edge Corr ↑ | RMS 對比度 ↑ | 單張耗時 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 原始影像 (Original 1×) | 4.76 | 43.18 | 1.0000 | 1.0000 | 55.22 | — |
| RL-TV (Photonics 2024) | 6.14 | 51.19 | 0.9755 | 0.9764 | 57.47 | 1.45 s |
| Real-ESRGAN x2plus (ICCVW 2021) | 5.36 | 39.64 | 0.9755 | 0.9692 | 56.31 | 7.21 s |
| SwinIR-M x2 (ICCVW 2021) | 5.82 | 45.99 | **0.9979** | **0.9992** | 55.32 | 73.90 s |
| VOSR-0.5B (CVPR 2026，有迷彩幻覺) | 3.08 | 22.89 | 0.8396 | 0.7787 | 56.69 | 87.76 s |
| **Proposed G-PGDR (最終方案)** | **4.45** | **38.32** | **0.9506** | **0.9541** | **64.75** | **91.4 s** |

### 2. G-PGDR 模組消融實驗（`image_3.jpg`）

| 消融設定 | NIQE ↓ | BRISQUE ↓ | Tenengrad 清晰度 ↑ | Down. SSIM ↑ | Edge Corr ↑ | RMS 對比 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| (1) Real-ESRGAN x2plus (單一基線) | 5.58 | 43.47 | 4262 | 0.9775 | 0.9728 | 52.88 |
| (2) + 頻域結構張量融合 (× SwinIR-M) | 5.78 | 45.61 | 4020 | 0.9824 | 0.9794 | 52.71 |
| (3) + 迭代反投影約束 (IBP 幾何鎖定) | 5.80 | 45.66 | 3800 | **0.9868** | **0.9859** | 52.49 |
| (4) + 溫室物理去霧與白平衡 (無微細節) | 4.79 | 41.80 | 7457 | 0.9556 | 0.9566 | 61.68 |
| (5) 無 IBP 之完整光學與微細節重建 | 4.45 | 40.30 | **8448** | 0.9452 | 0.9491 | **62.82** |
| **(6) 完整 G-PGDR 最終方案 (全部模組)** | **4.42** | **39.86** | **8134** | **0.9490** | **0.9541** | **62.76** |

---

## 執行環境與一鍵重現步驟

- **硬體／系統**：Windows 11, NVIDIA GeForce RTX 3060 12GB (CUDA 12.8)
- **Python 環境**：Python 3.10 + PyTorch 2.8.0+cu128

```powershell
# 1. 安裝相依套件（建議使用具備 PyTorch CUDA 之 Python 3.10 環境）
pip install -r requirements.txt

# 2. Stage 0 退化診斷 + 基準模型推論（自動下載官方預訓練權重至 weights/）
python src/profiling.py
python src/traditional.py
python src/dl_models.py --models realesrgan_x2plus swinir_classical_x2

# 3. （選配）執行 CVPR 2026 VOSR-0.5B 作為跨世代比較基準
python src/run_vosr.py --tile-size 1024 --tile-overlap 128 --vae-tile-size 1024

# 4. 執行溫室專屬 G-PGDR 管線 -> 產出 example_output/image_1_restored.jpg ~ image_5_restored.jpg (5408×4056)
python src/greenhouse_restorer.py

# 5. 量化評估、消融實驗與高清晰圖表繪製
python src/metrics.py
python src/ablation.py
python src/visualize.py
```

### 專案結構

```text
.
├── assets/                     # README 展示用架構圖、基準對照圖與 ROI 範例圖
├── example_input/              # 5 張原始溫室番茄範例影像 (2704×2028)
├── example_output/             # 5 張 G-PGDR 復原範例成果 (5408×4056)
├── src/                        # 完整模組化原始碼
├── requirements.txt            # 相依套件清單
└── README.md                   # 本專案說明
```
