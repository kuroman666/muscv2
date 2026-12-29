# MuSc-V2 — Zero-Shot & Training-Free 高解析度無 GT 晶圓瑕疵抓漏系統

本專案基於 **MuSc-V2 (TPAMI 2026 / arXiv:2511.10047v2)** 打造全自動、**完全免訓練（Training-Free）** 且 **零標註樣本（Zero-Shot / Zero-GT）** 的工業視覺與晶圓瑕疵異常偵測管線。

與需要挑選 Golden Support Set 並微調訓練的模型不同，**MuSc-V2 直接透過盲池內影像彼此之間的跨圖塊互評機制（Mutual Scoring Mechanism, MSM）與全域鄰域重評（RsCon）** 找出隔離的異常瑕疵，天生具備 **0 訓練時間、0 過擬合風險** 的優勢，同時完整還原原論文核心並針對廠內高解析度晶圓與高顯存 GPU 環境完成落地優化：

* **Step 0 自動方向對齊與逆轉還原（`--align_mode`）**：
  * 自動以資料集第 1 張圖為基準，透過「粗搜（每 5°）＋精搜（±5° 內每 0.5°）」將其餘晶圓旋轉對齊後再切塊，解決機台拍攝轉向問題。
  * 推論前圓形遮罩先在未旋轉原圖上套用，再同步旋轉影像與圓心座標，確保手動指定的 `MASK_CX / MASK_CY` 100% 精準對齊。
  * **原圖無損輸出**：Step 3 縫合與防誤報濾波後，熱力圖會自動依負旋轉角逆轉回原圖方向，所有輸出的 `.npy`、三合一對照圖與 1:1 紅框圖皆直接疊在未旋轉的原圖上。
* **完整還原 MuSc-V2 原論文核心（Position-wise SNAMD + MSM + 全晶圓級 RsCon）**：
  * **Position-wise 同座標分批互評**：依 `(y, x)` 座標將切塊分組（邊緣只跟邊緣比、中心只跟中心比），單批記憶體僅取決於總晶圓數 $N$。
  * **SNAMD（SWPooling 多尺度融合壓縮）**：對每層特徵進行 L2 正規化後，以相似度加權池化（Similarity-Weighted Pooling）融合多尺度鄰域（`r=1,3,5`）並壓縮回原維度，每層僅需執行 1 次 MSM 互評（提速 3 倍）。
  * **MSM（跨片互評）**：排除同母圖切塊，並依原論文取最低距離前 **30%** 做區間平均（IA）。支援 `MAX_PEER_TILES=0`（100% $N \times N$ 全體互評）或指定上限（如 `150`–`300`）。
  * **全晶圓級 RsCon（k=7 WMO 重評校準）**：跨座標追蹤每片晶圓「全片最高異常分 Patch」的倒數第二層特徵，全部座標跑完後統一執行整片晶圓級 $k=7$ WMO 重評，並於 Step 3 縫合時直接乘回校準係數（0 額外磁碟 I/O）。
* **高顯存 GPU 動態 VRAM 優化（已套用至 `1_infer_muscv2_no_gt.py`）**：
  * 透過 `patch_dynamic_vram.py` 移除舊版寫死的 `total_tiles <= 1200` CPU 卸載門檻，改為動態偵測剩餘 GPU VRAM（自動預留 14–18 GiB 緩衝）。
  * 在高顯存 GPU 上，W639 / W646 / W642 的全 4 層特徵庫與 `bank_host` 可**全程常駐 GPU**（零 PCIe 重複搬移）；Dataset 2（4,705 張）則自動將 4 層存於 CPU、`bank_host` 留於 GPU，消除每 8 張重複搬運瓶頸。
  * 移除無謂的 `.transpose(1, 2).contiguous()` 複製（改用 `einsum("qic,mjc->qmij")`），於 40 GB 以上顯卡自動放大 `msm_chunk_size=32`、`prep_bs=32`，並在 GPU 端累積整層分數後一次性回傳 CPU。
  * 原始舊版保留於 Git 版本控制紀錄中；若於其他環境執行 `patch_dynamic_vram.py`，亦會自動先備份為 `1_infer_muscv2_no_gt.py.bak_legacy`。
* **動態畫框輸出控制（`--top_pct` / `--top_k` / `--all`）**：
  * 支援透過指令列自由指定輸出前幾 %（如 `--top_pct 5`、`--top_pct 15`）、前幾張（如 `--top_k 30`），或針對全瑕疵資料集指定 `--all`（即 `--top_pct 100`）全部畫框輸出，並內建保底畫框機制避免微塵濾波漏畫。
* **推論前圓形背景遮罩與獨立設定檔（`test_mask_muscv2.sh`）**：可在正式推論前將圓形晶圓外的背景塗黑（支援自動偵測圓心/半徑，或手動指定像素/比例）。測完後會自動依資料夾階層（`UNIQUE_TAG`）存成獨立的 `.env` 設定檔，`run_inside_muscv2.sh` 執行時自動對應載入，多資料夾批次跑也不會互相污染。
* **智慧解析度防呆切塊與 Docker cgroup 記憶體感知**：
  * 自動偵測圖片解析度：廠內大圖（≥ 1536 px，如 4096×4096、5000×5000）自動切為 512×512（重疊 64 px / 12.5%）並跳過純黑背景塊；廠外公開集（< 1536 px）自動維持整張原圖推論。
  * 自動同時偵測實體主機與 Docker cgroup (v1/v2) 記憶體上限，安全切換單次 Forward 全層收集或單層串流模式。
* **完整的 CSV 自動化評估、雙模型簡報繪圖與消融實驗工具組**：
  * 內建 12 支母體維護／抽樣／雙模型評估與視覺化 Python 腳本（含 `draw_json_bboxes.py` 廠內 JSON 畫框定位），加上 3 支 GPU 消融排程 Shell 腳本（`run_d3_filter_ablation.sh`、`run_speed_ablation.sh`、`run_speed_ablation_full.sh`）與 3 支免 GPU 離線消融／彙整腳本（`summarize_ablation.py`、`analyze_batch_drift.py`、`analyze_unsupervised_thresholds.py`），完整涵蓋 Dataset 1 / 2 / 3 驗證、濾波消融、速度／層數消融、同環境全量消融、單批 vs. 跨批 Data Drift 與無標註門檻策略比較。

---

## 一、環境、離線權重與動態 VRAM 優化準備

1. **啟動 Conda 環境與安裝相依套件**：
   ```bash
   conda activate muscv2
   # 若為全新環境，可參考專案套件清單安裝：
   pip install -r requirements.txt
   ```
   > 若使用自動化評估、繪圖與消融分析腳本，請確認環境已安裝 `numpy`、`pandas`、`scikit-learn`、`matplotlib` 與 `opencv-python`（所有繪圖腳本皆內建 `matplotlib.use("Agg")` 與全英文圖表標籤，可在無螢幕 Linux / Docker 容器直接離線存圖且不出現中文亂碼方框）。

2. **賦予 Shell 腳本執行權限（首次使用）**：
   ```bash
   chmod +x test_mask_muscv2.sh run_inside_muscv2.sh run_outside_muscv2.sh \
            split_dataset_muscv2.sh run_d3_filter_ablation.sh run_speed_ablation.sh run_speed_ablation_full.sh
   ```

3. **離線預訓練權重放置位置（公司無外網環境必看）**：
   腳本具備離線權重自動搜尋機制（`--ckpt auto`），會依序掃描以下路徑中的 `.pth` / `.pt` / `.bin` 權重檔（優先匹配 `dinov2_vitl14` → `dinov3` → `dinov2`）：
   * `./dinov2_vitl14_pretrain.pth`（直接放在專案根目錄最方便）
   * `./hub_cache/` 或 `./checkpoints/`
   * `~/.cache/torch/hub/checkpoints/`

4. **動態 VRAM 優化腳本套用與還原（`patch_dynamic_vram.py`）**：
   目前 repo 中的 `1_infer_muscv2_no_gt.py` **已套用**動態 VRAM 優化。若在另一台機器上只有舊版檔案，或需要驗證／還原，請執行：
   ```bash
   # 套用動態 VRAM 優化（會自動先備份原檔為 1_infer_muscv2_no_gt.py.bak_legacy）
   python3 patch_dynamic_vram.py
   python3 -m py_compile 1_infer_muscv2_no_gt.py && echo "語法檢查通過！"

   # 如需還原回優化前的舊版（total_tiles <= 1200 寫死門檻）
   cp 1_infer_muscv2_no_gt.py.bak_legacy 1_infer_muscv2_no_gt.py   # 或透過 git checkout 還原
   ```
   > 執行推論後，若 `log.txt` 的 Step 2 標題列出現 `🚀 全層常駐 GPU VRAM (單次Forward + 零PCIe搬移)` 或 `bank_host=GPU`，即代表優化已生效；跑完後會自動印出 `[📊 Step 2 GPU VRAM 峰值] xx.xx GiB`。

---

## 二、專案完整檔案總覽

本專案根目錄包含 **8 個資料夾** 與 **29 個檔案**，以下完整列出每個項目的角色定位、輸入與輸出。

### 1. 資料夾（8 個）

| 資料夾名稱 | 用途說明 |
| :--- | :--- |
| `Pointnet2_PyTorch/` | 原論文 MuSc-V2 3D 點雲分支相依之 CUDA / C++ 算子模組（僅執行 2D 晶圓推論無需編譯）。 |
| `configs/` | 原論文 MuSc-V2 預設 YAML 設定檔（供公開資料集實驗參考）。 |
| `data/` | 廠外公開資料集預設放置目錄（如 `mvtec/`、`mvtec-2/`、`YDFID-2/`）。 |
| `datasets/` | 內含原論文資料集載入器（如 `mvtec2.py`）；執行廠內推論或分包時，亦會自動於此建立切塊快取（`fab_inside_muscv2_<TAG>_tiled_pool/`、`*_cached_tile_manifest.json`）與軟連結分包目錄（`split_<TAG>/`）。 |
| `examples/` | 原論文範例檔案與示範資料。 |
| `models/` | 原論文模型核心定義（如 `models/muscv2.py`）。 |
| `scripts/` | 原論文附帶腳本與早期輔助腳本。 |
| `utils/` | 原論文共用工具函式庫。 |

### 2. 根目錄檔案（29 個）

#### A. 核心推論引擎與動態 VRAM 優化（2 檔）
| 檔案名稱 | 用途說明 | 主要輸入 | 主要輸出 |
| :--- | :--- | :--- | :--- |
| `1_infer_muscv2_no_gt.py` | **核心無 GT 推論引擎**（Step 0 對齊與遮罩 → Step 1 切塊快取 → Step 2 SNAMD/MSM/RsCon → Step 3 縫合濾波畫框）。已套用動態 VRAM 優化。 | 圖片資料夾、遮罩／推論參數、離線權重（通常由 Shell 腳本呼叫） | `./wafer_escape_results/inside_no_gt_muscv2_<TAG>/<時間戳>/`（報表、`.npy`、畫框圖、log） |
| `patch_dynamic_vram.py` | **動態 VRAM 一鍵優化腳本**。以 AST 精準替換 `1_infer_muscv2_no_gt.py` 中的 `_run_msm_for_single_layer` 與 `run_muscv2_zero_shot_inference`，並執行語法檢查。 | 舊版 `1_infer_muscv2_no_gt.py` | 更新後之 `1_infer_muscv2_no_gt.py`、`1_infer_muscv2_no_gt.py.bak_legacy` |

#### B. 推論與遮罩 Shell 腳本（4 檔）
| 檔案名稱 | 用途說明 | 主要輸入 | 主要輸出 |
| :--- | :--- | :--- | :--- |
| `test_mask_muscv2.sh` | **推論前圓形遮罩秒級測試**（不載入模型、不切塊），自動儲存該資料夾專屬 `.env` 設定檔。 | 圖片資料夾路徑、選填 `[MARGIN] [CX] [CY] [R]` | `./wafer_escape_results/mask_configs/mask_<TAG>.env`、`mask_preview_test/<時間戳>/mask_preview/` |
| `run_inside_muscv2.sh` | **廠內無 GT 實機盲池推論主入口**。自動載入對應 `.env` 遮罩，支援多資料夾排隊、動態畫框與記憶體監控。 | 一個或多個圖片資料夾、選填 `--top_pct` / `--top_k` / `--all` | `./wafer_escape_results/inside_no_gt_muscv2_<TAG>/<時間戳>/`、`latest_inside_muscv2_summary.{txt,csv}`、`latest_mem_monitor_inside.log` |
| `run_outside_muscv2.sh` | **廠外公開資料集模擬無 GT 推論腳本**（支援 MVTec AD / AD 2 / Mura / AVMap / YDFID-2）。 | 選填資料集路徑（預設使用腳本內設定類別） | `./output/2_fab_no_gt_*_muscv2/<時間戳>/`、`latest_multi_dataset_summary_muscv2.{txt,csv}`、`latest_mem_monitor.log` |
| `split_dataset_muscv2.sh` | **軟連結均勻分包工具**（0 額外硬碟佔用），拆分超大資料夾並自動繼承 Mask `.env`。 | 圖片資料夾路徑、每包上限張數（如 `160`） | `./datasets/split_<TAG>/part_*/` 及對應之 `mask_*.env` |

#### C. 消融實驗排程與免 GPU 離線分析（6 檔）
| 檔案名稱 | 用途說明 | 主要輸入 | 主要輸出 |
| :--- | :--- | :--- | :--- |
| `run_d3_filter_ablation.sh` | **Dataset 3 後處理濾波消融排程**（GPU）。強制 `--all` 依序跑 3 組：`d3_speckle_0`、`d3_speckle_0.003`、`d3_raw_unfiltered`（`--raw_score_mode`）。 | 腳本內 `D3_IMG_DIR`（預設 `./exp_dataset3_chipping/images`）、`run_inside_muscv2.sh` | `./ablation_results/d3_filter_manifest.csv`、`d3_*.log` 與各組推論輸出 |
| `run_speed_ablation.sh` | **推論速度與特徵層數消融排程**（GPU）。依序對 `W639 → W646 → W642` 執行 `peer100_L4`、`peer50_L4`、`peer150_L3`（`5,11,23`），共用切塊快取，支援自動清理暫存。 | 腳本內 `W639_DIR`、`W646_DIR`、`W642_DIR`、`run_inside_muscv2.sh` | `./ablation_results/ablation_manifest.csv`、`<BATCH>__<CFG>.log` 與各組推論輸出 |
| `run_speed_ablation_full.sh` | **同環境全量速度消融排程**（GPU）。搭配動態 VRAM 版 `1_infer_muscv2_no_gt.py`，對 `W639 → W646 → W642` 各跑 **4 組（含 `peer150_L4` Baseline，共 12 組）**，存於獨立目錄不覆蓋舊版。 | 腳本內 `W639_DIR`、`W646_DIR`、`W642_DIR`、`run_inside_muscv2.sh` | `./ablation_results_full/ablation_manifest.csv`、`<BATCH>__<CFG>.log` 與各組推論輸出 |
| `summarize_ablation.py` | **速度消融自動彙整與繪圖**（免 GPU）。讀取 `ablation_manifest.csv` 與 GT，彙整各組總耗時、Step 2 耗時、加速倍率、AUROC、固定門檻 Recall 與 Top 5%/10% Recall。 | `--manifest`、`--gt`、選填 `--fixed_thr`、`--out_dir` | `ablation_summary.csv`、`fig_speed_vs_recall.png` |
| `analyze_batch_drift.py` | **單批 vs. 跨批合併 Data Drift 分析**（免 GPU）。針對各批交集樣本計算分布偏移（Median/IQR/P90/P95）、Spearman 相關係數與 AUROC/Recall 差異。 | `--gt`、`--pooled`、`--w639`、`--w642`、`--w646`、選填 `--fixed_thr`、`--out_dir` | `./ablation_results/w1_offline/batch_drift_summary.csv`、`fig_drift_boxplot_compare.png`、`fig_drift_recall_compare.png` |
| `analyze_unsupervised_thresholds.py` | **無標註門檻策略比較＋盒鬚圖**（免 GPU）。無 GT 條件下比較 `Top-K%`、`Median + kσ`、`Median + 3×MAD`、`Otsu GAP`、`Upper-Tail Max Gap`，並對照 D1 固定門檻。 | `--gt`、`--pred`、選填 `--fixed_thr`、`--out_dir` | `./ablation_results/w1_offline/unsupervised_thresholds_summary.csv`、`fig_d2_score_boxplot_by_batch.png`、`fig_d2_threshold_dist.png` |

#### D. 母體維護、抽樣建集與原圖匯出（7 檔）
| 檔案名稱 | 用途說明 | 主要輸入 | 主要輸出 |
| :--- | :--- | :--- | :--- |
| `build_master_gt.py` | **瑕疵母體初次建置**。比對 FoundAD 與 MuSc-V2 瑕疵資料夾，自動剝除 `Rank` 前綴、還原原檔名並扣除 Overlap。 | 腳本內各批 `raw_dir`、`foundad_dir`、`muscv2_dir`（皆支援 List） | `master_gt.csv` |
| `recalc_metrics.py` | **母體複判重算**。工程師退回誤報（將 `engineer_confirmed` 改為 `0`）後，重算最新瑕疵母體數與雙模型初步涵蓋率。 | `master_gt.csv` | `summary_metrics.csv` |
| `calc_batch_distribution.py` | **各批分布盤點**。統計各批次真實正常／瑕疵張數與比例，抽 Dataset 2 前確認正常品是否足夠 25:1。 | `master_gt.csv` + 腳本內各批 `RAW_DIRS` | `batch_distribution.csv` |
| `sample_experiment.py` | **Dataset 1 & 2 自動化抽樣建集**。依 `ACTIVE_MODE` 執行 `1_to_1`（Dataset 1）或 `dataset2_25_to_1`（Dataset 2，不足 25 倍自動全下）。 | `master_gt.csv` + 腳本內各批 `RAW_DIRS` | `exp_<MODE>/images/`、`dataset1_gt.csv` 或 `dataset2_gt.csv` |
| `build_dataset3_chipping.py` | **Dataset 3 細小瑕疵擴充建集**。納入 W649 Chipping（1 張）並排除已知瑕疵，從 W639/W642/W646 各抽 8/9/8 張正常品組成 26 張盲池。 | `master_gt.csv` + `W649_CHIPPING_PATH` + 各批 `RAW_DIRS` | `exp_dataset3_chipping/images/`、`dataset3_gt.csv` |
| `make_dataset1_gt.py` | **手動資料夾掃描（選用）**。若 Dataset 1 為人工分好 `Defect/` 與 `Normal/` 資料夾，直接掃描產出答案卷。 | `Dataset1_28Layer/<Batch>/{Defect,Normal}` | `dataset1_gt.csv` |
| `export_clean_defects.py` | **純瑕疵無框原圖匯出（選用）**。依 `master_gt.csv` 匯出工程師確認之純瑕疵無框原圖（按批次分夾）。 | `master_gt.csv` + 各批 `RAW_DIRS` | `Dataset2_clean_defects/<Batch>/` |

#### E. 指標評估與簡報視覺化（5 檔）
| 檔案名稱 | 用途說明 | 主要輸入 | 主要輸出 |
| :--- | :--- | :--- | :--- |
| `eval_dataset1.py` | **單模型指標評估**。計算 AUROC、ROC 最佳切點（Youden's J）P/R、套用 `--fixed_threshold` 固定門檻 P/R 與各批獨立統計。 | `--gt`、`--pred`、選填 `--fixed_threshold`、`--out_prefix` | `*_eval_summary.csv`、`*_eval_detail.csv`、`*_eval_roc_curve.png` |
| `plot_dataset1_eval.py` | **簡報 Page 5 & 6 雙模型視覺化**。繪製 FoundAD vs. MuSc-V2 ROC 曲線疊圖（標註門檻操作點）與正常／瑕疵分數分佈對照圖。 | `--gt`、`--musc_csv`、選填 `--foundad_csv`（支援多檔）、`--out_dir` | `fig_page5_d1_roc_compare.png`、`fig_page6_d1_score_dist.png` |
| `eval_and_plot_dataset2.py` | **簡報 Page 7 雙模型評估與曲線**。計算固定門檻 Recall/挑出比例與 Top 5%/10% Recall，並繪製複檢比例 vs. Recall 曲線。 | `--gt`、`--musc_csv`、選填 `--foundad_csv`（支援多檔與 `.txt`）、`--out_dir` | `dataset2_slide7_summary.csv`、`dataset2_musc_top5_caught_defects.csv`、`fig_page7_d2_recall_curve_full.png`、`fig_page7_d2_recall_curve_zoom30.png` |
| `eval_and_zoom_dataset3.py` | **簡報 Page 4 & 8 Chipping 排名與局部放大**。計算是否檢出、Score 與 Rank / 26，輸出原圖放大與四合一熱力定位放大圖。 | `--gt`、`--pred`、`--orig_img`、`--amap_npy`、選填 `--cx`、`--cy`、`--crop_size`、`--out_dir` | `fig_page4_chipping_sample.png`、`fig_page8_d3_chipping_zoom.png` |
| `draw_json_bboxes.py` | **廠內 JSON 標註座標解析與畫框**（免 GPU）。支援前綴配對（`xxx_OriginalCrop.jpg` ↔ `xxx_.tiff_*.json`）與 `mdc_object_coord`（`xyxy`）、LabelMe、COCO 等格式，自動印出 `--cx --cy` 並繪製外圍黃色定位框。 | `--input_dir`、`--output_dir`、選填 `--bbox_format`、`--save_crop`、`--crop_size`、`--recursive` | `<prefix>_bbox.jpg`、`<prefix>_box*_crop*.jpg`（選用）、`bbox_summary.csv` |

#### F. 專案設定、文件與授權（5 檔）
| 檔案名稱 | 用途說明 |
| :--- | :--- |
| `README.md` | 本專案完整說明文件（檔案總覽、指令教學、標準順序與 FAQ）。 |
| `README_fab_viz.txt` | 廠內月會簡報視覺化腳本（`plot_dataset1_eval.py`、`eval_and_plot_dataset2.py`、`eval_and_zoom_dataset3.py`）之純文字快速操作參考筆記。 |
| `requirements.txt` | Python 相依套件清單。 |
| `.gitignore` | Git 忽略規則（排除大型權重、推論輸出與暫存快取）。 |
| `LICENSE` | MIT 開源授權條款。 |

---

## 三、Input 資料夾結構與放置位置

### 1. 公司廠內無 GT 實機測試（`run_inside_muscv2.sh`）
將待測的無標註晶圓圖片放入任意資料夾（支援 `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`，含 **16-bit TIFF** 與巢狀子資料夾，程式會遞迴自動掃描）：

```text
/workspace/dataset_use/               # 任意廠內資料夾路徑（腳本會自動往上抓最多 3 層組成 UNIQUE_TAG）
└── W639/
    └── TMQB28/
        └── other_status/             # [Input] 待測無 GT 晶圓盲池（UNIQUE_TAG = W639_TMQB28_other_status）
            ├── wafer_001.tif
            ├── wafer_002.tif
            └── ...
```

### 2. 廠外公開資料集模擬無 GT 測試（`run_outside_muscv2.sh`）
將 MVTec AD、MVTec AD 2、Mura、AVMap 或 **YDFID-2** 資料集放入 `./data/` 下（自動相容 `good/` 與 `defect-free/`）：

```text
MuSc-V2/
└── data/
    ├── mvtec/
    │   └── bottle/test/{good, broken_large, ...}
    ├── mvtec-2/
    │   └── can/ ...
    └── YDFID-2/                      # 可直接指定根目錄自動展開所有類別
        └── CL1/test/{defect-free, defect}
```

---

## 四、核心推論執行指令教學

### 情境 A：公司廠內無 GT 實機盲池（標準兩步驟，免拆包直跑）

#### 步驟 1：秒級測試並儲存專屬 Mask 設定檔（`test_mask_muscv2.sh`）
**不載入模型、不切塊，幾秒內即完成**。測試完畢後會自動將參數存成 `./wafer_escape_results/mask_configs/mask_<UNIQUE_TAG>.env`。

```bash
# 1. 自動偵測圓心 + 預設內縮 2%
bash test_mask_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status

# 2. 調整半徑內縮比例（第 2 參數為 MARGIN；正值內縮、負值外擴）
bash test_mask_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status 0.03

# 3. 手動指定圓心與半徑 CX CY R（順序：資料夾 [MARGIN] [CX] [CY] [R]；0~1 為比例、>1 為像素）
bash test_mask_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status 0.0 0.5 0.5 0.46
bash test_mask_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status 0.0 2510 2480 2320
```
* 開啟 `./wafer_escape_results/mask_preview_test/<時間戳記>/mask_preview/` 確認**綠圈**（實際遮罩）與**黃十字**（圓心）貼合晶圓即可。

#### 步驟 2：啟動推論（`run_inside_muscv2.sh`，支援動態輸出張數與 `nohup`）
改為 Position-wise 同座標分批互評與動態 VRAM 優化後，單批 700 張至 2,770 張乃至 Dataset 2（4,705 張）皆可直接整包送入推論（開跑前建議先以 `df -h` 與 `nvidia-smi` 確認空間與顯存）：

```bash
# 1. 預設輸出 Top 5% 畫框圖（背景掛機，關閉 SSH 不中斷）
nohup bash run_inside_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status > run_W639.log 2>&1 &

# 2. 動態自訂輸出前幾 %（--top_pct）或 100% 全畫框（--all，適合全瑕疵資料集）
bash run_inside_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status --top_pct 15
bash run_inside_muscv2.sh /workspace/dataset_use/all_defects_folder --all

# 3. 動態自訂輸出前幾張（--top_k，優先於 --top_pct）
bash run_inside_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status --top_k 30

# 4. 一次批次跑多個不同資料夾（各自自動載入對應的 mask_<UNIQUE_TAG>.env）
nohup bash run_inside_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status /workspace/dataset_use/W642/TMQB28/other_status --top_pct 10 > run_multi.log 2>&1 &

# 5. 即時監控進度與系統資源
tail -f run_W639.log
tail -f wafer_escape_results/latest_mem_monitor_inside.log
```

#### 選用工具：軟連結均勻分包並繼承 Mask（`split_dataset_muscv2.sh`）
若因硬碟暫存或記憶體限制，想將超大資料夾拆成每包 ≤ 160 張分批推論（0 硬碟佔用）：

```bash
bash split_dataset_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status 160
nohup bash run_inside_muscv2.sh ./datasets/split_W639_TMQB28_other_status/part_* > run_split.log 2>&1 &
```
> **分包後合併報表**：
> ```bash
> awk 'FNR==1 && NR!=1 {next} {print}' \
>   ./wafer_escape_results/inside_no_gt_muscv2_*part_*/*/escape_ranking_report.csv \
>   > ./merged_dataset2_report.csv
> ```

### 情境 B：廠外公開資料集模擬測試（`run_outside_muscv2.sh`）

```bash
# 執行腳本內預設類別
bash run_outside_muscv2.sh

# 指定特定類別或整個 YDFID-2 根目錄（背景掛機）
nohup bash run_outside_muscv2.sh ./data/YDFID-2 > outside_test_YDFID-2.log 2>&1 &
tail -f outside_test_YDFID-2.log
```

### 附註：直接查詢核心引擎參數（`1_infer_muscv2_no_gt.py`）
平日建議透過 `run_inside_muscv2.sh` 呼叫即可；若需查詢所有底層 CLI 參數（如 `--feature_layers`、`--raw_score_mode` 等）：
```bash
python3 1_infer_muscv2_no_gt.py --help
```

---

## 五、常用超參數調整指南

在 `run_inside_muscv2.sh` 或 `run_outside_muscv2.sh` 頂部的 `[可自由修改的參數區]` 可依需求微調：

| 參數名稱 | 預設值 | 說明與調整建議 |
| :--- | :--- | :--- |
| `TOP_PCT` / `--top_pct` | `5` | 動態畫框輸出百分比（預設前 `5%`；設 `100` 或傳入 `--all` 為 100% 全畫框輸出）。 |
| `TOP_K` / `--top_k` | `0` | 動態畫框固定張數；大於 `0` 時強制輸出分數最高的前 $K$ 張（優先於 `TOP_PCT`）。 |
| `ALIGN_MODE` | `"full360"` | Step 0 方向對齊模式：`full360`（任意角度對齊第一張圖）、`discrete90`（僅 90° 倍數）、`off`（關閉）。 |
| `MAX_PEER_TILES` | `150` | 單座標互評時每個 Query 比較的他片圖塊上限。`0` 為 100% $N \times N$ 全體互評；大資料集建議 `150`–`300`（速度消融可測 `100` / `50`）。 |
| `FEATURE_LAYERS` | `""` | 指定提取的 ViT 特徵層索引，**必須使用逗號分隔**（留空為預設 4 層 `5,11,17,23`；對齊原論文 3 stage 可設 `"5,11,23"`）。 |
| `AUTO_LOAD_MASK_CFG` | `1` | `1` = 自動讀取 `mask_configs/mask_<UNIQUE_TAG>.env`；`0` = 改用腳本內預設 Mask 參數。 |
| `PRE_MASK` | `""` | 推論前圓形背景遮罩預設開關（找不到 `.env` 或關閉自動載入時生效）。 |
| `PRE_MASK_MARGIN` | `0.02` | 圓形 Mask 半徑內縮比例（`0.02` = 內縮 2%，負值如 `-0.01` 為外擴）。 |
| `MASK_CX` / `MASK_CY` / `MASK_R` | `-1` | 手動指定圓心與半徑：`-1` 為自動偵測；`0~1` 為原圖寬高/短邊比例；`>1` 為絕對像素值。 |
| `WAFER_EDGE_MODE` | `"auto"` | 後處理晶圓圓周倒角（Bevel）邊緣抑制：`auto`、`on`、`off`。 |
| `WAFER_EDGE_MARGIN` | `0.04` | 後處理圓周外圈平滑衰減寬度佔半徑比例（預設外圈 4%）。 |
| `MIN_TILING_RES` | `1536` | 大圖防呆門檻：圖片長邊 ≥ 1536 px 才啟動切塊，低於此解析度自動整張推論。 |
| `TILE_SIZE` / `TILE_OVERLAP` | `512` / `64` | 切塊解析度與重疊寬度（64 / 512 = 12.5% 重疊）。 |
| `INFER_BATCH_SIZE` | `64` | 特徵提取 Batch Size（高顯存 GPU 可穩定維持 `64`；若顯存較小可降至 `16` 或 `8`）。 |
| `SPECKLE_FILTER_RATIO` | `0.008` | 形態學開運算濾除微塵雜訊的比例（抓極微小顆粒或 Chipping 時可降至 `0.003` 或 `0`）。 |
| `RAW_SCORE_MODE` | `""` | 設為 `"--raw_score_mode"` 時關閉全部後處理（開運算、邊緣衰減與峰值平均），改回純 Gaussian Blur ＋ 單點 `np.max` 取分。 |
| `RSCON_WEIGHT` | `0.15` | 全晶圓級 RsCon 重評開關：`> 0` 啟用原論文 $k=7$ WMO 校準，`0` 關閉。 |

---

## 六、全專案標準使用順序（End-to-End 完整流程）

```text
[階段 0] patch_dynamic_vram.py (若尚未套用) & 準備離線權重
   │
   ▼
[階段 1] 母體建置：build_master_gt.py ─▶ recalc_metrics.py ─▶ calc_batch_distribution.py
   │                                          ▲ (工程師退件後改 master_gt.csv 重算)
   ├──▶ [階段 2] Dataset 1 (1:1)：sample_experiment.py (或 make_dataset1_gt.py)
   │               ─▶ test_mask_muscv2.sh ─▶ run_inside_muscv2.sh ─▶ eval_dataset1.py (鎖定 T_gen)
   │
   ├──▶ [階段 3] Dataset 2 (25:1)：sample_experiment.py
   │               ─▶ test_mask_muscv2.sh ─▶ run_inside_muscv2.sh
   │
   ├──▶ [階段 4] Dataset 3 (Chipping)：build_dataset3_chipping.py
   │               ─▶ test_mask_muscv2.sh ─▶ run_inside_muscv2.sh
   │
   ▼
[階段 5] 簡報雙模型評估與繪圖（參考 README_fab_viz.txt）：
   ├─ plot_dataset1_eval.py      (Page 5 & 6)
   ├─ eval_and_plot_dataset2.py  (Page 7)
   └─ eval_and_zoom_dataset3.py  (Page 4 & 8)
   │
   ▼
[階段 6] 消融實驗、彙整與免 GPU 離線分析：
   ├─ GPU：run_d3_filter_ablation.sh  (濾波消融 3 組)
   ├─ CPU：draw_json_bboxes.py        (解析廠內 JSON 畫框，取得 --cx --cy)
   ├─ GPU：run_speed_ablation.sh / run_speed_ablation_full.sh (速度 / 層數消融)
   ├─ CPU：summarize_ablation.py      (彙整耗時、加速比、AUROC/Recall 與畫圖)
   ├─ CPU：analyze_batch_drift.py     (單批 vs. 跨批 Data Drift)
   └─ CPU：analyze_unsupervised_thresholds.py (無標註門檻策略＋盒鬚圖)
   │
   ▼
[選用] export_clean_defects.py (匯出純瑕疵無框原圖)
```

> **多資料夾與多檔支援**：
> * `build_master_gt.py`、`calc_batch_distribution.py`、`sample_experiment.py`、`build_dataset3_chipping.py`、`export_clean_defects.py` 的 `RAW_DIRS` / `raw_dir` 皆同時支援**單一字串**或**多個資料夾路徑的 List**，會自動遞迴掃描並依檔名去重。
> * `plot_dataset1_eval.py` 與 `eval_and_plot_dataset2.py` 支援 `--foundad_csv` / `--musc_csv` 一次傳入**多份 CSV（空白隔開自動合併）**，並優先抓取晶圓 Lot.Slot ID（如 `L19R85.05`）比對，避免前後綴差異造成漏配。
> * **重要提醒**：執行任何 Python 腳本時，若路徑含有括號或空白，**務必用雙引號 `""` 包覆**，避免 Bash 語法錯誤。

---

### 階段 0：環境與動態 VRAM 優化確認
```bash
conda activate muscv2
df -h .
nvidia-smi
python3 -m py_compile 1_infer_muscv2_no_gt.py && echo "OK"
```
*(若為舊版尚未優化之環境，請先執行 `python3 patch_dynamic_vram.py`。)*

### 階段 1：瑕疵母體建置與維護
1. **初次建置母體**：設定好路徑後執行 `python3 build_master_gt.py`，產出 `master_gt.csv`。
2. **工程師覆核更新**：若工程師退回部分誤報圖，直接開啟 `master_gt.csv` 將該列的 `engineer_confirmed` 改為 `0`（**不需重跑 `build_master_gt.py`**）。
3. **確認各批母體與正常品張數**：
   ```bash
   python3 recalc_metrics.py            # 輸出 summary_metrics.csv
   python3 calc_batch_distribution.py   # 輸出 batch_distribution.csv
   ```

### 階段 2：Dataset 1（28 Layer 1:1 驗證集）— 鎖定單一門檻 $T_{\text{gen}}$
1. **抽樣建集（30 張，各批 5 瑕疵 + 5 正常）**：將 `sample_experiment.py` 中的 `ACTIVE_MODE` 設為 `"1_to_1"` 後執行：
   ```bash
   python3 sample_experiment.py
   # 若改採手動分好的 Defect/Normal 資料夾，則改執行：
   python3 make_dataset1_gt.py
   ```
2. **三批合併同池推論**：
   ```bash
   bash test_mask_muscv2.sh ./exp_1_to_1/images
   bash run_inside_muscv2.sh ./exp_1_to_1/images
   ```
3. **計算指標並鎖定單一門檻 $T_{\text{gen}}$**：
   ```bash
   python3 eval_dataset1.py \
     --gt "./exp_1_to_1/dataset1_gt.csv" \
     --pred "./wafer_escape_results/inside_no_gt_muscv2_<Dataset1_TAG>/<時間戳>/escape_ranking_report.csv"
   ```
   > 記錄終端機印出的 **ROC 最佳門檻（如 `0.2690`）**，供後續階段原封不動套用。

### 階段 3：Dataset 2（28 Layer 全瑕疵 + 25:1 測試集）— 推論
1. **抽樣建集**：將 `sample_experiment.py` 中的 `ACTIVE_MODE` 改為 `"dataset2_25_to_1"` 後執行：
   ```bash
   python3 sample_experiment.py
   ```
2. **三批合併同池推論**：
   ```bash
   bash test_mask_muscv2.sh ./exp_dataset2_25_to_1/images
   nohup bash run_inside_muscv2.sh ./exp_dataset2_25_to_1/images > run_dataset2.log 2>&1 &
   ```

### 階段 4：Dataset 3（Chipping 細小瑕疵擴充集，共 26 張）— 推論
1. **建置 26 張擴充盲池**：設定好 `build_dataset3_chipping.py` 內的 `W649_CHIPPING_PATH` 與 `RAW_DIRS` 後執行：
   ```bash
   python3 build_dataset3_chipping.py
   ```
2. **確認 Mask 並執行推論**：
   ```bash
   bash test_mask_muscv2.sh ./exp_dataset3_chipping/images
   bash run_inside_muscv2.sh ./exp_dataset3_chipping/images --top_k 5
   ```

### 階段 5：月會簡報雙模型（FoundAD vs. MuSc-V2）評估與視覺化產圖
*(另可參閱 `README_fab_viz.txt` 取得簡短指令筆記)*。所有圖檔統一輸出至 `./fab_slide_figures/`（300 DPI PNG）：

1. **Page 5（ROC 曲線疊圖）& Page 6（Dataset 1 分數分佈圖）**：
   ```bash
   python3 plot_dataset1_eval.py \
     --gt "./exp_1_to_1/dataset1_gt.csv" \
     --musc_csv "./wafer_escape_results/inside_no_gt_muscv2_<D1_TAG>/<時間戳>/escape_ranking_report.csv" \
     --foundad_csv "<FoundAD_D1分數CSV路徑1>" "<FoundAD_D1分數CSV路徑2>" \
     --out_dir "./fab_slide_figures"
   ```
   *(若暫無 FoundAD 分數 CSV，省略 `--foundad_csv` 即可先出 MuSc-V2 單模型圖。)*

2. **Page 7（Dataset 2 兩組四欄數據 ＋ 複檢比例 vs. Recall 曲線）**：
   ```bash
   python3 eval_and_plot_dataset2.py \
     --gt "./exp_dataset2_25_to_1/dataset2_gt.csv" \
     --musc_csv "./wafer_escape_results/inside_no_gt_muscv2_<D2_TAG>/<時間戳>/escape_ranking_report.csv" \
     --foundad_csv "<FoundAD_D2分數CSV路徑>" \
     --out_dir "./fab_slide_figures"
   ```

3. **Page 4 & Page 8（Dataset 3 Chipping 檢出排名 ＋ 局部放大定位圖）**：
   ```bash
   python3 eval_and_zoom_dataset3.py \
     --gt "./exp_dataset3_chipping/dataset3_gt.csv" \
     --pred "./wafer_escape_results/inside_no_gt_muscv2_<D3_TAG>/<時間戳>/escape_ranking_report.csv" \
     --orig_img "<W649_Chipping原圖路徑>" \
     --amap_npy "./wafer_escape_results/inside_no_gt_muscv2_<D3_TAG>/<時間戳>/amap_npy/<Chipping檔名>.npy" \
     --crop_size 512 \
     --cx 2502 --cy 822 \
     --out_dir "./fab_slide_figures"
   ```
   *(若省略 `--cx --cy`，程式會自動放大整張熱力圖最高點；要鎖定真實崩角位置時請務必加上 `--cx --cy`。)*

### 階段 6：消融實驗與免 GPU 離線分析

#### 6-1. Dataset 3 後處理濾波消融（GPU，`run_d3_filter_ablation.sh`）
自動依序跑 3 組（`d3_speckle_0`、`d3_speckle_0.003`、`d3_raw_unfiltered`），強制 `--all` 全部輸出 `.npy` 與畫框圖：
```bash
bash run_d3_filter_ablation.sh
cat ./ablation_results/d3_filter_manifest.csv
```
> **輸出**：`./ablation_results/d3_filter_manifest.csv`（記錄 3 組對應的 `report_csv` 與時間戳目錄）及 `d3_*.log`。取得各組路徑後，即可搭配 `eval_and_zoom_dataset3.py --cx 2502 --cy 822` 進行局部峰值對照。

#### 6-2. 推論速度與特徵層數消融（GPU，`run_speed_ablation.sh`）
先編輯 `run_speed_ablation.sh` 填入 `W639_DIR`、`W646_DIR`、`W642_DIR`（**務必與當初跑 `test_mask_muscv2.sh` 的路徑完全一致**，才能自動共用遮罩與切塊快取）；若 `df -h .` 剩餘空間低於 500 GB，將 `CLEAN_TILE_CACHE` 設為 `1`。
```bash
mkdir -p ./ablation_results
nohup bash run_speed_ablation.sh > ./ablation_results/master_speed.log 2>&1 &

# 確認啟動與監看進度
ps aux | grep run_speed_ablation.sh
tail -f ./ablation_results/master_speed.log

# 偷看當下正在跑的那一組詳細進度條
tail -n 20 $(ls -t ./ablation_results/W*__*.log | head -n 1)

# 全部或部分跑完後查看清單與 VRAM 峰值
cat ./ablation_results/ablation_manifest.csv
grep -H "GPU VRAM 峰值" ./ablation_results/W*__*.log
```
> **輸出**：`./ablation_results/ablation_manifest.csv`（含 `batch, config, max_peer_tiles, layers, wall_sec, run_dir, report_csv, log_txt`）與各組 `<BATCH>__<CFG>.log`。*(註：預設跑 `peer100_L4`、`peer50_L4`、`peer150_L3` 三組；若需同環境一併跑 `peer150_L4` Baseline，可在 `CONFIG_LIST` 中補入 `"peer150_L4|150||4L_5_11_17_23"`。)*

#### 6-2B. 同環境全量速度消融（GPU，`run_speed_ablation_full.sh`）
在套用 `patch_dynamic_vram.py` 後，若需於同一高顯存 GPU 環境下**一次跑完含 `peer150_L4` Baseline 的 12 組（3 批 × 4 組）**並保留舊版 `./ablation_results/` 作為 Before vs. After 對照，請使用此腳本：
```bash
mkdir -p ./ablation_results_full
nohup bash run_speed_ablation_full.sh > ./ablation_results_full/master_full.log 2>&1 &

# 確認啟動與是否觸發全層常駐 GPU 模式（看前 1–2 分鐘 log）
ps aux | grep run_speed_ablation_full.sh
tail -n 30 ./ablation_results_full/W639__peer150_L4.log

# 抓出各組 GPU VRAM 峰值
grep -H "GPU VRAM 峰值" ./ablation_results_full/W*__*.log
```
> **輸出**：`./ablation_results_full/ablation_manifest.csv`、`master_full.log` 與各組 `<BATCH>__<CFG>.log`。

#### 6-3. 速度消融自動彙整與繪圖（免 GPU，`summarize_ablation.py`）
自動讀取 `ablation_manifest.csv`（會略過尚未跑完的組別），支援 `master_gt.csv` 或 `dataset2_gt.csv`；若清單內含 `peer150_L4`（如 `run_speed_ablation_full.sh` 產出），將自動計算 `speedup_vs_base`：
```bash
# 彙整全量重跑結果（若要彙整舊版，將路徑改為 ./ablation_results 即可）
python3 summarize_ablation.py \
  --manifest "./ablation_results_full/ablation_manifest.csv" \
  --gt "./exp_dataset2_25_to_1/dataset2_gt.csv" \
  --fixed_thr 0.2690 \
  --out_dir "./ablation_results_full"
```
> **輸出**：`ablation_summary.csv`、`fig_speed_vs_recall.png`（300 DPI 全英文對照圖）。

#### 6-4. 單批 vs. 跨批合併 Data Drift 分析（免 GPU，`analyze_batch_drift.py`）
直接讀取既有 CSV，針對每批與 Dataset 2 的交集樣本進行 1 對 1 對照：
```bash
python3 analyze_batch_drift.py \
  --gt "./exp_dataset2_25_to_1/dataset2_gt.csv" \
  --pooled "<Dataset2合併_escape_ranking_report.csv>" \
  --w639 "<W639單批_escape_ranking_report.csv>" \
  --w642 "<W642單批_escape_ranking_report.csv>" \
  --w646 "<W646單批_escape_ranking_report.csv>" \
  --fixed_thr 0.2690 \
  --out_dir "./ablation_results/w1_offline"
```
> **輸出**：`batch_drift_summary.csv`、`fig_drift_boxplot_compare.png`、`fig_drift_recall_compare.png`。

#### 6-5. 無標註門檻策略比較＋盒鬚圖（免 GPU，`analyze_unsupervised_thresholds.py`）
在不偷看 GT 標籤的前提下計算各類門檻並繪製分布圖：
```bash
python3 analyze_unsupervised_thresholds.py \
  --gt "./exp_dataset2_25_to_1/dataset2_gt.csv" \
  --pred "<Dataset2合併_escape_ranking_report.csv>" \
  --fixed_thr 0.2690 \
  --out_dir "./ablation_results/w1_offline"
```
> **輸出**：`unsupervised_thresholds_summary.csv`、`fig_d2_score_boxplot_by_batch.png`（雙面板盒鬚圖：整體＋各批）、`fig_d2_threshold_dist.png`（線性＋對數 Y 軸直方圖）。*(未全數複核的背景標示為 `unverified_flagged`，不稱呼為 FP。)*

#### 6-6. 廠內 JSON 標註座標解析與畫框（免 GPU，`draw_json_bboxes.py`）
當公司提供 `xxx_OriginalCrop.jpg` 與 `xxx_.tiff_*.json`（內含 `mdc_object_coord` 等座標）時，可自動配對並在原圖畫出紅框（若框極小則自動加畫外圍黃色定位框），同時於終端機印出 `--cx <X> --cy <Y>` 供 `eval_and_zoom_dataset3.py` 直接複製使用：
```bash
python3 draw_json_bboxes.py \
  --input_dir "/請填入/chipping資料夾路徑" \
  --output_dir "./ablation_results/chipping_gt_vis" \
  --save_crop --crop_size 512
```
> **輸出**：`<prefix>_bbox.jpg`、`<prefix>_box*_crop512.jpg`（加上 `--save_crop` 時產出）與 `bbox_summary.csv`。*(註：`mdc_object_coord` 預設強制依 `[x1, y1, x2, y2]` 解析；若為其他 JSON 格式且畫框歪掉，可加上 `--bbox_format xyxy`。)*

### 選用工具：純瑕疵無框原圖匯出（`export_clean_defects.py`）
若需將工程師確認的純瑕疵無框原圖獨立匯出給其他模型或人工複檢：
```bash
python3 export_clean_defects.py
```

---

## 七、核心腳本參數補充說明

* **`sample_experiment.py`**：
  * `RAW_DIRS`：各批次原始圖片路徑，支援單一字串或多個資料夾的 List（自動去重）。
  * `ACTIVE_MODE`：`"1_to_1"`（Dataset 1）或 `"dataset2_25_to_1"`（Dataset 2：全瑕疵 + `"25x"` 正常品，不足自動全下）。
  * `RANDOM_SEED`：固定隨機種子（預設 `42`）。
* **`build_dataset3_chipping.py`**：
  * `W649_CHIPPING_PATH`：支援填入單張圖片路徑或資料夾路徑。
  * `NORMAL_SAMPLE_PLAN`：預設從 W639 / W642 / W646 正常池各抽出 `8 / 9 / 8` 張（共 25 張，自動排除 `master_gt.csv` 已知瑕疵與隱藏檔）。
* **`eval_dataset1.py`**：
  * `--gt` / `--pred`：答案卷與 `escape_ranking_report.csv`。
  * `--fixed_threshold <FLOAT>`：傳入 Dataset 1 鎖定的門檻 $T_{\text{gen}}$，於 Dataset 2 進行固定門檻評估並計算 $\Delta P / \Delta R$。
  * `--out_prefix <STR>`：自訂輸出檔名前綴。
* **`plot_dataset1_eval.py` & `eval_and_plot_dataset2.py`**：
  * 預設 `--musc_thr 0.2690`、`--foundad_thr 0.157908`，可透過指令列覆蓋。
  * `eval_and_plot_dataset2.py` 亦支援直接傳入 `escape_ranking_report.txt`。
* **`run_speed_ablation.sh` & `run_speed_ablation_full.sh`**：
  * `CLEAN_TILE_CACHE`：`0`（保留快取）或 `1`（每批跑完後精準刪除 `./datasets/fab_inside_muscv2_*<BATCH>*_tiled_pool` 與對應 `*_cached_tile_manifest.json`，不會刪除原圖）。
  * 比較消融組加速倍率時，因消融組會命中切塊快取（Step 0+1 ≈ 0 秒），建議以各組 `log.txt` 中的 **Step 2 耗時** 作為公平基準。
* **`analyze_batch_drift.py` & `analyze_unsupervised_thresholds.py`**：
  * 皆支援 `master_gt.csv`（讀取 `engineer_confirmed == 1`）或 `dataset2_gt.csv`（讀取 `gt_label == 1`），並優先擷取晶圓 Lot.Slot ID 比對。
  * 預設 `--fixed_thr 0.2690`、`--out_dir ./ablation_results/w1_offline`。
* **`summarize_ablation.py`**：
  * `--manifest`：指定 `ablation_manifest.csv` 路徑（若想對舊版 `run_speed_ablation.sh` 自動算加速比，可手動將先前跑完的 Baseline 依相同欄位補入，`config` 填 `peer150_L4`）。
  * `--gt`：支援 `master_gt.csv` 或 `dataset2_gt.csv`；優先擷取晶圓 Lot.Slot ID 比對。
* **`draw_json_bboxes.py`**：
  * `--input_dir` / `--output_dir`：指定讀取與輸出資料夾；加上 `--recursive` 可遞迴掃描子資料夾。
  * `--bbox_format`：針對一般 4 數字陣列預設為 `xywh`（COCO），可切換 `xyxy`；廠內 `mdc_object_coord` 多層嵌套格式則自動拆解並強制採 `xyxy`。

---

## 八、Output 資料夾結構與輸出檔案說明

### 1. 廠內推論、簡報產圖、消融與快取結構

```text
MuSc-V2/
├── datasets/
│   ├── fab_inside_muscv2_<UNIQUE_TAG>_tiled_pool/       # [快取] 切塊 PNG 暫存（同批消融自動共用）
│   ├── fab_inside_muscv2_<UNIQUE_TAG>_cached_tile_manifest.json
│   └── split_<UNIQUE_TAG>/part_*/                       # [選用] split_dataset_muscv2.sh 產出之軟連結分包
├── wafer_escape_results/
│   ├── latest_inside_muscv2_summary.txt                 # [總表] 最新多盲池統計總結 (TXT)
│   ├── latest_inside_muscv2_summary.csv                 # [總表] 最新多盲池統計總結 (CSV)
│   ├── latest_mem_monitor_inside.log                    # [監控] 最新每秒 RAM / GPU VRAM 消耗紀錄
│   ├── mask_configs/
│   │   └── mask_<UNIQUE_TAG>.env                        # [Mask 設定] 各資料夾專屬遮罩參數
│   ├── mask_preview_test/
│   │   └── <YYYYMMDD_HHMMSS>/mask_preview/preview_*.png # [預覽] test_mask_muscv2.sh 產出對照圖
│   └── inside_no_gt_muscv2_<UNIQUE_TAG>/
│       ├── latest_log.txt                               # 該盲池最新完整終端機日誌
│       └── <YYYYMMDD_HHMMSS>/                           # 每次執行的獨立時間戳記目錄（不互相覆蓋）
│           ├── log.txt                                  # 本次執行完整日誌、耗時拆解與 VRAM 峰值
│           ├── tile_manifest.json                       # 切塊座標、對齊旋轉角與圓心幾何快取紀錄
│           ├── escape_ranking_report.txt                # [核心報表] 全盲池由高至低異常分數排名
│           ├── escape_ranking_report.csv                # [核心報表] CSV 格式完整分數明細 (Raw & Filtered)
│           ├── amap_npy/                                # [熱力圖矩陣] 異常樣本之原圖方向 .npy
│           └── anomaly_images/                          # [異常視覺化] 符合門檻的異常晶圓（已逆轉回原圖角度）
│               ├── Rank001_Score0.4120_Box02_wafer_005.png
│               └── full_res_bbox_only/
│                   └── Rank001_Score0.4120_Box02_wafer_005.png
├── fab_slide_figures/                                   # [簡報產圖] 階段 5 視覺化腳本輸出 (300 DPI PNG / CSV)
│   ├── fig_page4_chipping_sample.png
│   ├── fig_page5_d1_roc_compare.png
│   ├── fig_page6_d1_score_dist.png
│   ├── fig_page7_d2_recall_curve_full.png
│   ├── fig_page7_d2_recall_curve_zoom30.png
│   ├── fig_page8_d3_chipping_zoom.png
│   ├── dataset2_slide7_summary.csv
│   └── dataset2_musc_top5_caught_defects.csv
├── ablation_results/                                    # [消融輸出] 階段 6 排程與離線分析輸出
│   ├── d3_filter_manifest.csv                           # Dataset 3 三組濾波消融報表對照表
│   ├── d3_speckle_*.log / d3_raw_unfiltered.log
│   ├── ablation_manifest.csv                            # 速度／層數消融各組報表對照表
│   ├── ablation_summary.csv / fig_speed_vs_recall.png   # summarize_ablation.py 輸出
│   ├── master_speed.log / <BATCH>__<CFG>.log
│   ├── chipping_gt_vis/                                 # draw_json_bboxes.py 輸出 (*_bbox.jpg, *_crop512.jpg, bbox_summary.csv)
│   └── w1_offline/                                      # 免 GPU 離線消融輸出
│       ├── batch_drift_summary.csv
│       ├── fig_drift_boxplot_compare.png
│       ├── fig_drift_recall_compare.png
│       ├── unsupervised_thresholds_summary.csv
│       ├── fig_d2_score_boxplot_by_batch.png
│       └── fig_d2_threshold_dist.png
└── ablation_results_full/                               # [全量消融] run_speed_ablation_full.sh 獨立輸出（12 組含 Baseline）
    ├── ablation_manifest.csv
    ├── ablation_summary.csv / fig_speed_vs_recall.png
    └── master_full.log / <BATCH>__<CFG>.log
```

### 2. 廠外公開資料集輸出結構（`./output/`）
* **彙整總表**：`./output/latest_multi_dataset_summary_muscv2.txt` 與 `.csv`（含 **I-AUROC**、**I-AP**、**F1-max**、**Recall**、**FPR**）。
* **記憶體監控**：`./output/latest_mem_monitor.log`。
* **個別資料集結果**：`./output/2_fab_no_gt_<資料集>_<類別>_muscv2/<YYYYMMDD_HHMMSS>/`。

---

## 九、硬體資源評估與突發狀況排解（FAQ）

### Q1：跑 700 張、2,550 張或 4,705 張 5000×5000 大圖，CPU RAM、GPU VRAM 或硬碟會爆嗎？
* **GPU VRAM（已套用動態 VRAM 優化）**：單層單塊 512×512 特徵約佔 **2.67 MiB**（fp16）。
  * **W639 / W646 / W642**（單格 ≤ 2,550 張）：4 層特徵庫約 7.6–26.6 GiB，`1_infer_muscv2_no_gt.py` 會自動將全 4 層與 `bank_host` 常駐 GPU VRAM（預留 18 GiB 緩衝）。
  * **Dataset 2**（4,705 張）：單層約 12.3 GiB、4 層約 49.1 GiB；程式會自動將 4 層放 CPU RAM、`bank_host` 留 GPU VRAM，避免 OOM。
  * **注意**：因優化後會積極使用顯存，開跑前請先用 `nvidia-smi` 確認同一張 GPU 上沒有其他大型任務（如 FoundAD）同時執行。若使用小顯卡報 OOM，調降 `INFER_BATCH_SIZE`（如 `16` 或 `8`）。
* **CPU RAM（安全）**：在 128 GiB Docker 容器內皆有充足安全餘裕；若容器 RAM 較小被 Kill，可改用 `split_dataset_muscv2.sh` 分包執行。
* **硬碟空間（開跑前必查）**：切塊預設採無壓縮 PNG（`compress_level=0`）：700 張約佔 **68 GB**，2,770 張約佔 **260–300 GB**，三批（W639 + W646 + W642）同時保留約 **480 GB**。若空間低於 500 GB，請於 `run_speed_ablation.sh` 將 `CLEAN_TILE_CACHE=1` 打開，或將 `compress_level=0` 改為 `1`。

### Q2：想確認動態 VRAM 優化有沒有生效，或想還原成舊版怎麼辦？
* 檢查該次執行的 `log.txt`，看到 `🚀 全層常駐 GPU VRAM` 或 `bank_host=GPU` 即為生效，且結尾會印出 `[📊 Step 2 GPU VRAM 峰值]`。
* 如需還原舊版（`total_tiles <= 1200` 門檻）：
  ```bash
  git checkout <優化前commit_hash> -- 1_infer_muscv2_no_gt.py
  # 若本機曾執行 patch_dynamic_vram.py，亦可執行：
  cp 1_infer_muscv2_no_gt.py.bak_legacy 1_infer_muscv2_no_gt.py
  ```

### Q3：如果資料集裡正常圖跟瑕疵圖是 1:1（甚至 100% 都是瑕疵圖），MuSc-V2 還抓得到嗎？
* **抓得到**。原論文（Sec. IV-D5, Fig. 10）已證實即使正常樣本降到 0 張，分割指標 AUROC 仍僅掉不到 0.23%，因為每張工業影像仍有 > 99% 的像素是正常的。全瑕疵資料集請加上 `--all` 全部畫框輸出。

### Q4：為什麼 `anomaly_images/` 裡的 `Rank` 編號會跳號（例如輸出 5 張但排到 `Rank006`）？
* 檔名編號使用的是**全體分數排名（`rank_idx`）**，以便與 `escape_ranking_report.csv` 對應。若某名次圖片因異常區域過小被形態學濾波標記為 `PASS_NOISE_FILTERED` 而略過，該號碼就會跳過。使用 `--top_k` 或 `--all` 模式時已內建保底畫框機制。

### Q5：在新 Container 執行 `.py` 腳本時跳出 `import: command not found`？
* 代表誤用了 `bash xxx.py` 或 `./xxx.py`，請改用 `python3 xxx.py` 執行。

### Q6：自動偵測的圓形 Mask 圓心歪掉，或切到晶圓有效區域 / 留到背景怎麼辦？
* 重跑 `test_mask_muscv2.sh` 微調參數，新設定會自動覆蓋舊 `.env`：
  * **切太裡面**：調小 `MARGIN`（可設負值如 `-0.01`）或調大 `R`。
  * **切太外面**：調大 `MARGIN`（如 `0.03`）或調小 `R`。
  * **圓心偏移**：直接手動傳入 `CX CY R`（支援 `0~1` 比例或 `>1` 像素）。

### Q7：公司內網無法連網，報錯 `URLError` 或找不到權重檔怎麼辦？
* 將離線的 `dinov2_vitl14_pretrain.pth`（或 `dinov3` 權重檔）複製到 `MuSc-V2/` 專案根目錄，或在 `run_inside_muscv2.sh` 直接指定 `DINO_CKPT_PATH` 的絕對路徑。

### Q8：機台拍出來的 `.tif` / `.tiff` 是 16-bit 灰階圖，讀進來全黑或對比度異常？
* 程式內建 `_robust_normalize_to_uint8()`，會自動針對 `I;16` / 單通道灰階 / 浮點數 TIFF 採用 **P0.1 ~ P99.9 穩健百分位數拉伸**轉為 8-bit RGB。

### Q9：有真實微小的刮傷、Chipping 或 Particle 漏抓怎麼辦？
* 可先執行 `bash run_d3_filter_ablation.sh`（或手動將 `SPECKLE_FILTER_RATIO` 設為 `0`、加上 `RAW_SCORE_MODE="--raw_score_mode"`）排查是否被後處理濾除；並搭配 `eval_and_zoom_dataset3.py --cx <X> --cy <Y>` 檢查該位置的局部熱力圖峰值。

### Q10：為什麼同一資料夾跑完 `run_d3_filter_ablation.sh` 會出現三個時間戳記資料夾？
* 因三次消融輸入路徑相同，系統會各自建立時間戳記子目錄避免覆蓋。由早到晚依序對應 `d3_speckle_0`、`d3_speckle_0.003`、`d3_raw_unfiltered`，最準確的方式是直接查看 `cat ./ablation_results/d3_filter_manifest.csv`。

### Q11：替換了盲池資料夾內的圖片，但腳本卻顯示 `[⚡ 測試池清單快取命中]` 沿用舊資料？
* 若僅替換了同名且檔案大小完全相同的圖片，請在 `run_inside_muscv2.sh` 設定 `FORCE_INFER="--force_infer"` 執行一次刷新快取（跑完記得改回 `FORCE_INFER=""`）。

### Q12：工程師後續又給了新的瑕疵複判結果，哪些腳本需要重跑？
* **不需要重跑 `build_master_gt.py`**。只需修改 `master_gt.csv` 內的 `engineer_confirmed` 欄位並存檔，再依需求重跑 `recalc_metrics.py`、`calc_batch_distribution.py`、`export_clean_defects.py` 或抽樣評估流程即可。

### Q13：程式掃描出來的圖片總張數比資料夾實際圖片多出幾張？
* 通常是 JupyterLab 的 `.ipynb_checkpoints` 或 macOS 的 `._*` 隱藏檔被遞迴掃描進去，可用以下指令檢查並清除：
  ```bash
  find /你的資料夾路徑 -type f \( -path '*/.*' -o -name '.*' \) \( -iname "*.png" -o -iname "*.jpg" -o -iname "*.tif" \)
  find /你的資料夾路徑 -type d -name ".ipynb_checkpoints" -exec rm -rf {} +
  ```

### Q14：執行視覺化腳本時遇到 Bash `syntax error near unexpected token '('` 或大量 GT 檔名未匹配？
* **Bash 語法錯誤**：檔案路徑含括號或空白時，務必用雙引號 `""` 包覆，且確認反斜線 `\` 後面沒有多餘空白（或改寫為單行指令）。
* **GT 檔名未匹配（如 `n_defects = 0`）**：確認 `--gt` 與模型推論的是同一批圖片，並檢查兩邊檔名格式（特別是是否含 `Lot.Slot` ID），必要時改傳對應的 `dataset1_gt.csv` / `dataset2_gt.csv`。
