# MuSc-V2 — Zero-Shot & Training-Free 高解析度無 GT 晶圓瑕疵抓漏系統

本專案基於 **MuSc-V2 (TPAMI 2026 / arXiv:2511.10047v2)** 打造全自動、**完全免訓練（Training-Free）** 且 **零標註樣本（Zero-Shot / Zero-GT）** 的工業視覺與晶圓瑕疵異常偵測管線。

與需要挑選 Golden Support Set 並微調訓練的模型不同，**MuSc-V2 直接透過盲池內影像彼此之間的跨圖塊互評機制（Mutual Scoring Mechanism, MSM）與全域鄰域重評（RsCon）** 找出隔離的異常瑕疵，天生具備 **0 訓練時間、0 過擬合風險** 的優勢，同時完整還原原論文核心並針對廠內高解析度晶圓與容器記憶體限制完成落地優化：

* **Step 0 自動方向對齊與逆轉還原（`--align_mode`）**：
  * 自動以資料集第 1 張圖為基準，透過「粗搜（每 $5^\circ$）＋精搜（$\pm 5^\circ$ 內每 $0.5^\circ$）」將其餘晶圓旋轉對齊後再切塊，解決機台拍攝轉向問題。
  * 推論前圓形遮罩先在未旋轉原圖上套用，再同步旋轉影像與圓心座標，確保手動指定的 `MASK_CX / MASK_CY` 100% 精準對齊。
  * **原圖無損輸出**：Step 3 縫合與防誤報濾波後，熱力圖會自動依負旋轉角逆轉回原圖方向，所有輸出的 `.npy`、三合一對照圖與 1:1 紅框圖皆直接疊在未旋轉的原圖上。
* **完整還原 MuSc-V2 原論文核心（Position-wise SNAMD + MSM + 全晶圓級 RsCon）**：
  * **Position-wise 同座標分批互評**：依 `(y, x)` 座標將切塊分組（邊緣只跟邊緣比、中心只跟中心比），單批記憶體僅取決於總晶圓數 $N$。在 128 GiB Docker 容器下，**無需分包即可直接執行 700 張（峰值約 12–15 GiB）乃至 2,770 張（峰值約 42–45 GiB）$5000 \times 5000$ 大圖**。
  * **SNAMD（SWPooling 多尺度融合壓縮）**：對每層特徵進行 L2 正規化後，以相似度加權池化（Similarity-Weighted Pooling）融合多尺度鄰域（`r=1,3,5`）並壓縮回原維度，每層僅需執行 1 次 MSM 互評（提速 3 倍）。
  * **MSM（跨片互評）**：排除同母圖切塊，並依原論文取最低距離前 $30\%$ 做區間平均（IA）。支援 `MAX_PEER_TILES=0`（100% $N \times N$ 全體互評）或指定上限（如 `150`–`300`，精準對齊原論文規模並大幅加速大資料集）。
  * **全晶圓級 RsCon（$k=7$ WMO 重評校準）**：跨座標追蹤每片晶圓「全片最高異常分 Patch」的倒數第二層特徵，全部座標跑完後統一執行整片晶圓級 $k=7$ WMO 重評，並於 Step 3 縫合時直接乘回校準係數（0 額外磁碟 I/O）。
* **動態畫框輸出控制（`--top_pct` / `--top_k` / `--all`）**：
  * 支援透過指令列自由指定輸出前幾 %（如 `--top_pct 5`、`--top_pct 15`）、前幾張（如 `--top_k 30`），或針對全瑕疵資料集指定 `--all`（即 `--top_pct 100`）全部畫框輸出，並內建保底畫框機制避免微塵濾波漏畫。
* **推論前圓形背景遮罩與獨立設定檔（`test_mask_muscv2.sh`）**：可在正式推論前將圓形晶圓外的背景塗黑（支援自動偵測圓心/半徑，或手動指定像素/比例）。測完後會自動依資料夾階層（`UNIQUE_TAG`）存成獨立的 `.env` 設定檔，`run_inside_muscv2.sh` 執行時自動對應載入，多資料夾批次跑也不會互相污染。
* **軟連結均勻分包工具（`split_dataset_muscv2.sh`）**：若需將超大型資料集拆分批次執行，可以 0 額外硬碟佔用的軟連結方式均分並自動繼承 Mask `.env` 設定檔。
* **智慧解析度防呆切塊與 Docker cgroup 記憶體感知**：
  * 自動偵測圖片解析度：廠內大圖（$\ge 1536\text{px}$，如 $4096 \times 4096$、$5000 \times 5000$）自動切為 $512 \times 512$（重疊 $64\text{px}$ / $12.5\%$）並跳過純黑背景塊；廠外公開集（$< 1536\text{px}$）自動維持整張原圖推論。
  * 自動同時偵測實體主機與 Docker cgroup (v1/v2) 記憶體上限，安全切換單次 Forward 全層收集（4 倍提速）或單層串流模式。
* **CSV 自動化比對、母體維護、原圖收集與抽樣評估工具組**：內建 8 支獨立 Python 腳本（`build_master_gt.py`、`recalc_metrics.py`、`calc_batch_distribution.py`、`sample_experiment.py`、`make_dataset1_gt.py`、`eval_dataset1.py`、`export_clean_defects.py`、`collect_top5_dataset2.py`），全面取代人工檔名比對，完整涵蓋 Dataset 1（含全體與各批次 Accuracy / AUROC / AP / F1-max）與 Dataset 2（純瑕疵無框原圖回溯收集）工作流（詳見[第六節](#六自動化評估母體維護與資料集建置工具組csv-流程)）。

---

## 一、環境與離線權重準備

1. **啟動 Conda 環境**：
   ```bash
   conda activate muscv2
   ```
   > 若使用第六節的自動化評估腳本，請確認環境已安裝 `pandas` 與 `scikit-learn`（`collect_top5_dataset2.py` 採用純 Python 內建套件，無需額外安裝）。
2. **離線預訓練權重放置位置（公司無外網環境必看）**：
   腳本具備離線權重自動搜尋機制（`--ckpt auto`），會依序掃描以下路徑中的 `.pth` / `.pt` / `.bin` 權重檔（優先匹配 `dinov2_vitl14` → `dinov3` → `dinov2`）：
   * `./dinov2_vitl14_pretrain.pth`（直接放在專案根目錄最方便）
   * `./hub_cache/` 或 `./checkpoints/`
   * `~/.cache/torch/hub/checkpoints/`

---

## 二、Input 資料夾結構與放置位置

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

## 三、執行指令教學（標準兩步驟流程）

首次使用請先賦予腳本執行權限：

```bash
chmod +x test_mask_muscv2.sh run_inside_muscv2.sh run_outside_muscv2.sh split_dataset_muscv2.sh
```

### 情境 A：公司廠內無 GT 實機盲池（標準兩步驟，免拆包直跑）

#### 步驟 1：秒級測試並儲存該資料夾專屬 Mask 設定檔（`test_mask_muscv2.sh`）
**不載入模型、不切塊，幾秒內即完成**。測試完畢後會自動將參數存成 `./wafer_escape_results/mask_configs/mask_<UNIQUE_TAG>.env`，不需再手動修改 `run_inside_muscv2.sh`。

* **自動偵測圓心 + 預設內縮 2%**：
  ```bash
  bash test_mask_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status
  ```
* **調整半徑內縮比例（第 2 個參數為 `MARGIN`；正值內縮、負值外擴）**：
  ```bash
  bash test_mask_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status 0.03
  ```
* **手動指定圓心與半徑 `CX CY R`**（參數順序：`資料夾 [MARGIN] [CX] [CY] [R]`，輸入 `0~1` 為比例、`>1` 為像素）：
  ```bash
  # 比例模式（置中，半徑取短邊 46%）
  bash test_mask_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status 0.0 0.5 0.5 0.46

  # 像素模式（參考預覽圖中位數微調）
  bash test_mask_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status 0.0 2510 2480 2320
  ```
* 開啟 `./wafer_escape_results/mask_preview_test/<時間戳記>/mask_preview/` 確認**綠圈**（實際遮罩）與**黃十字**（圓心）貼合晶圓即可。

#### 步驟 2：啟動推論（`run_inside_muscv2.sh`，支援動態輸出張數與背景 `nohup`）
改為 Position-wise 同座標分批互評後，**700 張與 2,770 張原始資料集皆可直接整包送入推論**（執行大資料集前建議先以 `df -h` 確認硬碟剩餘空間）：

* **預設輸出 Top 5% 畫框圖（背景掛機，關閉 SSH 不中斷）**：
  ```bash
  nohup bash run_inside_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status > run_W639.log 2>&1 &
  ```
* **動態自訂輸出前幾 %（`--top_pct`）或 100% 全畫框（`--all`，適合全瑕疵資料集）**：
  ```bash
  # 輸出前 15% 畫框圖
  bash run_inside_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status --top_pct 15

  # 全瑕疵資料集：輸入圖片 100% 全部畫框輸出
  bash run_inside_muscv2.sh /workspace/dataset_use/all_defects_folder --all
  ```
* **動態自訂輸出前幾張（`--top_k`，優先於 `--top_pct`）**：
  ```bash
  # 僅輸出分數最高的前 30 張畫框圖
  bash run_inside_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status --top_k 30
  ```
* **一次批次跑多個不同資料夾（各自自動載入對應的 `mask_<UNIQUE_TAG>.env`）**：
  ```bash
  nohup bash run_inside_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status /workspace/dataset_use/W642/TMQB28/other_status --top_pct 10 > run_multi.log 2>&1 &
  ```
* **即時監控進度與系統資源**：
  ```bash
  tail -f run_W639.log
  # 另開終端機看每秒 RAM / VRAM：
  tail -f wafer_escape_results/latest_mem_monitor_inside.log
  ```

#### 選用工具：軟連結均勻分包並繼承 Mask（`split_dataset_muscv2.sh`）
若因硬碟暫存或排程需求，想將超大資料夾拆成每包 $\le 160$ 張分批推論（不複製實體圖檔、0 硬碟佔用），可先執行：
```bash
bash split_dataset_muscv2.sh /workspace/dataset_use/W639/TMQB28/other_status 160
# 接著依終端機提示直接排隊推論：
nohup bash run_inside_muscv2.sh ./datasets/split_W639_TMQB28_other_status/part_* > run_split.log 2>&1 &
```

---

### 情境 B：廠外公開資料集模擬測試（`run_outside_muscv2.sh`）

```bash
# 執行腳本內預設類別
bash run_outside_muscv2.sh

# 指定特定類別或整個 YDFID-2 根目錄（背景掛機）
nohup bash run_outside_muscv2.sh ./data/YDFID-2 > outside_test_YDFID-2.log 2>&1 &
tail -f outside_test_YDFID-2.log
```

---

## 四、Output 資料夾結構與輸出檔案說明

### 1. 廠內實機測試輸出結構（`./wafer_escape_results/`）

```text
MuSc-V2/
└── wafer_escape_results/
    ├── latest_inside_muscv2_summary.txt          # [總表] 最新多盲池統計總結 (TXT)
    ├── latest_inside_muscv2_summary.csv          # [總表] 最新多盲池統計總結 (CSV)
    ├── latest_mem_monitor_inside.log             # [監控] 最新每秒 RAM / GPU VRAM 消耗紀錄
    ├── mask_configs/                             # [Mask 設定] 各資料夾專屬的 Mask .env 設定檔
    │   └── mask_<UNIQUE_TAG>.env
    ├── mask_preview_test/                        # [預覽] test_mask_muscv2.sh 產出的圓形 Mask 對照圖
    │   └── <YYYYMMDD_HHMMSS>/mask_preview/preview_*.png
    └── inside_no_gt_muscv2_<UNIQUE_TAG>/
        ├── latest_log.txt                        # 該盲池最新完整終端機日誌
        └── <YYYYMMDD_HHMMSS>/                    # 每次執行的獨立時間戳記目錄（不互相覆蓋）
            ├── log.txt                           # 本次執行完整日誌與耗時統計
            ├── tile_manifest.json                # 切塊座標、對齊旋轉角與圓心幾何快取紀錄
            ├── escape_ranking_report.txt         # [核心報表] 全盲池由高至低異常分數排名 (含門檻統計)
            ├── escape_ranking_report.csv         # [核心報表] CSV 格式完整分數明細 (含 Raw 與 Filtered 分數)
            ├── amap_npy/                         # [熱力圖矩陣] 僅儲存判定為異常的原圖方向 .npy
            └── anomaly_images/                   # [異常視覺化] 僅輸出符合門檻的異常晶圓（皆已逆轉回原圖角度）
                ├── Rank001_Score0.4120_Box02_wafer_005.png   # 三合一對照圖 (原圖 | 熱力疊圖 | 紅框定位)
                └── full_res_bbox_only/
                    └── Rank001_Score0.4120_Box02_wafer_005.png # 1:1 原生解析度純紅框標註圖
```

### 2. 廠外公開資料集輸出結構（`./output/`）
* **彙整總表**：`./output/latest_multi_dataset_summary_muscv2.txt` 與 `.csv`（含 **I-AUROC**、**I-AP**、**F1-max**、**Recall**、**FPR**）。
* **記憶體監控**：`./output/latest_mem_monitor.log`。
* **個別資料集結果**：`./output/2_fab_no_gt_<資料集>_<類別>_muscv2/<YYYYMMDD_HHMMSS>/`。

---

## 五、常用超參數調整指南

在 `run_inside_muscv2.sh` 或 `run_outside_muscv2.sh` 頂部的 `[可自由修改的參數區]` 可依機台特性微調：

| 參數名稱 | 預設值 | 說明與調整建議 |
| :--- | :--- | :--- |
| `TOP_PCT` / `--top_pct` | `5` | 動態畫框輸出百分比（預設前 `5%`；設 `100` 或傳入 `--all` 為輸入資料集 100% 全畫框輸出）。 |
| `TOP_K` / `--top_k` | `0` | 動態畫框固定張數；大於 `0` 時強制輸出分數最高的前 $K$ 張（優先於 `TOP_PCT`）。 |
| `ALIGN_MODE` | `"full360"` | Step 0 方向對齊模式：`full360`（任意角度對齊第一張圖）、`discrete90`（僅 $90^\circ$ 倍數）、`off`（關閉）。 |
| `MAX_PEER_TILES` | `150` | 單座標互評時每個 Query 比較的他片圖塊上限。`0` 為 $100\%$ $N \times N$ 全體互評；大資料集建議設為 `150`～`300`，最貼近原論文標準（Sec. IV-D9 為 150 張）且大幅提速。 |
| `AUTO_LOAD_MASK_CFG` | `1` | `1` = 自動讀取 `mask_configs/mask_<UNIQUE_TAG>.env`；`0` = 改用腳本內手動填寫的預設 Mask 參數。 |
| `PRE_MASK` | `""` | 推論前圓形背景遮罩預設開關（找不到 `.env` 或關閉自動載入時生效）。 |
| `PRE_MASK_MARGIN` | `0.02` | 圓形 Mask 半徑內縮比例（`0.02` = 內縮 $2\%$，負值如 `-0.01` 為外擴）。 |
| `MASK_CX` / `MASK_CY` / `MASK_R` | `-1` | 手動指定圓心與半徑：`-1` 為自動偵測；`0~1` 為原圖寬高/短邊比例；`>1` 為絕對像素值。 |
| `WAFER_EDGE_MODE` | `"auto"` | 後處理晶圓圓周倒角（Bevel）邊緣抑制：`auto`、`on`、`off`。 |
| `WAFER_EDGE_MARGIN` | `0.04` | 後處理圓周外圈平滑衰減寬度佔半徑比例（預設外圈 $4\%$）。 |
| `MIN_TILING_RES` | `1536` | 大圖防呆門檻：圖片長邊 $\ge 1536\text{px}$ 才啟動切塊，低於此解析度自動整張推論。 |
| `TILE_SIZE` / `TILE_OVERLAP` | `512` / `64` | 切塊解析度與重疊寬度（$64 / 512 = 12.5\%$ 重疊）。 |
| `INFER_BATCH_SIZE` | `64` | 特徵提取 Batch Size（80 GB 顯卡可穩定維持 `64`；若顯存較小可降至 `16` 或 `8`）。 |
| `SPECKLE_FILTER_RATIO` | `0.008` | 形態學開運算濾除單一 Patch 微塵雜訊的比例（抓極微小顆粒時可降至 `0.003` 或 `0`）。 |
| `RSCON_WEIGHT` | `0.15` | 全晶圓級 RsCon 重評開關：`> 0` 啟用原論文 $k=7$ WMO 校準，`0` 關閉。 |

---

## 六、自動化評估、母體維護與資料集建置工具組（CSV 流程）

為解決廠內長檔名人工核對容易出錯的問題，本專案提供 8 支獨立 Python 自動化腳本，透過 CSV 串聯「**母體建置 → 工程師複判重算 → 原圖回溯收集 → 抽樣／手動建集 → 推論自動對答案（Accuracy / AUROC / AP / F1-max）**」完整閉環。

### 1. 工具清單與使用情境對照

| 腳本名稱 | 適用情境 | 主要輸入 | 主要輸出 |
| :--- | :--- | :--- | :--- |
| `build_master_gt.py` | 初次建置 Dataset 2 瑕疵母體總表（自動剝除 Rank 前綴並扣 Overlap） | 各批 `raw_dir`、`foundad_dir`、`muscv2_dir` | `master_gt.csv` |
| `recalc_metrics.py` | 工程師複判更新 `master_gt.csv` 後一鍵重算母體與雙模型 Recall | `master_gt.csv` | `summary_metrics.csv` |
| `calc_batch_distribution.py` | 統計各批真實正常／瑕疵張數與比例 | `master_gt.csv` + 各批 `raw_dir` | `batch_distribution.csv` |
| `export_clean_defects.py` | 依 `master_gt.csv` 匯出工程師確認之純瑕疵無框原圖（按批次分夾） | `master_gt.csv` + 各批 `raw_dir` | `Dataset2_clean_defects/<Batch>/` |
| `collect_top5_dataset2.py` | **純內建套件**，直接從 Top 5% 畫框資料夾剝前綴回溯複製無框原圖 | 各批 `raw_dir`、`boxed_dir` | `Dataset2_top5_clean/<最後3層路徑>/` + 清單 CSV |
| `sample_experiment.py` | 依 `master_gt.csv` 執行 Uniform Sampling 抽樣建集並產出答案卷 | `master_gt.csv` + 各批 `raw_dir` | `exp_<MODE>/images/`、`dataset1_gt.csv` |
| `make_dataset1_gt.py` | 針對**已手動分好資料夾**的 Dataset 1 自動掃描產出答案卷 | `Dataset1_28Layer/<Batch>/{Defect,Normal}` | `dataset1_gt.csv` |
| `eval_dataset1.py` | 推論完畢自動對答案，計算全體與各批次 Accuracy / AUROC / AP / F1-max | `dataset1_gt.csv` + `escape_ranking_report.csv` | `dataset1_eval_detail.csv` + 終端機報表 |

---

### 2. 兩條標準工作流

#### 工作流 A：手動建好 Dataset 1 資料夾 → 快速算出全體與各批次 Accuracy
1. `python3 make_dataset1_gt.py`（掃描 `Dataset1_28Layer/<Batch>/{Defect,Normal}` 產出 `dataset1_gt.csv`）
2. `bash run_inside_muscv2.sh /path/to/Dataset1_28Layer`（三批合併同池互評，產出 `escape_ranking_report.csv`）
3. `python3 eval_dataset1.py`（自動計算全體與各批次 Accuracy、AUROC-cls、AP-cls、F1-max-cls 與混淆矩陣）

#### 工作流 B：全自動母體維護與抽樣實驗閉環
1. `python3 build_master_gt.py` ➔ 產出 `master_gt.csv`（僅初次建置跑一次；日後工程師退回誤報時，開啟 CSV 將 `engineer_confirmed` 改為 `0` 即可）
2. `python3 recalc_metrics.py` / `python3 calc_batch_distribution.py` ➔ 更新最新 Recall 與各批分布表
3. `python3 export_clean_defects.py`（或推論後直接跑 `python3 collect_top5_dataset2.py`）➔ 回溯 `raw_dir` 收集乾淨無框瑕疵原圖
4. `python3 sample_experiment.py` ➔ `bash run_inside_muscv2.sh ./exp_<MODE>/images` ➔ `python3 eval_dataset1.py`

---

### 3. 重點腳本補充說明

* **`eval_dataset1.py`**：
  * 自動剝除路徑、子資料夾連接符（`__`）與副檔名，確保 100% 檔名對齊。
  * 對齊 MuSc-V2 原論文 Sec. IV-A2，同時輸出 **Best Accuracy**、**AUROC-cls**、**AP-cls**、**F1-max-cls**，以及「**套用全體統一最佳切點**」與「**各批次獨立最佳切點**」兩組各批次 Accuracy 報表。
  * 輸出 `dataset1_eval_detail.csv` 記錄每張圖的分數與對錯（`pred_acc`, `correct_acc`, `pred_f1max`, `correct_f1max`），方便快速追查 FP 與 FN。
* **`collect_top5_dataset2.py`**：
  * **0 外部套件相依**（僅使用 Python 內建 `os`, `re`, `csv`, `shutil`），在無 `pandas` 的環境也能直接執行。
  * 自動以 `boxed_dir` 路徑最後 3 層作為獨立輸出目錄名稱，每次收集的圖片與 `dataset2_top5_manifest.csv` 皆獨立保存，不會互相覆蓋。
* **`sample_experiment.py`**：
  * 內建 4 種實驗預設模式（`1_to_1`、`7_to_3`、`100_normal_each`、`dataset2_all_defects`），固定 `RANDOM_SEED = 42` 確保抽樣結果可重現，且皆從 `RAW_DIRS` 複製無框原圖。

---

## 七、硬體資源評估與突發狀況排解（FAQ）

### Q1：跑 700 張或 2,770 張 $5000 \times 5000$ 大圖，CPU RAM、GPU VRAM 或硬碟會爆嗎？
* **CPU RAM（安全）**：採用 Position-wise 同座標分批互評後，700 張峰值約 **12–15 GiB**，2,770 張峰值約 **42–45 GiB**，在 128 GiB Docker 容器內皆有充足安全餘裕。
* **GPU VRAM（安全）**：互評採分塊送入顯卡，VRAM 峰值約 **10–20 GB**。
* **硬碟空間（開跑前必查）**：切塊預設採無壓縮 PNG（`compress_level=0`）：700 張約佔 **68 GB**，2,770 張約佔 **260–300 GB**。若空間吃緊，可將 `1_infer_muscv2_no_gt.py` 的 `compress_level=0` 改為 `1` 砍半佔用，或改用 `split_dataset_muscv2.sh` 分包執行。

### Q2：如果資料集裡正常圖跟瑕疵圖是 1:1（甚至 100% 都是瑕疵圖），MuSc-V2 還抓得到嗎？
* **抓得到**。原論文（Sec. IV-D5, Fig. 10）已證實即使正常樣本降到 0 張，分割指標 AUROC 仍僅掉不到 $0.23\%$，因為每張工業影像仍有 $> 99\%$ 的像素是正常的。
* 若為全瑕疵資料集且希望全部圖片都畫框輸出，執行 `run_inside_muscv2.sh` 時加上 `--all`（或 `--top_pct 100`）即可；若為 1:1 評估集，請交由 `eval_dataset1.py` 計算 AUROC / AP 並掃描最佳切點。

### Q3：為什麼 `anomaly_images/` 裡的 `Rank` 編號會跳號（例如輸出 5 張但排到 `Rank006`）？
* **說明**：這是正常現象。檔名編號使用的是**全體分數排名（`rank_idx`）**，以便與 `escape_ranking_report.csv` 的 `Rank` 欄位 100% 對應。若某名次圖片雖然分數過門檻，但因異常區域過小被形態學濾波標記為 `PASS_NOISE_FILTERED` 而略過不輸出，該號碼就會跳過。若使用 `--top_k` 或 `--all` 模式，程式已內建保底畫框機制，不會漏畫。

### Q4：在新 Container 執行 `.py` 腳本時跳出 `import: command not found`？
* **解決方法**：這代表不小心用 `bash xxx.py` 或 `./xxx.py` 執行了 Python 腳本。請改用 `python3 xxx.py` 或 `python xxx.py` 執行。

### Q5：自動偵測的圓形 Mask 圓心歪掉，或切到晶圓有效區域 / 留到背景怎麼辦？
* **解決方法**：重跑 `test_mask_muscv2.sh` 微調參數，新的設定會自動覆蓋舊的 `.env` 檔：
  * **切太裡面（吃掉晶圓邊緣）**：調小 `MARGIN`（可設負值如 `-0.01`）或調大 `R`。
  * **切太外面（留到背景雜訊）**：調大 `MARGIN`（如 `0.03`）或調小 `R`。
  * **黃十字圓心偏移**：直接手動傳入 `CX CY R`（支援 `0~1` 比例或 `>1` 像素），程式會先在未旋轉原圖上套用 Mask 再做 Step 0 旋轉對齊。

### Q6：公司內網無法連上網際網路，報錯 `URLError` 或找不到權重檔怎麼辦？
* **解決方法**：將離線的 `dinov2_vitl14_pretrain.pth`（或 `dinov3` 權重檔）複製到 `MuSc-V2/` 專案根目錄下，或在 `run_inside_muscv2.sh` 直接指定 `DINO_CKPT_PATH` 的絕對路徑。

### Q7：機台拍出來的 `.tif` / `.tiff` 是 16-bit 灰階圖，讀進來全黑或對比度異常？
* **說明**：程式內建 `_robust_normalize_to_uint8()`，會自動針對 `I;16` / 單通道灰階 / 浮點數 TIFF 採用 **P0.1 ~ P99.9 穩健百分位數拉伸** 轉為 8-bit RGB，防止極端飽和亮點壓扁整體對比。

### Q8：有真實微小的刮傷或 Particle 漏抓（False Negative）怎麼辦？
* **解決方法**：
  1. 調小或關閉微塵開運算濾波：設 `SPECKLE_FILTER_RATIO=0.003`（或 `0`）、`MIN_AREA_RATIO=0.00005`。
  2. 加上 `RAW_SCORE_MODE="--raw_score_mode"`，查看 `escape_ranking_report.csv` 內的 `Raw_Max_Score` 確認原始模型是否有偵測到該缺陷。

### Q9：替換了盲池資料夾內的圖片，但腳本卻顯示 `[⚡ 測試池清單快取命中]` 沿用舊資料？
* **說明**：快取指紋會比對所有圖片的「相對路徑 + 檔案大小」以及對齊、切塊與 Mask 參數。若僅替換了同名且檔案大小完全相同的圖片內容，請在 `run_inside_muscv2.sh` 設定 `FORCE_INFER="--force_infer"` 執行一次刷新快取（跑完記得改回 `FORCE_INFER=""`）。

### Q10：工程師後續又給了新的瑕疵複判結果，哪些腳本需要重跑？
* **處理方式**：**不需要重跑 `build_master_gt.py`**。只需修改 `master_gt.csv` 內的 `engineer_confirmed` 欄位並存檔，接著依需求重跑 `recalc_metrics.py`、`calc_batch_distribution.py`、`export_clean_defects.py` 或抽樣評估流程即可。