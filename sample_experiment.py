import argparse
import os
import random
import shutil
import pandas as pd

# ==========================================
# 1. 基本路徑設定（請改成你實際的路徑）
# ==========================================
MASTER_GT_CSV = "master_gt.csv"
RAW_DIRS = {
    "W639": "/path/to/W639_raw",
    "W642": "/path/to/W642_raw",
    "W646": "/path/to/W646_raw",
}

RANDOM_SEED = 42  # 固定隨機種子，確保每次抽樣結果可重現
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# ==========================================
# 2. 預設實驗模式（可用指令列 --mode 覆蓋）
#    - defect: 整數 或 "all"（取出該批所有工程師確認瑕疵）
#    - normal: 整數 或 "25x"（依該批實際抽出的瑕疵數 × 25 倍抽樣）
# ==========================================
ACTIVE_MODE = "25_to_1"

EXPERIMENT_PRESETS = {
    # Dataset 1：1:1 驗證集（各批 5 瑕疵 + 5 正常 = 共 30 張），用來鎖定通用門檻
    "1_to_1": {
        "gt_filename": "dataset1_gt.csv",
        "batches": {
            "W639": {"defect": 5, "normal": 5},
            "W642": {"defect": 5, "normal": 5},
            "W646": {"defect": 5, "normal": 5},
        },
    },
    # Dataset 2：4% 瑕疵比例（正常 : 瑕疵 = 25 : 1），貼近產線實際分布
    "25_to_1": {
        "gt_filename": "dataset2_gt.csv",
        "batches": {
            "W639": {"defect": "all", "normal": "25x"},
            "W642": {"defect": "all", "normal": "25x"},
            "W646": {"defect": "all", "normal": "25x"},
        },
    },
    # 備用模式：7:3 比例 (35 正常 : 15 瑕疵)
    "7_to_3": {
        "gt_filename": "dataset1_gt.csv",
        "batches": {
            "W639": {"defect": 5, "normal": 12},
            "W642": {"defect": 5, "normal": 12},
            "W646": {"defect": 5, "normal": 11},
        },
    },
    # 備用模式：各批抽 100 張正常 + 5 張瑕疵
    "100_normal_each": {
        "gt_filename": "dataset1_gt.csv",
        "batches": {
            "W639": {"defect": 5, "normal": 100},
            "W642": {"defect": 5, "normal": 100},
            "W646": {"defect": 5, "normal": 100},
        },
    },
    # 備用模式：全瑕疵 + 各批 100 張正常
    "dataset2_all_defects": {
        "gt_filename": "dataset2_gt.csv",
        "batches": {
            "W639": {"defect": "all", "normal": 100},
            "W642": {"defect": "all", "normal": 100},
            "W646": {"defect": "all", "normal": 100},
        },
    },
}


# ==========================================
# 3. 核心工具函式
# ==========================================
def clean_stem(filename: str) -> str:
    base = os.path.basename(str(filename).strip())
    if "__" in base:
        base = base.split("__")[-1]
    return os.path.splitext(base)[0]


def scan_raw_folder(folder: str) -> dict:
    """掃描 raw_dir，回傳 {無副檔名檔名: 完整檔案路徑}"""
    stem_to_path = {}
    if not folder or not os.path.exists(folder):
        print(f"⚠️  [警告] 找不到資料夾：{folder}")
        return stem_to_path

    for root, _, files in os.walk(folder):
        for fname in sorted(files):
            if os.path.splitext(fname)[1].lower() in VALID_EXTS:
                stem = os.path.splitext(fname)[0]
                stem_to_path[stem] = os.path.join(root, fname)
    return stem_to_path


def uniform_sample(pool: list, k) -> list:
    """均勻隨機抽樣 (Uniform Sampling without replacement)"""
    if k == "all" or k >= len(pool):
        return list(pool)
    return random.sample(pool, k)


def load_excluded_stems(exclude_gt_csv: str) -> set:
    """選擇性排除既有資料集（例如抽 Dataset 2 時排除 Dataset 1 已抽過的圖）"""
    if not exclude_gt_csv:
        return set()
    if not os.path.exists(exclude_gt_csv):
        raise FileNotFoundError(f"找不到要排除的 GT 檔案：{exclude_gt_csv}")
    ex_df = pd.read_csv(exclude_gt_csv)
    return set(ex_df["filename"].apply(clean_stem))


def parse_args():
    parser = argparse.ArgumentParser(description="依 master_gt.csv 執行 Uniform Sampling 抽樣建集")
    parser.add_argument("--mode", type=str, default=ACTIVE_MODE, choices=list(EXPERIMENT_PRESETS.keys()),
                        help="抽樣模式（預設 25_to_1；Dataset 1 請用 1_to_1）")
    parser.add_argument("--master_gt", type=str, default=MASTER_GT_CSV, help="master_gt.csv 路徑")
    parser.add_argument("--output_dir", type=str, default=None, help="輸出資料夾（預設 exp_<mode>）")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="隨機種子（預設 42）")
    parser.add_argument("--exclude_gt", type=str, default=None,
                        help="選用：傳入 dataset1_gt.csv，避免 Dataset 2 重複抽到 Dataset 1 的圖片")
    parser.add_argument("--strict_ratio", action="store_true",
                        help="搭配比例模式（如 25x）使用：若某批正常品不足 25 倍，自動下修瑕疵數以嚴格維持 25:1")
    return parser.parse_args()


# ==========================================
# 4. 主程式
# ==========================================
def main():
    args = parse_args()
    random.seed(args.seed)

    preset = EXPERIMENT_PRESETS[args.mode]
    plan = preset["batches"]
    gt_filename = preset["gt_filename"]
    output_dir = args.output_dir or f"exp_{args.mode}"

    # 建立輸出資料夾（若已存在先清空 images，避免混到上次的圖）
    img_out_dir = os.path.join(output_dir, "images")
    if os.path.exists(img_out_dir):
        shutil.rmtree(img_out_dir)
    os.makedirs(img_out_dir, exist_ok=True)

    # 讀取 master_gt.csv，只取工程師確認為真瑕疵的清單 (engineer_confirmed == 1)
    gt_df = pd.read_csv(args.master_gt)
    gt_df["engineer_confirmed"] = pd.to_numeric(gt_df["engineer_confirmed"], errors="coerce").fillna(0).astype(int)
    gt_df["clean_filename"] = gt_df["filename"].apply(clean_stem)
    confirmed_df = gt_df[gt_df["engineer_confirmed"] == 1]

    excluded_stems = load_excluded_stems(args.exclude_gt)

    gt_rows = []
    seen_out_names = set()
    print("=" * 70)
    print(f"🚀 開始抽樣實驗：{args.mode} (Seed = {args.seed}, strict_ratio = {args.strict_ratio})")
    if excluded_stems:
        print(f"🔒 已啟用排除名單：{args.exclude_gt}（共排除 {len(excluded_stems)} 張圖）")
    print("=" * 70)

    for batch, counts in plan.items():
        raw_map = scan_raw_folder(RAW_DIRS.get(batch, ""))
        if not raw_map:
            continue

        # 該批次已確認的瑕疵檔名集合
        batch_defect_stems = set(confirmed_df[confirmed_df["batch"] == batch]["clean_filename"])

        # 切分「瑕疵池」與「正常池」（並排除 exclude_gt 內的圖片）
        defect_pool = sorted([s for s in raw_map.keys() if s in batch_defect_stems and s not in excluded_stems])
        normal_pool = sorted([s for s in raw_map.keys() if s not in batch_defect_stems and s not in excluded_stems])

        # 檢查是否有瑕疵在 raw_dir 找不到
        missing_defects = batch_defect_stems - set(raw_map.keys())
        if missing_defects:
            print(f"⚠️  [{batch}] 有 {len(missing_defects)} 張 master_gt 瑕疵圖在 raw_dir 找不到原檔")

        defect_spec = counts["defect"]
        normal_spec = counts["normal"]

        # 判斷是否為比例模式（例如 "25x"）
        if isinstance(normal_spec, str) and normal_spec.lower().endswith("x"):
            ratio = float(normal_spec[:-1])
            target_defects = len(defect_pool) if defect_spec == "all" else min(int(defect_spec), len(defect_pool))
            needed_normals = int(round(target_defects * ratio))

            if needed_normals > len(normal_pool):
                if args.strict_ratio:
                    max_defects = int(len(normal_pool) // ratio)
                    print(
                        f"⚠️  [{batch}] 正常池僅 {len(normal_pool)} 張，不足 {target_defects} 張瑕疵的 {ratio:g} 倍（需 {needed_normals} 張）。"
                        f"已啟用 strict_ratio，下修瑕疵數為 {max_defects} 張以維持 {ratio:g}:1。"
                    )
                    target_defects = max_defects
                    target_normals = int(round(target_defects * ratio))
                else:
                    print(
                        f"⚠️  [{batch}] 正常池僅 {len(normal_pool)} 張，不足 {target_defects} 張瑕疵的 {ratio:g} 倍（需 {needed_normals} 張）。"
                        f"將保留全部 {target_defects} 張瑕疵並全收 {len(normal_pool)} 張正常品（若要嚴格維持 {ratio:g}:1 請加 --strict_ratio）。"
                    )
                    target_normals = len(normal_pool)
            else:
                target_normals = needed_normals

            sampled_defects = uniform_sample(defect_pool, target_defects)
            sampled_normals = uniform_sample(normal_pool, target_normals)
        else:
            sampled_defects = uniform_sample(defect_pool, defect_spec)
            sampled_normals = uniform_sample(normal_pool, normal_spec)

        # 複製圖片並記錄進 GT CSV
        for stem, label in [(s, 1) for s in sampled_defects] + [(s, 0) for s in sampled_normals]:
            src_path = raw_map[stem]
            orig_fname = os.path.basename(src_path)
            if orig_fname in seen_out_names:
                out_fname = f"{batch}_{orig_fname}"
            else:
                out_fname = orig_fname
            seen_out_names.add(out_fname)

            dst_path = os.path.join(img_out_dir, out_fname)
            shutil.copy2(src_path, dst_path)

            gt_rows.append({
                "batch": batch,
                "filename": out_fname,
                "gt_label": label,
            })

        n_d, n_n = len(sampled_defects), len(sampled_normals)
        batch_tot = n_d + n_n
        defect_pct = (n_d / batch_tot * 100) if batch_tot > 0 else 0.0
        ratio_actual = (n_n / n_d) if n_d > 0 else 0.0
        print(f"📦 【{batch}】原圖共 {len(raw_map)} 張（可用瑕疵池 {len(defect_pool)} / 可用正常池 {len(normal_pool)}）")
        print(f"    -> 抽出：瑕疵 {n_d} 張 + 正常 {n_n} 張（共 {batch_tot} 張，瑕疵佔比 {defect_pct:.2f}%，正常:瑕疵 = {ratio_actual:.1f}:1）")

    # 輸出 GT CSV
    out_csv_path = os.path.join(output_dir, gt_filename)
    out_df = pd.DataFrame(gt_rows)
    out_df.to_csv(out_csv_path, index=False, encoding="utf-8-sig")

    total_d = int((out_df["gt_label"] == 1).sum()) if len(out_df) > 0 else 0
    total_n = int((out_df["gt_label"] == 0).sum()) if len(out_df) > 0 else 0
    total_all = len(out_df)
    tot_pct = (total_d / total_all * 100) if total_all > 0 else 0.0
    tot_ratio = (total_n / total_d) if total_d > 0 else 0.0

    print("\n" + "=" * 70)
    print(f"✅ 抽樣完成！總計 {total_all} 張（瑕疵 {total_d} 張 / 正常 {total_n} 張｜瑕疵佔比 {tot_pct:.2f}%｜正常:瑕疵 = {tot_ratio:.1f}:1）")
    print(f"📁 圖片已複製至：{img_out_dir}")
    print(f"📄 答案卷已產出：{out_csv_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()