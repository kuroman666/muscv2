import os
import random
import shutil
import pandas as pd

# ==========================================
# 1. 基本路徑設定（支援單一字串或多個資料夾 List）
# ==========================================
MASTER_GT_CSV = "master_gt.csv"
RAW_DIRS = {
    "W639": [
        "/path/to/W639_raw_1",
        "/path/to/W639_raw_2",
    ],
    "W642": [
        "/path/to/W642_raw_1",
    ],
    "W646": "/path/to/W646_raw",  # 單一字串也完全相容
}

RANDOM_SEED = 42
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# ==========================================
# 2. 選擇實驗模式
# ==========================================
ACTIVE_MODE = "dataset2_25_to_1"

EXPERIMENT_PRESETS = {
    "1_to_1": {
        "W639": {"defect": 5, "normal": 5},
        "W642": {"defect": 5, "normal": 5},
        "W646": {"defect": 5, "normal": 5},
    },
    "dataset2_25_to_1": {
        "W639": {"defect": "all", "normal": "25x"},
        "W642": {"defect": "all", "normal": "25x"},
        "W646": {"defect": "all", "normal": "25x"},
    },
}

OUTPUT_DIR = f"exp_{ACTIVE_MODE}"


# ==========================================
# 3. 核心邏輯
# ==========================================
def scan_raw_folders(folders) -> dict:
    """掃描單一或多個 raw_dir，回傳 {無副檔名檔名: 完整檔案路徑}"""
    if isinstance(folders, str):
        folders = [folders]

    stem_to_path = {}
    for folder in folders:
        if not folder or not os.path.exists(folder):
            print(f"⚠️ [警告] 找不到資料夾：{folder}")
            continue

        for root, _, files in os.walk(folder):
            for fname in sorted(files):
                if os.path.splitext(fname)[1].lower() in VALID_EXTS:
                    stem = os.path.splitext(fname)[0]
                    stem_to_path[stem] = os.path.join(root, fname)
    return stem_to_path


def uniform_sample(pool: list, k) -> list:
    if k == "all" or k >= len(pool):
        return list(pool)
    return random.sample(pool, k)


def main():
    random.seed(RANDOM_SEED)

    if ACTIVE_MODE not in EXPERIMENT_PRESETS:
        raise ValueError(f"找不到模式 '{ACTIVE_MODE}'，請檢查 EXPERIMENT_PRESETS。")

    plan = EXPERIMENT_PRESETS[ACTIVE_MODE]

    img_out_dir = os.path.join(OUTPUT_DIR, "images")
    if os.path.exists(img_out_dir):
        shutil.rmtree(img_out_dir)
    os.makedirs(img_out_dir, exist_ok=True)

    gt_df = pd.read_csv(MASTER_GT_CSV)
    gt_df["engineer_confirmed"] = pd.to_numeric(
        gt_df["engineer_confirmed"], errors="coerce"
    ).fillna(0).astype(int)
    confirmed_df = gt_df[gt_df["engineer_confirmed"] == 1]

    gt_rows = []
    batch_stats = []

    print("=" * 72)
    print(f"🚀 開始抽樣實驗：{ACTIVE_MODE} (Seed = {RANDOM_SEED})")
    print("=" * 72)

    for batch, counts in plan.items():
        raw_map = scan_raw_folders(RAW_DIRS[batch])
        if not raw_map:
            continue

        batch_defect_stems = set(
            confirmed_df[confirmed_df["batch"] == batch]["filename"].astype(str)
        )

        defect_pool = sorted([s for s in raw_map.keys() if s in batch_defect_stems])
        normal_pool = sorted([s for s in raw_map.keys() if s not in batch_defect_stems])

        missing_defects = batch_defect_stems - set(defect_pool)
        if missing_defects:
            print(f"⚠️ [{batch}] 有 {len(missing_defects)} 張 master_gt 瑕疵圖在 raw_dir 找不到原檔")

        sampled_defects = uniform_sample(defect_pool, counts["defect"])

        normal_spec = counts["normal"]
        if isinstance(normal_spec, str) and normal_spec.endswith("x"):
            target_normals = len(sampled_defects) * int(normal_spec[:-1])
        else:
            target_normals = normal_spec

        is_all_normal = (target_normals == "all") or (target_normals >= len(normal_pool))
        sampled_normals = uniform_sample(normal_pool, target_normals)

        for stem, label in [(s, 1) for s in sampled_defects] + [(s, 0) for s in sampled_normals]:
            src_path = raw_map[stem]
            orig_fname = os.path.basename(src_path)
            shutil.copy2(src_path, os.path.join(img_out_dir, orig_fname))

            gt_rows.append({
                "batch": batch,
                "filename": orig_fname,
                "gt_label": label,
            })

        n_d, n_n = len(sampled_defects), len(sampled_normals)
        n_tot = n_d + n_n
        batch_stats.append({
            "batch": batch,
            "defect": n_d,
            "normal": n_n,
            "total": n_tot,
            "ratio": f"{n_n / n_d:.2f} : 1" if n_d > 0 else "N/A",
            "defect_pct": (n_d / n_tot * 100) if n_tot > 0 else 0.0,
            "status": "原資料集全下" if is_all_normal else f"達標 ({normal_spec})",
        })

    csv_name = "dataset2_gt.csv" if "dataset2" in ACTIVE_MODE else "dataset1_gt.csv"
    out_csv_path = os.path.join(OUTPUT_DIR, csv_name)
    out_df = pd.DataFrame(gt_rows)
    out_df.to_csv(out_csv_path, index=False, encoding="utf-8-sig")

    total_d = int((out_df["gt_label"] == 1).sum())
    total_n = int((out_df["gt_label"] == 0).sum())
    total_all = len(out_df)
    total_ratio = f"{total_n / total_d:.2f} : 1" if total_d > 0 else "N/A"
    total_pct = (total_d / total_all * 100) if total_all > 0 else 0.0

    print("\n📊 各批次最終抽樣與比例總覽：")
    print(f"{'批次':<8} | {'瑕疵數':>6} | {'正常數':>6} | {'小計':>6} | {'正常:瑕疵':>10} | {'瑕疵佔比':>8} | 備註")
    print("-" * 72)
    for s in batch_stats:
        print(
            f"{s['batch']:<8} | {s['defect']:>6} | {s['normal']:>6} | {s['total']:>6} | "
            f"{s['ratio']:>10} | {s['defect_pct']:>7.2f}% | {s['status']}"
        )
    print("-" * 72)
    print(
        f"{'合計':<8} | {total_d:>6} | {total_n:>6} | {total_all:>6} | "
        f"{total_ratio:>10} | {total_pct:>7.2f}% | 合併推論總池"
    )
    print("=" * 72)
    print(f"📁 圖片已複製至：{img_out_dir}")
    print(f"📄 答案卷已產出：{out_csv_path}")


if __name__ == "__main__":
    main()