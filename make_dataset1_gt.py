import os
import pandas as pd

# ==========================================
# 1. 設定你手動分好的 Dataset 1 資料夾路徑
# ==========================================
DATASET1_ROOT = "/path/to/Dataset1_28Layer"
OUTPUT_GT_CSV = "dataset1_gt.csv"

# 支援的子資料夾命名關鍵字（不分大小寫）
DEFECT_KEYWORDS = {"defect", "defects", "anomaly", "ng", "bad", "abnormal"}
NORMAL_KEYWORDS = {"normal", "good", "ok", "defect-free"}
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main():
    rows = []
    if not os.path.exists(DATASET1_ROOT):
        raise FileNotFoundError(f"找不到資料夾：{DATASET1_ROOT}")

    # 掃描第一層：批次資料夾 (W639, W642, W646)
    for batch in sorted(os.listdir(DATASET1_ROOT)):
        batch_dir = os.path.join(DATASET1_ROOT, batch)
        if not os.path.isdir(batch_dir):
            continue

        # 遞迴掃描該批次底下所有圖片
        for root, _, files in os.walk(batch_dir):
            folder_name = os.path.basename(root).lower()
            if folder_name in DEFECT_KEYWORDS:
                label = 1
            elif folder_name in NORMAL_KEYWORDS:
                label = 0
            else:
                continue

            for fname in sorted(files):
                if os.path.splitext(fname)[1].lower() in VALID_EXTS:
                    rows.append({
                        "batch": batch,
                        "filename": fname,
                        "gt_label": label,
                    })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_GT_CSV, index=False, encoding="utf-8-sig")

    print("=" * 60)
    print(f"✅ 已產出答案卷：{OUTPUT_GT_CSV}（共 {len(df)} 張）")
    for batch, grp in df.groupby("batch"):
        n_pos = int((grp["gt_label"] == 1).sum())
        n_neg = int((grp["gt_label"] == 0).sum())
        print(f"  - {batch}: 瑕疵 {n_pos} 張 / 正常 {n_neg} 張")
    print("=" * 60)


if __name__ == "__main__":
    main()