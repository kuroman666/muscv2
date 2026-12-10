import os
import random
import shutil
import pandas as pd

# ==========================================
# 1. 路徑設定（請改成公司電腦的實際路徑）
# ==========================================
MASTER_GT_CSV = "master_gt.csv"

# W649 Chipping 瑕疵圖：可直接填「單張圖片路徑」或「放該張圖的資料夾路徑」
W649_CHIPPING_PATH = "/path/to/W649_chipping_folder_or_image.png"

# 28 Layer 原始資料夾（支援單一字串或多個資料夾 List）
RAW_DIRS = {
    "W639": ["/path/to/W639_raw"],
    "W642": ["/path/to/W642_raw"],
    "W646": ["/path/to/W646_raw"],
}

# 簡報第 8 頁設定之正常品背景池抽樣張數（合計 25 張）
NORMAL_SAMPLE_PLAN = {
    "W639": 8,
    "W642": 9,
    "W646": 8,
}

OUTPUT_DIR = "exp_dataset3_chipping"
RANDOM_SEED = 42
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ==========================================
# 2. 工具函式（含隱藏檔防呆）
# ==========================================
def scan_raw_folders(folders) -> dict:
    """掃描單一或多個資料夾，略過 .ipynb_checkpoints 與隱藏檔"""
    if isinstance(folders, str):
        folders = [folders]

    stem_to_path = {}
    for folder in folders:
        if not folder or not os.path.exists(folder):
            print(f"⚠️ [警告] 找不到資料夾：{folder}")
            continue
        for root, dirs, files in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                if os.path.splitext(fname)[1].lower() in VALID_EXTS:
                    stem = os.path.splitext(fname)[0]
                    stem_to_path[stem] = os.path.join(root, fname)
    return stem_to_path


def collect_chipping_files(path: str) -> list:
    """支援傳入單一檔案或資料夾"""
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        return sorted(scan_raw_folders(path).values())
    raise FileNotFoundError(f"找不到 W649 Chipping 路徑：{path}")


# ==========================================
# 3. 主程式
# ==========================================
def main():
    random.seed(RANDOM_SEED)

    img_out_dir = os.path.join(OUTPUT_DIR, "images")
    if os.path.exists(img_out_dir):
        shutil.rmtree(img_out_dir)
    os.makedirs(img_out_dir, exist_ok=True)

    # 讀取 master_gt.csv，確保抽出的 25 張背景圖不包含已知瑕疵
    gt_df = pd.read_csv(MASTER_GT_CSV)
    gt_df["engineer_confirmed"] = pd.to_numeric(
        gt_df["engineer_confirmed"], errors="coerce"
    ).fillna(0).astype(int)
    confirmed_df = gt_df[gt_df["engineer_confirmed"] == 1]

    gt_rows = []
    print("=" * 65)
    print(f"🚀 開始建置 Dataset 3（Chipping 細小瑕疵集，Seed = {RANDOM_SEED}）")
    print("=" * 65)

    # 1. 複製 W649 Chipping 瑕疵圖 (gt_label = 1)
    chipping_paths = collect_chipping_files(W649_CHIPPING_PATH)
    for src_path in chipping_paths:
        orig_fname = os.path.basename(src_path)
        shutil.copy2(src_path, os.path.join(img_out_dir, orig_fname))
        gt_rows.append({"batch": "W649", "filename": orig_fname, "gt_label": 1})
    print(f"📌 【W649】納入 Chipping 瑕疵：{len(chipping_paths)} 張")

    # 2. 抽出 W639(8) / W642(9) / W646(8) 正常品 (gt_label = 0)
    for batch, k in NORMAL_SAMPLE_PLAN.items():
        raw_map = scan_raw_folders(RAW_DIRS[batch])
        defect_stems = set(
            confirmed_df[confirmed_df["batch"] == batch]["filename"].astype(str)
        )
        normal_pool = sorted([s for s in raw_map.keys() if s not in defect_stems])

        if len(normal_pool) < k:
            raise ValueError(f"[{batch}] 正常池僅有 {len(normal_pool)} 張，不足 {k} 張！")

        sampled_normals = random.sample(normal_pool, k)
        for stem in sampled_normals:
            src_path = raw_map[stem]
            orig_fname = os.path.basename(src_path)
            shutil.copy2(src_path, os.path.join(img_out_dir, orig_fname))
            gt_rows.append({"batch": batch, "filename": orig_fname, "gt_label": 0})
        print(f"📦 【{batch}】抽出正常品背景：{len(sampled_normals)} 張（正常池共 {len(normal_pool)} 張）")

    # 3. 輸出 dataset3_gt.csv
    out_csv = os.path.join(OUTPUT_DIR, "dataset3_gt.csv")
    out_df = pd.DataFrame(gt_rows)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("=" * 65)
    print(f"✅ Dataset 3 建置完成！共 {len(out_df)} 張（瑕疵 {len(chipping_paths)} / 正常 {len(out_df) - len(chipping_paths)}）")
    print(f"📁 圖片目錄：{img_out_dir}")
    print(f"📄 答案卷  ：{out_csv}")
    print("=" * 65)


if __name__ == "__main__":
    main()