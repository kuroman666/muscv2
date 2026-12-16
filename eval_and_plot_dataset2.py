#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_and_plot_dataset2_v2.py
對應簡報：Page 7《實驗結果比較：Dataset 2（28 Layer 25:1 瑕疵母體集，4,705 張）》

功能：
  1. 計算老師指定「兩組、四欄」指標（固定門檻 Recall / 挑出比例 + Recall @ Top 5% / Top 10%）
  2. 繪製簡報 Page 7 所需之 FoundAD vs. MuSc-V2「複檢比例 vs. Recall」曲線，
     並標註 5%（235 張）與 10%（471 張）兩條垂直參考線、交點 Recall 數值與固定門檻落點。
  3. 針對廠內實務防呆升級：
     - --musc_csv 與 --foundad_csv 皆支援一次傳入「多份 CSV」（空白隔開，自動合併）
     - 自動支援直接讀取 escape_ranking_report.txt（若 CSV 遺失免手動轉換）
     - 檔名比對升級為優先抓取晶圓 Lot.Slot ID（如 L19R85.05），避免前後綴不同導致未匹配

使用方式（單行指令，路徑務必加雙引號）：
  python3 eval_and_plot_dataset2_v2.py --gt "./exp_dataset2_25_to_1/dataset2_gt.csv" --musc_csv "MuSc路徑1" --foundad_csv "FoundAD路徑1" "FoundAD路徑2" --out_dir "./fab_slide_figures"
"""

import os
import re
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_GT_CSV = "./exp_dataset2_25_to_1/dataset2_gt.csv"
DEFAULT_MUSC_THR = 0.2690
DEFAULT_FOUNDAD_THR = 0.157908
DEFAULT_OUT_DIR = "./fab_slide_figures"

COLOR_MUSC = "#142A4A"      # Navy
COLOR_FOUNDAD = "#D97706"   # Warm Amber-Orange
COLOR_REF5 = "#0F766E"      # Teal
COLOR_REF10 = "#2962A3"     # Blue
COLOR_GRID = "#E2E8F0"


def round_half_up(x):
    """標準四捨五入，確保 4705*0.05=235、4705*0.10=471。"""
    return int(x + 0.5)


def extract_stem_key(val):
    """優先抓取晶圓 Lot.Slot ID (如 L19R85.05)；若無則退回清理後的檔名。"""
    s = os.path.basename(str(val).strip())
    m = re.search(r"([A-Za-z][A-Za-z0-9]{4}\.\d{2})", s)
    if m:
        return m.group(1).upper()
    s = re.sub(r"^Rank\d+_Score[0-9.]+_Box\d+_", "", s)
    if "__" in s:
        s = s.split("__")[-1]
    s = re.sub(r"^W\d{3}_{1,2}", "", s)
    stem = os.path.splitext(s)[0]
    stem = re.sub(r"_OriginalCrop$", "", stem, flags=re.IGNORECASE)
    return stem


def find_col(df, candidates, desc):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(f"找不到 {desc} 欄位！目前 CSV 欄位為：{list(df.columns)}")


def read_single_pred_file(path, model_name):
    """自動讀取 CSV 或 escape_ranking_report.txt，回傳標準 (key, score) DataFrame。"""
    if path.lower().endswith(".txt"):
        rows = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m_file = re.search(r"([^\s|,;]+\.(?:jpg|jpeg|png|tif|tiff))", line, re.IGNORECASE)
                if not m_file:
                    continue
                m_score = re.search(r"(\d+\.\d+)", line[m_file.end():])
                if m_score:
                    rows.append({
                        "key": extract_stem_key(m_file.group(1)),
                        "score": float(m_score.group(1)),
                    })
        return pd.DataFrame(rows)

    df = pd.read_csv(path)
    fname_col = find_col(
        df,
        ["Original_Filename", "filename", "image_name", "img_name", "file", "path", "image_path"],
        f"{model_name} 檔名",
    )
    score_col = find_col(
        df,
        ["Max_Score", "anomaly_score", "image_score", "score", "pred_score", "Filtered_Max_Score", "Raw_Max_Score"],
        f"{model_name} 分數",
    )
    sub = pd.DataFrame()
    sub["key"] = df[fname_col].apply(extract_stem_key)
    sub["score"] = pd.to_numeric(df[score_col], errors="coerce")
    return sub


def load_gt(gt_path):
    df = pd.read_csv(gt_path)
    fname_col = find_col(df, ["filename", "Original_Filename", "image_name", "img_name", "path", "file"], "檔名")
    label_col = find_col(df, ["gt_label", "label", "y_true", "is_defect", "target"], "標籤(0/1)")

    out = pd.DataFrame()
    out["key"] = df[fname_col].apply(extract_stem_key)
    out["filename"] = df[fname_col].astype(str)
    out["gt_label"] = df[label_col].astype(int)
    if "batch" in [c.lower() for c in df.columns]:
        bcol = find_col(df, ["batch"], "批次")
        out["batch"] = df[bcol].astype(str)
    else:
        def infer_batch(s):
            for b in ["W639", "W642", "W646"]:
                if b in str(s):
                    return b
            return "ALL"
        out["batch"] = out["filename"].apply(infer_batch)

    out = out.drop_duplicates(subset=["key"]).reset_index(drop=True)
    return out


def load_preds(pred_paths, gt_df, model_name):
    """支援傳入單份或多份 CSV/TXT 並自動合併後對齊 GT。"""
    if isinstance(pred_paths, str):
        pred_paths = [pred_paths]

    dfs = [read_single_pred_file(p, model_name) for p in pred_paths]
    pred = pd.concat(dfs, ignore_index=True).dropna(subset=["score"])
    # 若同張圖出現在多份檔案，取最高分並去重
    pred = pred.sort_values(by="score", ascending=False).drop_duplicates(subset=["key"])

    merged = pd.merge(gt_df, pred, on="key", how="left")
    missing = int(merged["score"].isna().sum())
    if missing > 0:
        print(f"[警告] {model_name} 有 {missing}/{len(gt_df)} 筆 GT 檔名未匹配到分數，已略過未匹配項目。")
        print("       未匹配範例：", merged[merged["score"].isna()]["filename"].head(5).tolist())
        merged = merged.dropna(subset=["score"]).reset_index(drop=True)
    return merged


def evaluate_dataset2(merged, thr):
    n_total = len(merged)
    n_defects = int(merged["gt_label"].sum())

    df_sorted = merged.sort_values(by=["score", "key"], ascending=[False, True]).reset_index(drop=True)
    df_sorted["rank"] = np.arange(1, n_total + 1)

    # 第一組：固定門檻
    flagged_mask = df_sorted["score"] >= thr
    n_flagged = int(flagged_mask.sum())
    tp_fixed = int((flagged_mask & (df_sorted["gt_label"] == 1)).sum())
    recall_fixed = tp_fixed / n_defects if n_defects > 0 else 0.0
    flag_rate_fixed = n_flagged / n_total if n_total > 0 else 0.0

    # 第二組：固定複檢量（Top 5% / Top 10%）
    k5 = round_half_up(n_total * 0.05)
    k10 = round_half_up(n_total * 0.10)
    tp_at_5 = int(df_sorted.iloc[:k5]["gt_label"].sum())
    tp_at_10 = int(df_sorted.iloc[:k10]["gt_label"].sum())
    recall_at_5 = tp_at_5 / n_defects if n_defects > 0 else 0.0
    recall_at_10 = tp_at_10 / n_defects if n_defects > 0 else 0.0

    # 曲線座標：X = 複檢比例 (%), Y = Recall (%)
    cum_tp = np.cumsum(df_sorted["gt_label"].values)
    review_pct = np.concatenate([[0.0], np.arange(1, n_total + 1) / n_total * 100.0])
    recall_pct = np.concatenate([[0.0], cum_tp / n_defects * 100.0])

    batch_stats = []
    for b_name, b_df in df_sorted.groupby("batch"):
        b_def = int(b_df["gt_label"].sum())
        if b_def == 0:
            continue
        b_tp_fixed = int(((b_df["score"] >= thr) & (b_df["gt_label"] == 1)).sum())
        b_tp_5 = int(((b_df["rank"] <= k5) & (b_df["gt_label"] == 1)).sum())
        b_tp_10 = int(((b_df["rank"] <= k10) & (b_df["gt_label"] == 1)).sum())
        batch_stats.append({
            "batch": b_name,
            "n_defects": b_def,
            "tp_fixed": b_tp_fixed, "rec_fixed": b_tp_fixed / b_def * 100.0,
            "tp_5": b_tp_5, "rec_5": b_tp_5 / b_def * 100.0,
            "tp_10": b_tp_10, "rec_10": b_tp_10 / b_def * 100.0,
        })

    return {
        "n_total": n_total,
        "n_defects": n_defects,
        "thr": thr,
        "tp_fixed": tp_fixed,
        "recall_fixed": recall_fixed,
        "n_flagged": n_flagged,
        "flag_rate_fixed": flag_rate_fixed,
        "k5": k5, "tp_at_5": tp_at_5, "recall_at_5": recall_at_5,
        "k10": k10, "tp_at_10": tp_at_10, "recall_at_10": recall_at_10,
        "review_pct": review_pct,
        "recall_pct": recall_pct,
        "df_sorted": df_sorted,
        "batch_stats": batch_stats,
    }


def plot_recall_curve(models_info, out_path, x_max=30.0, title_suffix="(Zoom-in: 0% - 30%)"):
    """繪製 Page 7：FoundAD vs. MuSc-V2 複檢比例 (%) vs. Defect Recall (%) 曲線，含 5% & 10% 垂直參考線。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7.2, 4.9), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # 隨機抽檢基準線 (y = x)
    ax.plot([0, x_max], [0, x_max], linestyle=":", color="#94A3B8", linewidth=1.3, label="Random Baseline")

    # 5% 與 10% 兩條垂直參考線
    n_ref = models_info[0]["res"]["n_total"]
    k5 = models_info[0]["res"]["k5"]
    k10 = models_info[0]["res"]["k10"]

    ax.axvline(5.0, color=COLOR_REF5, linestyle="--", linewidth=1.5, alpha=0.85, zorder=2)
    ax.axvline(10.0, color=COLOR_REF10, linestyle="--", linewidth=1.5, alpha=0.85, zorder=2)

    ax.text(
        5.0, 102.5, f"5% ({k5})",
        color=COLOR_REF5, fontsize=9.0, fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec=COLOR_REF5, lw=0.8)
    )
    ax.text(
        10.0, 102.5, f"10% ({k10})",
        color=COLOR_REF10, fontsize=9.0, fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="#EFF6FF", ec=COLOR_REF10, lw=0.8)
    )

    # 繪製各模型曲線、5%/10% 交點與固定門檻操作點
    for idx, info in enumerate(models_info):
        name = info["name"]
        res = info["res"]
        color = info["color"]
        marker = info["marker"]

        r5 = res["recall_at_5"] * 100.0
        r10 = res["recall_at_10"] * 100.0

        ax.plot(
            res["review_pct"], res["recall_pct"],
            color=color, linewidth=2.6, zorder=4,
            label=f"{name}  (5%: {r5:.1f}%, 10%: {r10:.1f}%)"
        )

        # 標出 5% 與 10% 交點圓點與數值
        ax.scatter([5.0, 10.0], [r5, r10], color=color, s=52, zorder=6, edgecolors="white", linewidths=0.9)
        y_off = 6 if idx == 0 else -13
        ax.annotate(f"{r5:.1f}%", xy=(5.0, r5), xytext=(6, y_off), textcoords="offset points",
                    fontsize=8.3, fontweight="bold", color=color)
        ax.annotate(f"{r10:.1f}%", xy=(10.0, r10), xytext=(6, y_off), textcoords="offset points",
                    fontsize=8.3, fontweight="bold", color=color)

        # 標出單一固定門檻落點
        fx = res["flag_rate_fixed"] * 100.0
        fy = res["recall_fixed"] * 100.0
        if fx <= x_max:
            ax.scatter(
                [fx], [fy], color=color, s=145, marker=marker, zorder=7,
                edgecolors="white", linewidths=1.2,
                label=f"{name} Single Thr ({res['thr']:.4f}): {fx:.1f}% -> {fy:.1f}%"
            )

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 110)
    ax.set_xlabel(f"Review Rate (% of {n_ref:,} Wafers Flagged)", fontsize=11, fontweight="bold", color="#1E293B")
    ax.set_ylabel(f"Defect Recall (% of {models_info[0]['res']['n_defects']} Known Defects)", fontsize=11, fontweight="bold", color="#1E293B")
    ax.set_title(f"Dataset 2: FoundAD vs. MuSc-V2 Recall Curve {title_suffix}", fontsize=12, fontweight="bold", color="#142A4A", pad=16)
    ax.grid(True, linestyle=":", color=COLOR_GRID, linewidth=1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[已輸出] Page 7 曲線圖：{out_path}")


def main():
    parser = argparse.ArgumentParser(description="Dataset 2 老師指定四欄指標計算與曲線繪製（Page 7）")
    parser.add_argument("--gt", type=str, default=DEFAULT_GT_CSV, help="dataset2_gt.csv 路徑")
    parser.add_argument("--musc_csv", nargs="+", default=None, help="MuSc-V2 分數 CSV/TXT 路徑（支援多份，空白隔開）")
    parser.add_argument("--foundad_csv", nargs="+", default=None, help="FoundAD 4,705 張分數 CSV 路徑（支援多份，空白隔開）")
    parser.add_argument("--musc_thr", type=float, default=DEFAULT_MUSC_THR, help="MuSc-V2 單一門檻")
    parser.add_argument("--foundad_thr", type=float, default=DEFAULT_FOUNDAD_THR, help="FoundAD 單一門檻")
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR, help="輸出資料夾")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    gt_df = load_gt(args.gt)
    print(f"已載入 Dataset 2 GT：{len(gt_df)} 筆（已知瑕疵 {int(gt_df['gt_label'].sum())} / 背景 {int((gt_df['gt_label']==0).sum())}）")

    models_info = []
    if args.foundad_csv:
        valid_f = [p for p in args.foundad_csv if os.path.exists(p)]
        missing_f = [p for p in args.foundad_csv if not os.path.exists(p)]
        if missing_f:
            print(f"[警告] 找不到以下 FoundAD 檔案：{missing_f}")
        if valid_f:
            df_f = load_preds(valid_f, gt_df, "FoundAD Mix-222")
            res_f = evaluate_dataset2(df_f, args.foundad_thr)
            models_info.append({"name": "FoundAD Mix-222", "res": res_f, "color": COLOR_FOUNDAD, "marker": "D"})

    if args.musc_csv:
        valid_m = [p for p in args.musc_csv if os.path.exists(p)]
        missing_m = [p for p in args.musc_csv if not os.path.exists(p)]
        if missing_m:
            print(f"[警告] 找不到以下 MuSc-V2 檔案：{missing_m}")
        if valid_m:
            df_m = load_preds(valid_m, gt_df, "MuSc-V2")
            res_m = evaluate_dataset2(df_m, args.musc_thr)
            models_info.append({"name": "MuSc-V2", "res": res_m, "color": COLOR_MUSC, "marker": "*"})

    if not models_info:
        raise SystemExit("[錯誤] 請至少提供 --musc_csv 或 --foundad_csv 之一的有效檔案路徑！")

    # 印出 Page 7 四欄數據與輸出 CSV
    summary_rows = []
    print("\n" + "=" * 92)
    print("【簡報 Page 7 直接填表數據 — 老師指定兩組四欄】")
    print("=" * 92)
    for info in models_info:
        r = info["res"]
        row = {
            "Model": info["name"],
            "Single_Threshold": r["thr"],
            "Fixed_Thr_Recall": f"{r['recall_fixed']*100:.2f}% ({r['tp_fixed']} / {r['n_defects']})",
            "Fixed_Thr_Flagged_Rate": f"{r['flag_rate_fixed']*100:.2f}% ({r['n_flagged']} / {r['n_total']})",
            "Recall_at_Top5pct": f"{r['recall_at_5']*100:.2f}% ({r['tp_at_5']} / {r['n_defects']}) [Top {r['k5']}]",
            "Recall_at_Top10pct": f"{r['recall_at_10']*100:.2f}% ({r['tp_at_10']} / {r['n_defects']}) [Top {r['k10']}]",
        }
        summary_rows.append(row)
        print(f"模型：{info['name']} (Thr = {r['thr']})")
        print(f"  ① 固定門檻 Recall    ：{row['Fixed_Thr_Recall']}")
        print(f"  ② 固定門檻挑出比例   ：{row['Fixed_Thr_Flagged_Rate']}")
        print(f"  ③ Recall @ 挑出 5%   ：{row['Recall_at_Top5pct']}")
        print(f"  ④ Recall @ 挑出 10%  ：{row['Recall_at_Top10pct']}")
        print("-" * 92)

    sum_csv = os.path.join(args.out_dir, "dataset2_slide7_summary.csv")
    pd.DataFrame(summary_rows).to_csv(sum_csv, index=False, encoding="utf-8-sig")
    print(f"[已輸出] Page 7 表格彙整 CSV：{sum_csv}")

    # 繪製完整版 (0-100%) 與 放大版 (0-30%) 曲線圖
    plot_recall_curve(models_info, os.path.join(args.out_dir, "fig_page7_d2_recall_curve_full.png"), x_max=100.0, title_suffix="(0% - 100%)")
    plot_recall_curve(models_info, os.path.join(args.out_dir, "fig_page7_d2_recall_curve_zoom30.png"), x_max=30.0, title_suffix="(Zoom-in: 0% - 30%)")


if __name__ == "__main__":
    main()
