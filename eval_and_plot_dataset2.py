#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_and_plot_dataset2.py
對應簡報：Page 7《實驗結果比較：Dataset 2（28 Layer 25:1 瑕疵母體集，4,705 張）》

自動計算老師指定的「兩組、四欄」完整數值並繪製簡報曲線圖：
  第一組：固定門檻（模擬實際部署）
    1. 固定門檻 Recall (TP / 201)
    2. 固定門檻挑出比例 (挑出張數 / 4,705)
  第二組：固定複檢量（公平比較兩模型）
    3. Recall @ 挑出 5% (前 235 張)
    4. Recall @ 挑出 10% (前 471 張)

輸出檔案：
  - dataset2_slide7_summary.csv            : 直接對應簡報 Page 7 表格的 4 欄數值
  - dataset2_musc_top5_caught_defects.csv  : MuSc-V2 前 5% 抓漏成功瑕疵清單（方便挑三合一案例圖）
  - fig_page7_d2_recall_curve_full.png     : 完整 0%–100% 複檢比例 vs. Recall 曲線（含 5%/10% 線與固定門檻星號）
  - fig_page7_d2_recall_curve_zoom30.png   : 局部放大 0%–30% 曲線（在簡報上閱讀 5%/10% 差異最清晰）

使用方式：
  python3 eval_and_plot_dataset2.py \
    --gt ./exp_dataset2_25_to_1/dataset2_gt.csv \
    --musc_csv ./wafer_escape_results/.../escape_ranking_report.csv \
    --foundad_csv /path/to/foundad_dataset2_4705_scores.csv \
    --out_dir ./fab_slide_figures
"""

import os
import re
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
# [預設路徑區] 也可直接改這裡後執行 python3 eval_and_plot_dataset2.py
# ==============================================================================
DEFAULT_GT_CSV = "./exp_dataset2_25_to_1/dataset2_gt.csv"
DEFAULT_MUSC_CSV = ""          # 填入 MuSc-V2 Dataset 2 (4,705 張) 的 escape_ranking_report.csv
DEFAULT_FOUNDAD_CSV = ""       # 填入 FoundAD Mix-222 Dataset 2 (4,705 張) 的分數 CSV（選填）
DEFAULT_MUSC_THR = 0.2690
DEFAULT_FOUNDAD_THR = 0.157908
DEFAULT_OUT_DIR = "./fab_slide_figures"

COLOR_MUSC = "#142A4A"      # Navy
COLOR_FOUNDAD = "#D97706"   # Warm Amber-Orange
COLOR_REF5 = "#0F766E"      # Teal
COLOR_REF10 = "#2962A3"     # Blue
COLOR_GRID = "#E2E8F0"


def round_half_up(x):
    """標準四捨五入，確保 4705*0.05=235、4705*0.10=471（與簡報完全一致）。"""
    return int(x + 0.5)


def extract_stem_key(val):
    s = os.path.basename(str(val).strip())
    s = re.sub(r"^Rank\d+_Score[0-9.]+_Box\d+_", "", s)
    if "__" in s:
        s = s.split("__")[-1]
    return os.path.splitext(s)[0]


def find_col(df, candidates, desc):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(f"找不到 {desc} 欄位！目前 CSV 欄位為：{list(df.columns)}")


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
        # 嘗試從檔名推斷 W639 / W642 / W646
        def infer_batch(s):
            for b in ["W639", "W642", "W646"]:
                if b in str(s):
                    return b
            return "ALL"
        out["batch"] = out["filename"].apply(infer_batch)

    out = out.drop_duplicates(subset=["key"]).reset_index(drop=True)
    return out


def load_pred(pred_path, gt_df, model_name):
    df = pd.read_csv(pred_path)
    fname_col = find_col(df, ["Original_Filename", "filename", "image_name", "img_name", "file", "path", "image_path"], f"{model_name} 檔名")
    score_col = find_col(df, ["Max_Score", "anomaly_score", "image_score", "score", "pred_score", "Filtered_Max_Score", "Raw_Max_Score"], f"{model_name} 分數")

    pred = pd.DataFrame()
    pred["key"] = df[fname_col].apply(extract_stem_key)
    pred["score"] = pd.to_numeric(df[score_col], errors="coerce")
    pred = pred.dropna(subset=["score"]).drop_duplicates(subset=["key"])

    merged = pd.merge(gt_df, pred, on="key", how="left")
    missing = merged["score"].isna().sum()
    if missing > 0:
        print(f"[警告] {model_name} 有 {missing}/{len(gt_df)} 筆 GT 檔名未匹配到分數，已略過未匹配項目。")
        print("       未匹配範例：", merged[merged["score"].isna()]["filename"].head(5).tolist())
        merged = merged.dropna(subset=["score"]).reset_index(drop=True)
    return merged


def evaluate_dataset2(merged, thr):
    """計算老師指定的兩組四欄指標，以及完整的複檢比例 vs Recall 曲線陣列。"""
    n_total = len(merged)
    n_defects = int(merged["gt_label"].sum())

    # 依 score 由高到低排序（同分時依 key 穩定排序，不偷看 gt_label）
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

    # 完整曲線座標：X = 複檢比例 (%), Y = Recall (%)
    cum_tp = np.cumsum(df_sorted["gt_label"].values)
    review_pct = np.concatenate([[0.0], np.arange(1, n_total + 1) / n_total * 100.0])
    recall_pct = np.concatenate([[0.0], cum_tp / n_defects * 100.0])

    # 各批次拆分（方便 Q&A）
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


def plot_recall_curve(models_info, out_path, x_max=100.0, title_suffix="(0% - 100%)"):
    """繪製 Page 7：複檢比例 (%) vs. Defect Recall (%) 曲線。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # 隨機抽檢基準線 (y = x)
    ax.plot([0, x_max], [0, x_max], linestyle=":", color="#94A3B8", linewidth=1.3, label="Random Sampling Baseline")

    # 5% 與 10% 垂直參考線
    n_ref = models_info[0]["res"]["n_total"]
    k5 = models_info[0]["res"]["k5"]
    k10 = models_info[0]["res"]["k10"]
    ax.axvline(5.0, color=COLOR_REF5, linestyle="--", linewidth=1.2, alpha=0.75)
    ax.axvline(10.0, color=COLOR_REF10, linestyle="--", linewidth=1.2, alpha=0.75)

    ax.text(5.0, 2.5, f" Top 5%\n ({k5})", color=COLOR_REF5, fontsize=8.5, fontweight="bold", ha="left", va="bottom")
    ax.text(10.0, 2.5, f" Top 10%\n ({k10})", color=COLOR_REF10, fontsize=8.5, fontweight="bold", ha="left", va="bottom")

    # 繪製各模型曲線與操作點
    for idx, info in enumerate(models_info):
        name = info["name"]
        res = info["res"]
        color = info["color"]
        marker = info["marker"]

        ax.plot(
            res["review_pct"], res["recall_pct"],
            color=color, linewidth=2.5,
            label=f"{name} (Top 5%: {res['recall_at_5']*100:.1f}%, Top 10%: {res['recall_at_10']*100:.1f}%)"
        )

        # 標註 Top 5% 與 Top 10% 交點
        ax.scatter([5.0, 10.0], [res["recall_at_5"]*100.0, res["recall_at_10"]*100.0],
                   color=color, s=42, zorder=5, edgecolors="white", linewidths=0.8)

        # 標註固定門檻落點（若在目前 X 軸顯示範圍內）
        fx = res["flag_rate_fixed"] * 100.0
        fy = res["recall_fixed"] * 100.0
        if fx <= x_max:
            ax.scatter(
                [fx], [fy], color=color, s=135, marker=marker, zorder=7,
                edgecolors="white", linewidths=1.2,
                label=f"{name} Fixed Thr ({res['thr']:.4f}): {fx:.1f}% flagged -> {fy:.1f}% Recall"
            )
            dy = 12 if idx == 0 else -22
            ax.annotate(
                f"Thr={res['thr']:.4f}\n({fx:.1f}%, {fy:.1f}%)",
                xy=(fx, fy), xytext=(10, dy), textcoords="offset points",
                fontsize=8.2, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, alpha=0.9, lw=0.9),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.0)
            )

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 104)
    ax.set_xlabel(f"Review Rate (% of {n_ref:,} Wafers Flagged)", fontsize=11, fontweight="bold", color="#1E293B")
    ax.set_ylabel(f"Defect Recall (% of {models_info[0]['res']['n_defects']} Known Defects)", fontsize=11, fontweight="bold", color="#1E293B")
    ax.set_title(f"Dataset 2: Defect Recall vs. Review Rate {title_suffix}", fontsize=12, fontweight="bold", color="#142A4A", pad=10)
    ax.grid(True, linestyle=":", color=COLOR_GRID, linewidth=1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[已輸出] Page 7 曲線圖：{out_path}")


def main():
    parser = argparse.ArgumentParser(description="Dataset 2 老師指定四欄指標計算與曲線繪製（Page 7）")
    parser.add_argument("--gt", type=str, default=DEFAULT_GT_CSV, help="dataset2_gt.csv 路徑")
    parser.add_argument("--musc_csv", type=str, default=DEFAULT_MUSC_CSV, help="MuSc-V2 escape_ranking_report.csv 路徑")
    parser.add_argument("--foundad_csv", type=str, default=DEFAULT_FOUNDAD_CSV, help="FoundAD 4,705 張分數 CSV 路徑（選填）")
    parser.add_argument("--musc_thr", type=float, default=DEFAULT_MUSC_THR, help="MuSc-V2 單一門檻")
    parser.add_argument("--foundad_thr", type=float, default=DEFAULT_FOUNDAD_THR, help="FoundAD 單一門檻")
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR, help="輸出資料夾")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    gt_df = load_gt(args.gt)
    print(f"已載入 Dataset 2 GT：{len(gt_df)} 筆（已知瑕疵 {int(gt_df['gt_label'].sum())} / 背景 {int((gt_df['gt_label']==0).sum())}）")

    models_info = []
    if args.foundad_csv and os.path.exists(args.foundad_csv):
        df_f = load_pred(args.foundad_csv, gt_df, "FoundAD Mix-222")
        res_f = evaluate_dataset2(df_f, args.foundad_thr)
        models_info.append({"name": "FoundAD Mix-222", "res": res_f, "color": COLOR_FOUNDAD, "marker": "D"})

    if args.musc_csv and os.path.exists(args.musc_csv):
        df_m = load_pred(args.musc_csv, gt_df, "MuSc-V2")
        res_m = evaluate_dataset2(df_m, args.musc_thr)
        models_info.append({"name": "MuSc-V2", "res": res_m, "color": COLOR_MUSC, "marker": "*"})

    if not models_info:
        raise SystemExit("[錯誤] 請至少提供 --musc_csv 或 --foundad_csv 之一的有效檔案路徑！")

    # 輸出簡報 Page 7 表格文字與 CSV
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
        print(f"  → 口頭判讀：「用此門檻需複檢 {r['flag_rate_fixed']*100:.2f}% 晶圓，能抓回 {r['recall_fixed']*100:.2f}% 的已知漏檢瑕疵。」")
        if r["batch_stats"]:
            print("  → 各批次 Recall 拆分（Q&A 備用）：")
            for bs in r["batch_stats"]:
                print(
                    f"     - {bs['batch']} ({bs['n_defects']}瑕): "
                    f"固定門檻 {bs['rec_fixed']:.1f}% ({bs['tp_fixed']}/{bs['n_defects']}) | "
                    f"Top5% {bs['rec_5']:.1f}% ({bs['tp_5']}/{bs['n_defects']}) | "
                    f"Top10% {bs['rec_10']:.1f}% ({bs['tp_10']}/{bs['n_defects']})"
                )
        print("-" * 92)

    sum_csv = os.path.join(args.out_dir, "dataset2_slide7_summary.csv")
    pd.DataFrame(summary_rows).to_csv(sum_csv, index=False, encoding="utf-8-sig")
    print(f"[已輸出] Page 7 表格彙整 CSV：{sum_csv}")

    # 若有雙模型，順便輸出 Top 5% / Top 10% 互補性統計（Q&A 很好用）
    if len(models_info) == 2:
        r0 = models_info[0]["res"]
        r1 = models_info[1]["res"]
        n0, n1 = models_info[0]["name"], models_info[1]["name"]
        for pct_label, k_key in [("Top 5%", "k5"), ("Top 10%", "k10")]:
            s0 = set(r0["df_sorted"].iloc[:r0[k_key]].query("gt_label == 1")["key"])
            s1 = set(r1["df_sorted"].iloc[:r1[k_key]].query("gt_label == 1")["key"])
            print(
                f"[雙模型互補性 @ {pct_label}] 聯集={len(s0|s1)}/{r0['n_defects']} | "
                f"交集={len(s0&s1)} | 僅 {n0}={len(s0-s1)} | 僅 {n1}={len(s1-s0)}"
            )

    # 輸出 MuSc-V2 前 5% 抓漏成功瑕疵清單（方便直接去 anomaly_images/ 找三合一案例圖）
    for info in models_info:
        if "MuSc" in info["name"]:
            r = info["res"]
            top5_def = r["df_sorted"].iloc[:r["k5"]].query("gt_label == 1")[["rank", "batch", "filename", "score"]]
            top5_csv = os.path.join(args.out_dir, "dataset2_musc_top5_caught_defects.csv")
            top5_def.to_csv(top5_csv, index=False, encoding="utf-8-sig")
            print(f"[已輸出] MuSc-V2 前 5% 成功抓漏瑕疵清單（共 {len(top5_def)} 張）：{top5_csv}")
            print("         前 5 名抓漏案例（可直接去 anomaly_images/ 拿三合一圖貼 Page 7）：")
            for _, row in top5_def.head(5).iterrows():
                print(f"           Rank {int(row['rank']):03d} | Score={row['score']:.4f} | {row['batch']} | {row['filename']}")

    # 繪製完整版 (0-100%) 與 放大版 (0-30%) 曲線圖
    plot_recall_curve(models_info, os.path.join(args.out_dir, "fig_page7_d2_recall_curve_full.png"), x_max=100.0, title_suffix="(0% - 100%)")
    plot_recall_curve(models_info, os.path.join(args.out_dir, "fig_page7_d2_recall_curve_zoom30.png"), x_max=30.0, title_suffix="(Zoom-in: 0% - 30%)")


if __name__ == "__main__":
    main()
