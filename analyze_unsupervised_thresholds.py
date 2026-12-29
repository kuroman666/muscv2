#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_unsupervised_thresholds.py
W1 免 GPU 離線消融（5）：無標註門檻策略比較 ＋ 盒鬚圖與分布斷層分析。
在完全不使用 GT 標籤的前提下，計算 Top-K%、median + k*sigma、median + 3*MAD、
Otsu 1D 斷層與上尾最大跳躍（GAP）門檻，並以 D1 固定門檻作為參考基準對照。
1. 跑「單批 vs. 跨批 data drift」
Bash
python3 analyze_batch_drift.py --gt "./exp_dataset2_25_to_1/dataset2_gt.csv" --pooled "貼上Dataset2合併_escape_ranking_report.csv" --w639 "貼上W639單批_escape_ranking_report.csv" --w642 "貼上W642單批_escape_ranking_report.csv" --w646 "貼上W646單批_escape_ranking_report.csv" --fixed_thr 0.2690 --out_dir "./ablation_results/w1_offline"
2. 跑「無標註門檻消融＋盒鬚圖」
Bash
python3 analyze_unsupervised_thresholds.py --gt "./exp_dataset2_25_to_1/dataset2_gt.csv" --pred "貼上Dataset2合併_escape_ranking_report.csv" --fixed_thr 0.2690 --out_dir "./ablation_results/w1_offline"
(註：這兩支跑完只需要幾秒鐘；若你的 Dataset 2 檔名裡沒有 W639/W642/W646 字樣，盒鬚圖右圖會自動合併成 ALL，左圖與所有 CSV 數值不受影響。)

輸出檔案：

unsupervised_thresholds_summary.csv：各門檻值、挑出張數與比例（flag_rate_pct）、抓回已知瑕疵數（tp / recall_pct）。

fig_d2_score_boxplot_by_batch.png：雙面板盒鬚圖（左：整體背景 vs. 已知瑕疵＋關鍵門檻線；右：W639 / W642 / W646 各批背景 vs. 已知瑕疵）。

fig_d2_threshold_dist.png：分數分布直方圖（線性＋對數 Y 軸雙圖），直接檢視是否如預期存在「正異常雙峰 GAP」或為單峰右偏分布。
"""

import os
import re
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

COLOR_BG = "#64748B"      # Slate
COLOR_DEF = "#DC2626"     # Red
COLOR_NAVY = "#142A4A"


def round_half_up(x):
    return int(x + 0.5)


def extract_stem_key(val):
    s = os.path.basename(str(val).strip())
    m = re.search(r"([A-Za-z][A-Za-z0-9]{4,6}\.\d{2})", s)
    if m:
        return m.group(1).upper()
    s = re.sub(r"^Rank\d+_Score[0-9.]+_Box\d+_", "", s)
    if "__" in s:
        s = s.split("__")[-1]
    return os.path.splitext(s)[0]


def infer_batch(val):
    s = str(val).upper()
    for b in ["W639", "W642", "W646"]:
        if b in s:
            return b
    return "ALL"


def find_col(df, candidates, desc):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(f"找不到 {desc} 欄位，目前欄位：{list(df.columns)}")


def load_defect_keys(gt_path):
    df = pd.read_csv(gt_path)
    fname_col = find_col(df, ["filename", "Original_Filename", "image_name", "file", "path"], "檔名")
    cols_lower = [c.lower() for c in df.columns]
    if "engineer_confirmed" in cols_lower:
        c_col = find_col(df, ["engineer_confirmed"], "engineer_confirmed")
        def_df = df[pd.to_numeric(df[c_col], errors="coerce") == 1]
    elif "gt_label" in cols_lower or "label" in cols_lower:
        l_col = find_col(df, ["gt_label", "label", "y_true", "is_defect"], "標籤")
        def_df = df[pd.to_numeric(df[l_col], errors="coerce") == 1]
    else:
        raise ValueError("GT 檔案需包含 engineer_confirmed 或 gt_label/label 欄位。")
    return set(def_df[fname_col].apply(extract_stem_key))


def compute_otsu_threshold(scores, bins=256):
    """純 NumPy 實作 1D Otsu 門檻（最大化類間變異數）。"""
    hist, bin_edges = np.histogram(scores, bins=bins)
    hist = hist.astype(np.float64)
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var_between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    best_idx = int(np.argmax(var_between))
    return float(centers[best_idx])


def compute_upper_tail_gap(scores, top_frac=0.20, skip_top=3):
    """在分數前 top_frac 區間內尋找相鄰最大跳躍（忽略最極端 skip_top 筆離群值）。"""
    s_desc = np.sort(scores)[::-1]
    end_idx = max(skip_top + 2, int(len(s_desc) * top_frac))
    seg = s_desc[skip_top:end_idx]
    if len(seg) < 2:
        return float(s_desc[0])
    diffs = seg[:-1] - seg[1:]
    idx = int(np.argmax(diffs))
    return float((seg[idx] + seg[idx + 1]) / 2.0)


def eval_threshold(df, method_name, category, thr):
    n_total = len(df)
    n_def = int(df["label"].sum())
    flagged = df["score"] >= thr
    n_flag = int(flagged.sum())
    tp = int((flagged & (df["label"] == 1)).sum())
    fn = n_def - tp
    unverified_flagged = n_flag - tp
    return {
        "category": category,
        "method": method_name,
        "threshold": round(float(thr), 6),
        "n_flagged": n_flag,
        "flag_rate_pct": round(n_flag / n_total * 100.0, 2) if n_total > 0 else np.nan,
        "tp_known_defect": tp,
        "fn_known_defect": fn,
        "recall_pct": round(tp / n_def * 100.0, 2) if n_def > 0 else np.nan,
        "unverified_flagged": unverified_flagged,
    }


def plot_boxplots(df, key_thrs, out_png):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.55]})

    # 左圖：整體 Background vs Known Defects
    bg_all = df[df["label"] == 0]["score"].values
    def_all = df[df["label"] == 1]["score"].values
    bp1 = ax1.boxplot(
        [bg_all, def_all], positions=[0, 1], widths=0.52, patch_artist=True,
        flierprops=dict(marker="o", markersize=2.2, alpha=0.25, markeredgecolor="none", markerfacecolor="#475569"),
        medianprops=dict(color="#F59E0B", linewidth=2.0),
    )
    bp1["boxes"][0].set(facecolor=COLOR_BG, alpha=0.65, edgecolor="#1E293B")
    bp1["boxes"][1].set(facecolor=COLOR_DEF, alpha=0.72, edgecolor="#7F1D1D")

    line_styles = [
        ("Top 5%", "#0F766E", "--"),
        ("Top 10%", "#2563EB", "--"),
        ("Median + 2.0σ", "#7C3AED", "-."),
        ("Otsu GAP", "#D97706", ":"),
        ("Ref: D1 Fixed", "#111827", "-"),
    ]
    for name, c, ls in line_styles:
        if name in key_thrs:
            ax1.axhline(key_thrs[name], color=c, linestyle=ls, linewidth=1.35, label=f"{name} ({key_thrs[name]:.3f})")

    ax1.set_xticks([0, 1])
    ax1.set_xticklabels([f"Background\n(n={len(bg_all):,})", f"Known Defect\n(n={len(def_all)})"], fontsize=10, fontweight="bold")
    ax1.set_ylabel("Anomaly Score", fontsize=10.5, fontweight="bold")
    ax1.set_title("Overall Score Boxplot & Thresholds", fontsize=11.5, fontweight="bold", color=COLOR_NAVY)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, edgecolor="#CBD5E1")
    ax1.grid(axis="y", linestyle=":", color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # 右圖：各批次 Background vs Known Defects
    batches = [b for b in ["W639", "W642", "W646"] if (df["batch"] == b).any()]
    if not batches:
        batches = ["ALL"]

    data_b, pos_b, col_b, tick_b, labels_b = [], [], [], [], []
    for i, b in enumerate(batches):
        sub = df[df["batch"] == b]
        s_bg = sub[sub["label"] == 0]["score"].values
        s_def = sub[sub["label"] == 1]["score"].values
        base = i * 2.6
        data_b.extend([s_bg, s_def])
        pos_b.extend([base, base + 0.85])
        col_b.extend([COLOR_BG, COLOR_DEF])
        tick_b.append(base + 0.425)
        labels_b.append(f"{b}\n(bg={len(s_bg)}, def={len(s_def)})")

    bp2 = ax2.boxplot(
        data_b, positions=pos_b, widths=0.62, patch_artist=True,
        flierprops=dict(marker="o", markersize=2.0, alpha=0.22, markeredgecolor="none", markerfacecolor="#475569"),
        medianprops=dict(color="#F59E0B", linewidth=1.8),
    )
    for patch, c in zip(bp2["boxes"], col_b):
        patch.set(facecolor=c, alpha=0.70, edgecolor="#1E293B")

    if "Ref: D1 Fixed" in key_thrs:
        ax2.axhline(key_thrs["Ref: D1 Fixed"], color="#111827", linestyle="-", linewidth=1.2, alpha=0.85)
    if "Top 10%" in key_thrs:
        ax2.axhline(key_thrs["Top 10%"], color="#2563EB", linestyle="--", linewidth=1.2, alpha=0.85)

    handles2 = [
        Patch(facecolor=COLOR_BG, alpha=0.70, edgecolor="#1E293B", label="Background (Unverified)"),
        Patch(facecolor=COLOR_DEF, alpha=0.70, edgecolor="#1E293B", label="Known Defect"),
    ]
    ax2.legend(handles=handles2, loc="upper left", fontsize=8.5, frameon=True, edgecolor="#CBD5E1")
    ax2.set_xticks(tick_b)
    ax2.set_xticklabels(labels_b, fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Anomaly Score", fontsize=10.5, fontweight="bold")
    ax2.set_title("Per-Batch Score Boxplot (Data Drift Check)", fontsize=11.5, fontweight="bold", color=COLOR_NAVY)
    ax2.grid(axis="y", linestyle=":", color="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[已輸出] 盒鬚圖：{out_png}")


def plot_histogram(df, key_thrs, out_png):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    bg = df[df["label"] == 0]["score"].values
    de = df[df["label"] == 1]["score"].values
    bins = np.linspace(float(df["score"].min()), float(np.percentile(df["score"], 99.8)), 65)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3), dpi=300)
    line_styles = [
        ("Top 5%", "#0F766E", "--"),
        ("Top 10%", "#2563EB", "--"),
        ("Median + 2.0σ", "#7C3AED", "-."),
        ("Otsu GAP", "#D97706", ":"),
        ("Ref: D1 Fixed", "#111827", "-"),
    ]

    for ax, use_log, title in [(ax1, False, "Score Distribution (Linear Scale)"), (ax2, True, "Score Distribution (Log Scale)")]:
        ax.hist(bg, bins=bins, color=COLOR_BG, alpha=0.55, label=f"Background (n={len(bg):,})")
        ax.hist(de, bins=bins, color=COLOR_DEF, alpha=0.78, label=f"Known Defect (n={len(de)})")
        for name, c, ls in line_styles:
            if name in key_thrs:
                ax.axvline(key_thrs[name], color=c, linestyle=ls, linewidth=1.4, label=f"{name} ({key_thrs[name]:.3f})")
        if use_log:
            ax.set_yscale("log")
        ax.set_xlabel("Anomaly Score (clipped at P99.8)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Count", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=COLOR_NAVY)
        ax.grid(axis="y", linestyle=":", color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, edgecolor="#CBD5E1")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[已輸出] 分布與斷層直方圖：{out_png}")


def main():
    parser = argparse.ArgumentParser(description="無標註門檻策略比較與盒鬚圖")
    parser.add_argument("--gt", type=str, required=True, help="dataset2_gt.csv 或 master_gt.csv")
    parser.add_argument("--pred", type=str, required=True, help="Dataset 2 escape_ranking_report.csv")
    parser.add_argument("--fixed_thr", type=float, default=0.2690, help="Dataset 1 固定門檻（僅作參考基準）")
    parser.add_argument("--out_dir", type=str, default="./ablation_results/w1_offline")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    defect_keys = load_defect_keys(args.gt)

    raw = pd.read_csv(args.pred)
    fname_col = find_col(raw, ["Original_Filename", "filename", "image_name", "file", "path"], "檔名")
    score_col = find_col(raw, ["Max_Score", "anomaly_score", "score", "Filtered_Max_Score"], "分數")

    df = pd.DataFrame()
    df["key"] = raw[fname_col].apply(extract_stem_key)
    df["filename"] = raw[fname_col].astype(str)
    df["score"] = pd.to_numeric(raw[score_col], errors="coerce")
    df = df.dropna(subset=["score"]).drop_duplicates(subset=["key"]).reset_index(drop=True)
    df["label"] = df["key"].apply(lambda k: 1 if k in defect_keys else 0)
    df["batch"] = df["filename"].apply(infer_batch)

    scores = df["score"].values
    s_desc = np.sort(scores)[::-1]
    n_total = len(scores)
    print(f"已載入報表：{n_total:,} 張（已知瑕疵 {int(df['label'].sum())} / 未全數複核背景 {int((df['label']==0).sum()):,}）")

    med = float(np.median(scores))
    std = float(np.std(scores, ddof=1))
    mad_std = float(1.4826 * np.median(np.abs(scores - med)))

    candidates = [
        ("Top-K%", "Top 5%", s_desc[max(0, round_half_up(n_total * 0.05) - 1)]),
        ("Top-K%", "Top 10%", s_desc[max(0, round_half_up(n_total * 0.10) - 1)]),
        ("Top-K%", "Top 15%", s_desc[max(0, round_half_up(n_total * 0.15) - 1)]),
        ("Statistical", "Median + 1.5σ", med + 1.5 * std),
        ("Statistical", "Median + 2.0σ", med + 2.0 * std),
        ("Statistical", "Median + 2.5σ", med + 2.5 * std),
        ("Statistical", "Median + 3.0σ", med + 3.0 * std),
        ("Statistical", "Median + 3.0×MAD", med + 3.0 * mad_std),
        ("GAP / Otsu", "Otsu GAP", compute_otsu_threshold(scores)),
        ("GAP / Otsu", "Upper-Tail Max Gap", compute_upper_tail_gap(scores)),
        ("Reference (Supervised)", "Ref: D1 Fixed", args.fixed_thr),
    ]

    rows = []
    key_thrs = {}
    for cat, name, thr in candidates:
        rows.append(eval_threshold(df, name, cat, thr))
        key_thrs[name] = float(thr)

    res_df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out_dir, "unsupervised_thresholds_summary.csv")
    res_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"\n[分數統計] median={med:.4f}, std={std:.4f}, robust_MAD_std={mad_std:.4f}")
    print("================ 無標註門檻策略比較表 ================")
    print(res_df.to_string(index=False))
    print(f"\n[已輸出] CSV：{out_csv}")

    plot_boxplots(df, key_thrs, os.path.join(args.out_dir, "fig_d2_score_boxplot_by_batch.png"))
    plot_histogram(df, key_thrs, os.path.join(args.out_dir, "fig_d2_threshold_dist.png"))


if __name__ == "__main__":
    main()