#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_batch_drift.py
W1 免 GPU 離線消融（4）：單批獨立推論 vs. 跨批合併推論（Data Drift 評估）。
比對 W639 / W642 / W646 各自獨立推論報表與 Dataset 2 (4,705 張) 合併推論報表，
針對各批交集樣本計算分數分布偏移、排名相關係數與檢出指標差異。

輸出檔案（預設存至 ./ablation_results/w1_offline/）：

batch_drift_summary.csv：各批單跑 vs. 合併跑的 Median、IQR、P90/P95、分數偏移量（median_shift）、AUROC、Recall @ 固定門檻 / Top 5% / Top 10% 與 Spearman 排名相關係數。

fig_drift_boxplot_compare.png：各批單跑 vs. 合併跑的分數盒鬚圖對照（直觀呈現跨批 data drift）。

fig_drift_recall_compare.png：各批 AUROC、Top 5%、Top 10% Recall 分組長條圖。
"""

import os
import re
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

COLOR_SINGLE = "#0F766E"   # Teal
COLOR_POOLED = "#142A4A"   # Navy
COLOR_THR = "#DC2626"      # Red


def round_half_up(x):
    return int(x + 0.5)


def extract_stem_key(val):
    """優先抓取晶圓 Lot.Slot ID (如 L19R85.05)；若無則退回清理後檔名。"""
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
    return "UNKNOWN"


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


def load_report(csv_path, desc):
    df = pd.read_csv(csv_path)
    fname_col = find_col(df, ["Original_Filename", "filename", "image_name", "file", "path"], f"{desc} 檔名")
    score_col = find_col(df, ["Max_Score", "anomaly_score", "score", "Filtered_Max_Score"], f"{desc} 分數")
    out = pd.DataFrame()
    out["key"] = df[fname_col].apply(extract_stem_key)
    out["filename"] = df[fname_col].astype(str)
    out["score"] = pd.to_numeric(df[score_col], errors="coerce")
    out = out.dropna(subset=["score"]).drop_duplicates(subset=["key"]).reset_index(drop=True)
    return out


def calc_metrics(scores, labels, keys, fixed_thr):
    work = pd.DataFrame({"key": keys, "score": scores, "label": labels})
    work = work.sort_values(by=["score", "key"], ascending=[False, True]).reset_index(drop=True)
    n_total = len(work)
    n_def = int(work["label"].sum())

    auroc = roc_auc_score(work["label"], work["score"]) * 100.0 if (0 < n_def < n_total) else np.nan
    flagged = work["score"] >= fixed_thr
    n_flag = int(flagged.sum())
    tp_fixed = int((flagged & (work["label"] == 1)).sum())

    k5 = max(1, round_half_up(n_total * 0.05))
    k10 = max(1, round_half_up(n_total * 0.10))
    tp5 = int(work.iloc[:k5]["label"].sum())
    tp10 = int(work.iloc[:k10]["label"].sum())

    arr = work["score"].values
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    p90, p95 = np.percentile(arr, [90, 95])

    return {
        "n_images": n_total,
        "n_defects": n_def,
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)), 4) if n_total > 1 else 0.0,
        "median": round(float(q50), 4),
        "iqr": round(float(q75 - q25), 4),
        "p90": round(float(p90), 4),
        "p95": round(float(p95), 4),
        "auroc": round(auroc, 2) if pd.notna(auroc) else np.nan,
        "recall_fixed": round(tp_fixed / n_def * 100.0, 2) if n_def > 0 else np.nan,
        "flag_rate_fixed": round(n_flag / n_total * 100.0, 2) if n_total > 0 else np.nan,
        "recall_top5": round(tp5 / n_def * 100.0, 2) if n_def > 0 else np.nan,
        "recall_top10": round(tp10 / n_def * 100.0, 2) if n_def > 0 else np.nan,
    }


def plot_boxplots(batch_pairs, fixed_thr, out_png):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    batches = list(batch_pairs.keys())
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=300)

    data_list = []
    positions = []
    colors = []
    tick_pos = []
    for i, b in enumerate(batches):
        base = i * 2.8
        data_list.append(batch_pairs[b]["score_single"].values)
        data_list.append(batch_pairs[b]["score_pooled"].values)
        positions.extend([base, base + 0.9])
        colors.extend([COLOR_SINGLE, COLOR_POOLED])
        tick_pos.append(base + 0.45)

    bp = ax.boxplot(
        data_list, positions=positions, widths=0.68, patch_artist=True,
        showfliers=False, medianprops=dict(color="#F59E0B", linewidth=1.8),
        whiskerprops=dict(color="#475569", linewidth=1.1),
        capprops=dict(color="#475569", linewidth=1.1),
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.78)
        patch.set_edgecolor("#1E293B")

    ax.axhline(fixed_thr, color=COLOR_THR, linestyle="--", linewidth=1.3, label=f"D1 Fixed Thr ({fixed_thr:.4f})")

    # Legend handles
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=COLOR_SINGLE, alpha=0.78, edgecolor="#1E293B", label="Single-Batch Inference"),
        Patch(facecolor=COLOR_POOLED, alpha=0.78, edgecolor="#1E293B", label="Cross-Batch Pooled (D2)"),
        plt.Line2D([0], [0], color=COLOR_THR, linestyle="--", linewidth=1.3, label=f"D1 Fixed Thr ({fixed_thr:.4f})"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8.8, frameon=True, edgecolor="#CBD5E1")

    ax.set_xticks(tick_pos)
    ax.set_xticklabels([f"{b}\n(n={len(batch_pairs[b])})" for b in batches], fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Anomaly Score (fliers hidden)", fontsize=10.5, fontweight="bold")
    ax.set_title("Single-Batch vs. Cross-Batch Pooled Score Distribution", fontsize=12, fontweight="bold", color="#142A4A", pad=10)
    ax.grid(axis="y", linestyle=":", color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[已輸出] 分布盒鬚圖：{out_png}")


def plot_recall_bars(summary_df, out_png):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    sub = summary_df[summary_df["batch"] != "ALL_COMBINED"].copy()
    batches = list(dict.fromkeys(sub["batch"].tolist()))
    metrics = [("auroc", "AUROC (%)"), ("recall_top5", "Recall @ Top 5% (%)"), ("recall_top10", "Recall @ Top 10% (%)")]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), dpi=300)
    x = np.arange(len(batches))
    w = 0.35

    for ax, (col, title) in zip(axes, metrics):
        s_vals = [sub[(sub["batch"] == b) & (sub["mode"] == "Single")][col].values[0] for b in batches]
        p_vals = [sub[(sub["batch"] == b) & (sub["mode"] == "Pooled")][col].values[0] for b in batches]
        b1 = ax.bar(x - w / 2, s_vals, w, color=COLOR_SINGLE, label="Single-Batch", alpha=0.88)
        b2 = ax.bar(x + w / 2, p_vals, w, color=COLOR_POOLED, label="Cross-Batch Pooled", alpha=0.88)

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            if pd.notna(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(batches, fontsize=10, fontweight="bold")
        ax.set_ylim(0, 112)
        ax.set_title(title, fontsize=11, fontweight="bold", color="#142A4A")
        ax.grid(axis="y", linestyle=":", color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(loc="lower right", fontsize=8.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[已輸出] 指標對照長條圖：{out_png}")


def main():
    parser = argparse.ArgumentParser(description="單批 vs. 跨批合併 Data Drift 分析")
    parser.add_argument("--gt", type=str, required=True, help="dataset2_gt.csv 或 master_gt.csv")
    parser.add_argument("--pooled", type=str, required=True, help="Dataset 2 合併推論 escape_ranking_report.csv")
    parser.add_argument("--w639", type=str, default="", help="W639 單批推論 escape_ranking_report.csv")
    parser.add_argument("--w642", type=str, default="", help="W642 單批推論 escape_ranking_report.csv")
    parser.add_argument("--w646", type=str, default="", help="W646 單批推論 escape_ranking_report.csv")
    parser.add_argument("--fixed_thr", type=float, default=0.2690)
    parser.add_argument("--out_dir", type=str, default="./ablation_results/w1_offline")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    defect_keys = load_defect_keys(args.gt)
    pooled_df = load_report(args.pooled, "Pooled")
    print(f"已載入 GT 確認瑕疵：{len(defect_keys)} 筆 | Pooled 報表：{len(pooled_df)} 筆")

    single_paths = {"W639": args.w639, "W642": args.w642, "W646": args.w646}
    rows = []
    batch_pairs = {}
    all_single_scores, all_pooled_scores, all_labels, all_keys = [], [], [], []

    for b_name, s_path in single_paths.items():
        if not s_path or not os.path.isfile(s_path):
            print(f"[跳過] 未提供或找不到 {b_name} 單批報表")
            continue
        s_df = load_report(s_path, b_name)
        merged = pd.merge(
            s_df[["key", "score"]], pooled_df[["key", "score"]],
            on="key", how="inner", suffixes=("_single", "_pooled")
        )
        merged["label"] = merged["key"].apply(lambda k: 1 if k in defect_keys else 0)
        batch_pairs[b_name] = merged
        print(f"[{b_name}] 單批 {len(s_df)} 張 -> 與 Pooled 交集 {len(merged)} 張（已知瑕疵 {int(merged['label'].sum())} 張）")

        spearman = merged["score_single"].corr(merged["score_pooled"], method="spearman")
        m_s = calc_metrics(merged["score_single"].values, merged["label"].values, merged["key"].values, args.fixed_thr)
        m_p = calc_metrics(merged["score_pooled"].values, merged["label"].values, merged["key"].values, args.fixed_thr)
        shift = round(m_p["median"] - m_s["median"], 4)

        rows.append({"batch": b_name, "mode": "Single", **m_s, "median_shift_p_minus_s": np.nan, "spearman_rank_corr": round(spearman, 4)})
        rows.append({"batch": b_name, "mode": "Pooled", **m_p, "median_shift_p_minus_s": shift, "spearman_rank_corr": round(spearman, 4)})

        all_single_scores.extend(merged["score_single"].tolist())
        all_pooled_scores.extend(merged["score_pooled"].tolist())
        all_labels.extend(merged["label"].tolist())
        all_keys.extend(merged["key"].tolist())

    if not rows:
        raise SystemExit("[錯誤] 沒有任何有效批次可比較。")

    # 彙整三批全部交集（檢視不跨批互評、直接拼回套用單一門檻的效果）
    if len(batch_pairs) >= 2:
        sp_all = pd.Series(all_single_scores).corr(pd.Series(all_pooled_scores), method="spearman")
        ma_s = calc_metrics(np.array(all_single_scores), np.array(all_labels), np.array(all_keys), args.fixed_thr)
        ma_p = calc_metrics(np.array(all_pooled_scores), np.array(all_labels), np.array(all_keys), args.fixed_thr)
        rows.append({"batch": "ALL_COMBINED", "mode": "Single", **ma_s, "median_shift_p_minus_s": np.nan, "spearman_rank_corr": round(sp_all, 4)})
        rows.append({"batch": "ALL_COMBINED", "mode": "Pooled", **ma_p, "median_shift_p_minus_s": round(ma_p["median"] - ma_s["median"], 4), "spearman_rank_corr": round(sp_all, 4)})

    summary_df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out_dir, "batch_drift_summary.csv")
    summary_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("\n================ 單批 vs. 跨批 Data Drift 彙整表 ================")
    print(summary_df.to_string(index=False))
    print(f"\n[已輸出] CSV：{out_csv}")

    plot_boxplots(batch_pairs, args.fixed_thr, os.path.join(args.out_dir, "fig_drift_boxplot_compare.png"))
    plot_recall_bars(summary_df, os.path.join(args.out_dir, "fig_drift_recall_compare.png"))


if __name__ == "__main__":
    main()