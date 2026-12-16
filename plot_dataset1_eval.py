#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_dataset1_eval.py
對應簡報：
  - Page 5：Dataset 1 實測 ROC 曲線疊圖（FoundAD vs. MuSc-V2，標註 AUROC 與單一 Threshold 操作點）
  - Page 6：Dataset 1 正常 vs. 瑕疵 Anomaly Score 分佈對照圖（直觀展現分數分離度）

使用方式（在 Linux / Docker 終端機執行）：
  1. 雙模型對照（推薦）：
     python3 plot_dataset1_eval.py \
       --gt ./exp_1_to_1/dataset1_gt.csv \
       --musc_csv ./wafer_escape_results/.../escape_ranking_report.csv \
       --foundad_csv /path/to/foundad_dataset1_scores.csv \
       --out_dir ./fab_slide_figures

  2. 僅有 MuSc-V2 時（先出單模型圖，拿到 FoundAD CSV 後重跑即可）：
     python3 plot_dataset1_eval.py \
       --gt ./exp_1_to_1/dataset1_gt.csv \
       --musc_csv ./wafer_escape_results/.../escape_ranking_report.csv \
       --out_dir ./fab_slide_figures
"""

import os
import re
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 廠內無螢幕 Linux / Docker 必備
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

# ==============================================================================
# [預設路徑區] 也可直接改這裡，之後直接跑 python3 plot_dataset1_eval.py 即可
# ==============================================================================
DEFAULT_GT_CSV = "./exp_1_to_1/dataset1_gt.csv"
DEFAULT_MUSC_CSV = ""          # 填入 MuSc-V2 Dataset 1 的 escape_ranking_report.csv
DEFAULT_FOUNDAD_CSV = ""       # 填入 FoundAD Mix-222 Dataset 1 的分數 CSV（留空則僅畫 MuSc-V2）
DEFAULT_MUSC_THR = 0.2690
DEFAULT_FOUNDAD_THR = 0.157908
DEFAULT_OUT_DIR = "./fab_slide_figures"

# 簡報統一配色（深藍 / 青綠 / 暖紅 / 灰藍）
COLOR_MUSC = "#142A4A"      # Navy
COLOR_FOUNDAD = "#D97706"   # Warm Amber-Orange
COLOR_NORMAL = "#2962A3"    # Steel Blue
COLOR_DEFECT = "#DC2626"    # Crimson Red
COLOR_GRID = "#E2E8F0"


def extract_stem_key(val):
    """優先抓取晶圓 Lot.Slot ID (如 L19R85.05)；若無則退回清理後的檔名。"""
    s = os.path.basename(str(val).strip())
    # 優先比對晶圓 ID（例如 L19R85.05、L16T19.01）
    m = re.search(r"([A-Za-z][A-Za-z0-9]{4}\.\d{2})", s)
    if m:
        return m.group(1).upper()
    # 備案：移除常見前綴與 _OriginalCrop 後綴
    s = re.sub(r"^Rank\d+_Score[0-9.]+_Box\d+_", "", s)
    s = re.sub(r"^W\d{3}_{1,2}", "", s)
    stem = os.path.splitext(s)[0]
    stem = re.sub(r"_OriginalCrop$", "", stem, flags=re.IGNORECASE)
    return stem


def find_col(df, candidates, desc):
    """自動偵測欄位名稱（忽略大小寫）。"""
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
        out["batch"] = "ALL"

    out = out.drop_duplicates(subset=["key"]).reset_index(drop=True)
    return out


def load_pred(pred_paths, gt_df, model_name):
    if isinstance(pred_paths, str):
        pred_paths = [pred_paths]

    dfs = []
    for p in pred_paths:
        df = pd.read_csv(p)
        fname_col = find_col(df, ["Original_Filename", "filename", "image_name", "img_name", "file", "path", "image_path"], f"{model_name} 檔名")
        score_col = find_col(df, ["Max_Score", "anomaly_score", "image_score", "score", "pred_score", "Filtered_Max_Score", "Raw_Max_Score"], f"{model_name} 分數")
        sub = pd.DataFrame()
        sub["key"] = df[fname_col].apply(extract_stem_key)
        sub["score"] = pd.to_numeric(df[score_col], errors="coerce")
        dfs.append(sub)

    pred = pd.concat(dfs, ignore_index=True).dropna(subset=["score"]).drop_duplicates(subset=["key"])

    merged = pd.merge(gt_df, pred, on="key", how="left")
    missing = merged["score"].isna().sum()
    if missing > 0:
        print(f"[警告] {model_name} 有 {missing}/{len(gt_df)} 筆 GT 檔名未匹配到分數，已略過未匹配項目。")
        print("       未匹配範例：", merged[merged["score"].isna()]["filename"].head(5).tolist())
        merged = merged.dropna(subset=["score"]).reset_index(drop=True)

    return merged


def calc_metrics(merged, thr):
    y_true = merged["gt_label"].values
    y_score = merged["score"].values
    y_pred = (y_score >= thr).astype(int)

    auroc = roc_auc_score(y_true, y_score)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    fpr_pt = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr_pt = rec

    fpr, tpr, _ = roc_curve(y_true, y_score)
    return {
        "auroc": auroc,
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
        "fpr_pt": fpr_pt, "tpr_pt": tpr_pt,
        "fpr": fpr, "tpr": tpr,
        "thr": thr,
    }


def plot_roc_page5(models_info, out_path):
    """繪製 Page 5：Dataset 1 ROC 曲線疊圖（標註 AUROC 與單一 Threshold 操作點）。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # 隨機基準線
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.3, label="Random Baseline (AUROC = 50.0%)")

    offsets = [(14, -22), (14, 14)]
    for idx, info in enumerate(models_info):
        name = info["name"]
        m = info["metrics"]
        color = info["color"]
        marker = info["marker"]

        ax.plot(
            m["fpr"], m["tpr"],
            color=color, linewidth=2.6,
            label=f"{name} (AUROC = {m['auroc']*100:.2f}%)"
        )
        # 淺色填充面積（僅替第一條線填淡淡底色以示範 AUROC 概念）
        if idx == 0:
            ax.fill_between(m["fpr"], m["tpr"], alpha=0.08, color=color)

        # 單一 Threshold 操作點
        ax.scatter(
            [m["fpr_pt"]], [m["tpr_pt"]],
            color=color, s=110, marker=marker, zorder=6,
            edgecolors="white", linewidths=1.2
        )
        dx, dy = offsets[idx % len(offsets)]
        ann_text = (
            f"{name} Single Thr = {m['thr']:.4f}\n"
            f"(TPR={m['tpr_pt']*100:.1f}%, FPR={m['fpr_pt']*100:.1f}%)"
        )
        ax.annotate(
            ann_text,
            xy=(m["fpr_pt"], m["tpr_pt"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.8, fontweight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.92, lw=1.0),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.1)
        )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("False Positive Rate (FPR)", fontsize=11.5, fontweight="bold", color="#1E293B")
    ax.set_ylabel("True Positive Rate (TPR / Recall)", fontsize=11.5, fontweight="bold", color="#1E293B")
    ax.set_title("Dataset 1 ROC Curve & Single Threshold Operating Point", fontsize=12.5, fontweight="bold", color="#142A4A", pad=12)
    ax.grid(True, linestyle=":", color=COLOR_GRID, linewidth=1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[已輸出] Page 5 ROC 曲線圖：{out_path}")


def plot_score_dist_page6(models_info, out_path):
    """繪製 Page 6：Dataset 1 正常 vs. 瑕疵 Anomaly Score 分佈圖。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    n_models = len(models_info)
    fig, axes = plt.subplots(1, n_models, figsize=(5.2 * n_models, 4.6), dpi=300)
    if n_models == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")

    rng = np.random.default_rng(42)

    for ax, info in zip(axes, models_info):
        ax.set_facecolor("white")
        df = info["df"]
        m = info["metrics"]
        name = info["name"]

        norm_scores = df[df["gt_label"] == 0]["score"].values
        def_scores = df[df["gt_label"] == 1]["score"].values

        # 輕量箱型圖作為背景參考
        bp = ax.boxplot(
            [norm_scores, def_scores],
            positions=[0, 1],
            widths=0.42,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#1E293B", linewidth=1.8),
            whiskerprops=dict(color="#64748B", linewidth=1.1),
            capprops=dict(color="#64748B", linewidth=1.1),
        )
        bp["boxes"][0].set(facecolor="#DBEAFE", edgecolor=COLOR_NORMAL, alpha=0.65)
        bp["boxes"][1].set(facecolor="#FEE2E2", edgecolor=COLOR_DEFECT, alpha=0.65)

        # 個別樣本散點（加入微幅水平抖動）
        x_norm = rng.normal(0.0, 0.06, size=len(norm_scores))
        x_def = rng.normal(1.0, 0.06, size=len(def_scores))
        ax.scatter(x_norm, norm_scores, color=COLOR_NORMAL, s=48, alpha=0.88, edgecolors="white", lw=0.6, zorder=4, label=f"Normal (n={len(norm_scores)})")
        ax.scatter(x_def, def_scores, color=COLOR_DEFECT, s=48, alpha=0.88, edgecolors="white", lw=0.6, zorder=4, label=f"Defect (n={len(def_scores)})")

        # 單一 Threshold 水平虛線
        ax.axhline(m["thr"], color="#0F172A", linestyle="--", linewidth=1.6, zorder=5)
        ax.text(
            1.42, m["thr"], f"Thr = {m['thr']:.4f}",
            va="bottom", ha="right", fontsize=9.2, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="#94A3B8", alpha=0.9)
        )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Normal\n(GT = 0)", "Defect\n(GT = 1)"], fontsize=10.5, fontweight="bold", color="#1E293B")
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel("Anomaly Score", fontsize=11, fontweight="bold", color="#1E293B")
        ax.set_title(
            f"{name}\nAUROC = {m['auroc']*100:.2f}%  |  TP/FN/FP/TN = {m['tp']}/{m['fn']}/{m['fp']}/{m['tn']}",
            fontsize=11, fontweight="bold", color="#142A4A", pad=10
        )
        ax.grid(axis="y", linestyle=":", color=COLOR_GRID, linewidth=1.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[已輸出] Page 6 分數分佈圖：{out_path}")


def main():
    parser = argparse.ArgumentParser(description="Dataset 1 評估與簡報視覺化（Page 5 & Page 6）")
    parser.add_argument("--gt", type=str, default=DEFAULT_GT_CSV, help="dataset1_gt.csv 路徑")
    parser.add_argument("--musc_csv", type=str, default=DEFAULT_MUSC_CSV, help="MuSc-V2 escape_ranking_report.csv 路徑")
    parser.add_argument("--foundad_csv", nargs="+", default=None, help="FoundAD 分數 CSV 路徑（可填多份，空白隔開）")
    parser.add_argument("--musc_thr", type=float, default=DEFAULT_MUSC_THR, help="MuSc-V2 單一門檻")
    parser.add_argument("--foundad_thr", type=float, default=DEFAULT_FOUNDAD_THR, help="FoundAD 單一門檻")
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR, help="輸出圖片資料夾")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    gt_df = load_gt(args.gt)
    print(f"已載入 Dataset 1 GT：{len(gt_df)} 筆（瑕疵 {int(gt_df['gt_label'].sum())} / 正常 {int((gt_df['gt_label']==0).sum())}）")

    models_info = []
    if args.foundad_csv:
        valid_f = [p for p in args.foundad_csv if os.path.exists(p)]
        if valid_f:
            df_f = load_pred(valid_f, gt_df, "FoundAD Mix-222")
            m_f = calc_metrics(df_f, args.foundad_thr)
            models_info.append({"name": "FoundAD Mix-222", "df": df_f, "metrics": m_f, "color": COLOR_FOUNDAD, "marker": "D"})

    if args.musc_csv and os.path.exists(args.musc_csv):
        df_m = load_pred(args.musc_csv, gt_df, "MuSc-V2")
        m_m = calc_metrics(df_m, args.musc_thr)
        models_info.append({"name": "MuSc-V2", "df": df_m, "metrics": m_m, "color": COLOR_MUSC, "marker": "*"})

    if not models_info:
        raise SystemExit("[錯誤] 請至少提供 --musc_csv 或 --foundad_csv 之一的有效檔案路徑！")

    print("\n================ Dataset 1 指標核對表 ================")
    for info in models_info:
        m = info["metrics"]
        print(
            f"{info['name']:16s} | AUROC={m['auroc']*100:6.2f}% | "
            f"Acc={m['acc']*100:6.2f}% (Thr={m['thr']:.6f}) | "
            f"P={m['precision']*100:6.2f}% | R={m['recall']*100:6.2f}% | F1={m['f1']*100:6.2f}% | "
            f"TP/FN/FP/TN = {m['tp']}/{m['fn']}/{m['fp']}/{m['tn']}"
        )
    print("======================================================\n")

    plot_roc_page5(models_info, os.path.join(args.out_dir, "fig_page5_d1_roc_compare.png"))
    plot_score_dist_page6(models_info, os.path.join(args.out_dir, "fig_page6_d1_score_dist.png"))


if __name__ == "__main__":
    main()
