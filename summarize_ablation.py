#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
summarize_ablation.py
讀取 ablation_manifest.csv 與 GT (master_gt.csv 或 dataset2_gt.csv)，
自動彙整各批次、各消融設定的推論耗時、AUROC、固定門檻 Recall 與 Top 5%/10% Recall，
並輸出 ablation_summary.csv 與 fig_speed_vs_recall.png。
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


def find_col(df, candidates, desc):
    lower_map = {}
    for c in df.columns:
        lower_map[c.lower()] = c
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(f"找不到 {desc} 欄位，目前欄位：{list(df.columns)}")


def load_defect_keys(gt_path):
    """從 master_gt.csv 或 dataset2_gt.csv 取得所有已知確認瑕疵的 key 集合。"""
    df = pd.read_csv(gt_path)
    fname_col = find_col(df, ["filename", "Original_Filename", "image_name", "file", "path"], "檔名")

    cols_lower = [c.lower() for c in df.columns]
    if "engineer_confirmed" in cols_lower:
        c_col = find_col(df, ["engineer_confirmed"], "工程師確認欄位")
        def_df = df[pd.to_numeric(df[c_col], errors="coerce") == 1]
    elif "gt_label" in cols_lower or "label" in cols_lower:
        l_col = find_col(df, ["gt_label", "label", "y_true", "is_defect"], "標籤欄位")
        def_df = df[pd.to_numeric(df[l_col], errors="coerce") == 1]
    else:
        raise ValueError("GT 檔案需包含 engineer_confirmed 或 gt_label/label 欄位。")

    defect_keys = set()
    for val in def_df[fname_col]:
        defect_keys.add(extract_stem_key(val))
    return defect_keys


def parse_step_seconds(log_path, fallback_wall):
    """從 log.txt 嘗試解析 Step 2 與總耗時秒數。"""
    step2_sec = np.nan
    total_sec = float(fallback_wall) if pd.notna(fallback_wall) else np.nan

    if not log_path or not os.path.isfile(str(log_path)):
        return total_sec, step2_sec

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.search(r"\((\d+(?:\.\d+)?)\s*(?:秒|sec)\)", line, re.IGNORECASE)
            if not m:
                continue
            sec_val = float(m.group(1))
            if "Step 2" in line or "同座標互評" in line:
                step2_sec = sec_val
            elif "總耗時" in line or "Total" in line:
                total_sec = sec_val
    return total_sec, step2_sec


def round_half_up(x):
    return int(x + 0.5)


def evaluate_report(report_csv, defect_keys, fixed_thr):
    df = pd.read_csv(report_csv)
    fname_col = find_col(df, ["Original_Filename", "filename", "image_name", "file"], "檔名")
    score_col = find_col(df, ["Max_Score", "anomaly_score", "score", "Filtered_Max_Score"], "分數")

    work = pd.DataFrame()
    work["key"] = df[fname_col].apply(extract_stem_key)
    work["score"] = pd.to_numeric(df[score_col], errors="coerce")
    work = work.dropna(subset=["score"]).drop_duplicates(subset=["key"]).reset_index(drop=True)

    labels = []
    for k in work["key"]:
        if k in defect_keys:
            labels.append(1)
        else:
            labels.append(0)
    work["gt_label"] = labels

    work = work.sort_values(by=["score", "key"], ascending=[False, True]).reset_index(drop=True)
    n_total = len(work)
    n_def = int(work["gt_label"].sum())

    if n_def > 0 and n_def < n_total:
        auroc = roc_auc_score(work["gt_label"].values, work["score"].values) * 100.0
    else:
        auroc = np.nan

    flagged = work["score"] >= fixed_thr
    n_flag = int(flagged.sum())
    tp_fixed = int((flagged & (work["gt_label"] == 1)).sum())
    rec_fixed = (tp_fixed / n_def * 100.0) if n_def > 0 else np.nan
    flag_rate = (n_flag / n_total * 100.0) if n_total > 0 else np.nan

    k5 = max(1, round_half_up(n_total * 0.05))
    k10 = max(1, round_half_up(n_total * 0.10))
    tp5 = int(work.iloc[:k5]["gt_label"].sum())
    tp10 = int(work.iloc[:k10]["gt_label"].sum())
    rec5 = (tp5 / n_def * 100.0) if n_def > 0 else np.nan
    rec10 = (tp10 / n_def * 100.0) if n_def > 0 else np.nan

    return {
        "n_images": n_total,
        "n_defects": n_def,
        "auroc": auroc,
        "tp_fixed": tp_fixed,
        "n_flagged": n_flag,
        "recall_fixed": rec_fixed,
        "flag_rate": flag_rate,
        "tp_top5": tp5,
        "recall_top5": rec5,
        "tp_top10": tp10,
        "recall_top10": rec10,
    }


def plot_summary(summary_df, out_png):
    batches = []
    for b in summary_df["batch"]:
        if b not in batches:
            batches.append(b)
    if not batches:
        return

    fig, axes = plt.subplots(1, len(batches), figsize=(5.2 * len(batches), 4.4), dpi=300)
    if len(batches) == 1:
        axes = [axes]

    for ax, batch in zip(axes, batches):
        sub = summary_df[summary_df["batch"] == batch].copy()
        x_min = sub["total_sec"].values / 60.0
        y_rec10 = sub["recall_top10"].values
        y_auroc = sub["auroc"].values

        ax.scatter(x_min, y_auroc, color="#142A4A", s=80, marker="o", label="AUROC (%)")
        ax.scatter(x_min, y_rec10, color="#DC2626", s=85, marker="^", label="Recall @ Top 10% (%)")

        for i in range(len(sub)):
            cfg = str(sub.iloc[i]["config"])
            xm = x_min[i]
            ya = y_auroc[i]
            yr = y_rec10[i]
            if pd.notna(ya):
                ax.annotate(cfg, (xm, ya), xytext=(6, 6), textcoords="offset points", fontsize=8, color="#142A4A")
            if pd.notna(yr):
                ax.annotate(cfg, (xm, yr), xytext=(6, -12), textcoords="offset points", fontsize=8, color="#DC2626")

        ax.set_title(f"{batch} Speed vs. Performance", fontsize=11.5, fontweight="bold", color="#142A4A")
        ax.set_xlabel("Total Time (minutes)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle=":", color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[已輸出] 速度與準度對照圖: {out_png}")


def main():
    parser = argparse.ArgumentParser(description="彙整 MuSc-V2 速度消融實驗結果")
    parser.add_argument("--manifest", type=str, default="./ablation_results/ablation_manifest.csv")
    parser.add_argument("--gt", type=str, required=True, help="master_gt.csv 或 dataset2_gt.csv 路徑")
    parser.add_argument("--fixed_thr", type=float, default=0.2690)
    parser.add_argument("--out_dir", type=str, default="./ablation_results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    defect_keys = load_defect_keys(args.gt)
    print(f"已載入確認瑕疵鍵值: {len(defect_keys)} 筆")

    mf = pd.read_csv(args.manifest)
    rows = []

    for i in range(len(mf)):
        rec = mf.iloc[i]
        report_csv = str(rec["report_csv"]).strip()
        if not os.path.isfile(report_csv):
            print(f"[跳過] 找不到報表: {rec['batch']} / {rec['config']} -> {report_csv}")
            continue

        metrics = evaluate_report(report_csv, defect_keys, args.fixed_thr)
        log_txt = str(rec["log_txt"]) if "log_txt" in mf.columns else ""
        wall_sec = rec["wall_sec"] if "wall_sec" in mf.columns else np.nan
        total_sec, step2_sec = parse_step_seconds(log_txt, wall_sec)
        sec_per_img = total_sec / metrics["n_images"] if (pd.notna(total_sec) and metrics["n_images"] > 0) else np.nan

        rows.append({
            "batch": str(rec["batch"]),
            "config": str(rec["config"]),
            "max_peer_tiles": rec["max_peer_tiles"],
            "layers": str(rec["layers"]),
            "n_images": metrics["n_images"],
            "n_defects": metrics["n_defects"],
            "total_sec": round(total_sec, 2) if pd.notna(total_sec) else np.nan,
            "total_min": round(total_sec / 60.0, 2) if pd.notna(total_sec) else np.nan,
            "step2_sec": round(step2_sec, 2) if pd.notna(step2_sec) else np.nan,
            "sec_per_img": round(sec_per_img, 2) if pd.notna(sec_per_img) else np.nan,
            "auroc": round(metrics["auroc"], 2) if pd.notna(metrics["auroc"]) else np.nan,
            "recall_fixed": round(metrics["recall_fixed"], 2) if pd.notna(metrics["recall_fixed"]) else np.nan,
            "flag_rate": round(metrics["flag_rate"], 2) if pd.notna(metrics["flag_rate"]) else np.nan,
            "recall_top5": round(metrics["recall_top5"], 2) if pd.notna(metrics["recall_top5"]) else np.nan,
            "recall_top10": round(metrics["recall_top10"], 2) if pd.notna(metrics["recall_top10"]) else np.nan,
            "tp_top10": metrics["tp_top10"],
        })

    if not rows:
        raise SystemExit("[錯誤] 沒有任何有效報表可彙整。")

    summary_df = pd.DataFrame(rows)

    # 若各批次有填入 peer150_L4 (或 baseline) 則計算加速倍率
    base_time_map = {}
    for i in range(len(summary_df)):
        cfg = summary_df.iloc[i]["config"].lower()
        b = summary_df.iloc[i]["batch"]
        if ("150" in cfg and "l4" in cfg) or ("base" in cfg):
            base_time_map[b] = summary_df.iloc[i]["total_sec"]

    speedups = []
    for i in range(len(summary_df)):
        b = summary_df.iloc[i]["batch"]
        t_cur = summary_df.iloc[i]["total_sec"]
        if b in base_time_map and pd.notna(t_cur) and t_cur > 0:
            speedups.append(round(base_time_map[b] / t_cur, 2))
        else:
            speedups.append(np.nan)
    summary_df["speedup_vs_base"] = speedups

    out_csv = os.path.join(args.out_dir, "ablation_summary.csv")
    summary_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\n================ 速度消融彙整表 ================")
    print(summary_df.to_string(index=False))
    print(f"\n[已輸出] 彙整 CSV: {out_csv}")

    plot_summary(summary_df, os.path.join(args.out_dir, "fig_speed_vs_recall.png"))


if __name__ == "__main__":
    main()