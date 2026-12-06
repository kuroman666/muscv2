import argparse
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

# ==========================================
# 1. 預設檔案路徑（皆可透過指令列參數覆蓋）
# ==========================================
DEFAULT_GT_CSV = "dataset1_gt.csv"
DEFAULT_PRED_CSV = "escape_ranking_report.csv"
DEFAULT_SCORE_COL = "Max_Score"


# ==========================================
# 2. 工具函式
# ==========================================
def clean_stem(filename: str) -> str:
    """去掉路徑、子資料夾連接符 (__) 與副檔名，確保 100% 對得上"""
    base = os.path.basename(str(filename).strip())
    if "__" in base:
        base = base.split("__")[-1]
    return os.path.splitext(base)[0]


def calc_threshold_free_metrics(y_true: pd.Series, y_score: pd.Series) -> tuple:
    if y_true.nunique() < 2:
        return None, None
    return float(roc_auc_score(y_true, y_score)), float(average_precision_score(y_true, y_score))


def calc_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    total = len(y_true)
    acc = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # TPR
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "TPR": recall,
        "FPR": fpr,
        "F1": f1,
        "Youden_J": recall - fpr,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
    }


def find_roc_optimal_threshold(y_true: pd.Series, y_score: pd.Series):
    """
    依 ROC 曲線尋找理論最佳切點（Youden's J = TPR - FPR 最大值，即最靠近左上角 (0,1) 的切點）
    回傳: (best_th, metrics_dict, fpr_arr, tpr_arr)
    """
    if y_true.nunique() < 2:
        return None, None, None, None

    fpr_arr, tpr_arr, thresholds = roc_curve(y_true, y_score)
    j_scores = tpr_arr - fpr_arr
    # 只在有限門檻中取最大 Youden's J（避免取到 inf 門檻）
    finite_mask = np.isfinite(thresholds)
    if np.any(finite_mask):
        finite_indices = np.where(finite_mask)[0]
        best_idx = finite_indices[int(np.argmax(j_scores[finite_indices]))]
    else:
        best_idx = int(np.argmax(j_scores))

    best_th = float(thresholds[best_idx])
    y_pred = (y_score >= best_th).astype(int)
    best_m = calc_metrics(y_true, y_pred)
    return best_th, best_m, fpr_arr, tpr_arr


def find_best_acc_and_f1_thresholds(y_true: pd.Series, y_score: pd.Series):
    """掃描候選切點，找出最高 Accuracy 與最高 F1 切點（輔助參考）"""
    scores = sorted(y_score.unique())
    candidate_ths = scores + [scores[-1] + 1e-4]

    best_f1_th, best_f1_m = None, {"F1": -1}
    best_acc_th, best_acc_m = None, {"Accuracy": -1}

    for th in candidate_ths:
        y_pred = (y_score >= th).astype(int)
        m = calc_metrics(y_true, y_pred)
        if m["F1"] > best_f1_m["F1"]:
            best_f1_th, best_f1_m = float(th), m
        if m["Accuracy"] > best_acc_m["Accuracy"]:
            best_acc_th, best_acc_m = float(th), m

    return (best_acc_th, best_acc_m), (best_f1_th, best_f1_m)


def print_report(title: str, th: float, m: dict):
    print(f"\n📌 【{title}】 Threshold >= {th:.4f}")
    print(f"  - Precision : {m['Precision']:.2%}  |  Recall (TPR) : {m['Recall']:.2%}  |  F1 : {m['F1']:.2%}")
    print(f"  - Accuracy  : {m['Accuracy']:.2%} ({m['TP'] + m['TN']}/{m['TP'] + m['TN'] + m['FP'] + m['FN']})  |  FPR : {m['FPR']:.2%}")
    print(f"  - 混淆矩陣   : TP={m['TP']}, FN={m['FN']} (漏抓) | TN={m['TN']}, FP={m['FP']} (誤報)")


def save_roc_plot(
    fpr_arr,
    tpr_arr,
    auroc: float,
    roc_best_th: float,
    roc_best_m: dict,
    fixed_th,
    fixed_m,
    out_png: str,
    title: str,
):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("⚠️  未安裝 matplotlib，略過 ROC 曲線圖繪製（可用 pip install matplotlib 安裝）。")
        return

    plt.figure(figsize=(7.2, 6.2), dpi=200)
    plt.plot(fpr_arr, tpr_arr, color="#2563EB", lw=2.2, label=f"ROC Curve (AUROC = {auroc:.2%})")
    plt.plot([0, 1], [0, 1], color="#94A3B8", lw=1.2, linestyle="--", label="Random Guess")

    # 標註理論最佳切點（Youden's J）
    plt.scatter(
        [roc_best_m["FPR"]],
        [roc_best_m["TPR"]],
        color="#16A34A",
        s=110,
        zorder=5,
        marker="o",
        edgecolors="white",
        linewidths=1.2,
        label=(
            f"ROC Best Cutpoint (Th={roc_best_th:.4f})\n"
            f"P={roc_best_m['Precision']:.2%}, R={roc_best_m['Recall']:.2%}"
        ),
    )

    # 若有傳入外部通用門檻（Dataset 1 鎖定），同步標註在曲線上
    if fixed_th is not None and fixed_m is not None:
        plt.scatter(
            [fixed_m["FPR"]],
            [fixed_m["TPR"]],
            color="#DC2626",
            s=120,
            zorder=6,
            marker="D",
            edgecolors="white",
            linewidths=1.2,
            label=(
                f"General Threshold (Th={fixed_th:.4f})\n"
                f"P={fixed_m['Precision']:.2%}, R={fixed_m['Recall']:.2%}"
            ),
        )

    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.05])
    plt.xlabel("False Positive Rate (FPR)", fontsize=12)
    plt.ylabel("True Positive Rate (TPR / Recall)", fontsize=12)
    plt.title(title, fontsize=13, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend(loc="lower right", fontsize=9.5, frameon=True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
    print(f"📈 ROC 曲線圖已存至：{out_png}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="MuSc-V2 統一評估腳本：計算 AUROC、ROC 最佳切點 P/R、固定通用門檻 P/R 並輸出 ROC 曲線圖"
    )
    parser.add_argument("--gt", type=str, default=DEFAULT_GT_CSV, help="答案卷 CSV（dataset1_gt.csv 或 dataset2_gt.csv）")
    parser.add_argument("--pred", type=str, default=DEFAULT_PRED_CSV, help="MuSc-V2 輸出的 escape_ranking_report.csv")
    parser.add_argument("--score_col", type=str, default=DEFAULT_SCORE_COL, help="使用的分數欄位（預設 Max_Score）")
    parser.add_argument("--fixed_threshold", type=float, default=None,
                        help="選用：傳入從 Dataset 1 鎖定的通用門檻（例如 0.2690），直接套用於 Dataset 2 評估")
    parser.add_argument("--out_prefix", type=str, default=None,
                        help="輸出檔案前綴（預設自動依 GT 檔名決定，例如 dataset2_eval）")
    parser.add_argument("--plot_title", type=str, default=None, help="ROC 曲線圖標題")
    return parser.parse_args()


# ==========================================
# 3. 主程式
# ==========================================
def main():
    args = parse_args()

    gt_df = pd.read_csv(args.gt)
    pred_df = pd.read_csv(args.pred)

    gt_df["clean_key"] = gt_df["filename"].apply(clean_stem)
    pred_df["clean_key"] = pred_df["Original_Filename"].apply(clean_stem)

    gt_df["gt_label"] = pd.to_numeric(gt_df["gt_label"], errors="coerce").astype(int)
    pred_df[args.score_col] = pd.to_numeric(pred_df[args.score_col], errors="coerce")

    pred_clean = pred_df.groupby("clean_key", as_index=False)[args.score_col].max()
    merged = pd.merge(gt_df, pred_clean, on="clean_key", how="left")

    missing = merged[merged[args.score_col].isna()]
    if len(missing) > 0:
        print(f"⚠️  [警告] 有 {len(missing)} 張 GT 圖片在 {args.pred} 裡找不到對應分數：")
        for f in missing["filename"].head(10):
            print(f"    -> {f}")
        merged = merged.dropna(subset=[args.score_col]).copy()

    y_true = merged["gt_label"]
    y_score = merged[args.score_col]

    n_total = len(merged)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    pos_pct = (n_pos / n_total * 100) if n_total > 0 else 0.0

    # 自動推導輸出前綴
    if args.out_prefix:
        out_prefix = args.out_prefix
    else:
        gt_stem = os.path.splitext(os.path.basename(args.gt))[0]
        base_tag = gt_stem.replace("_gt", "")
        out_prefix = os.path.join(os.path.dirname(args.gt) or ".", f"{base_tag}_eval")

    out_detail_csv = f"{out_prefix}_detail.csv"
    out_summary_csv = f"{out_prefix}_summary.csv"
    out_roc_png = f"{out_prefix}_roc_curve.png"

    print("=" * 72)
    print(f"✅ 成功比對總張數: {n_total} 張（瑕疵: {n_pos} 張 [{pos_pct:.2f}%] / 正常: {n_neg} 張）")
    print("=" * 72)

    # 1. 核心三指標計算
    auroc, ap = calc_threshold_free_metrics(y_true, y_score)
    roc_best_th, roc_best_m, fpr_arr, tpr_arr = find_roc_optimal_threshold(y_true, y_score)
    (best_acc_th, best_acc_m), (best_f1_th, best_f1_m) = find_best_acc_and_f1_thresholds(y_true, y_score)

    fixed_m = None
    if args.fixed_threshold is not None:
        fixed_pred = (y_score >= args.fixed_threshold).astype(int)
        fixed_m = calc_metrics(y_true, fixed_pred)

    # 2. 印出老師要求的三組核心指標總覽
    auroc_str = f"{auroc:.2%}" if auroc is not None else "N/A"
    ap_str = f"{ap:.2%}" if ap is not None else "N/A"

    print("\n🏆 【核心三指標總覽（對齊會議決議）】")
    print(f"  1. AUROC                          : {auroc_str}  (AP: {ap_str})")
    if roc_best_m is not None:
        print(
            f"  2. ROC 最佳切點 (Youden's J 最大) : Precision={roc_best_m['Precision']:.2%} | "
            f"Recall={roc_best_m['Recall']:.2%} | F1={roc_best_m['F1']:.2%}  (Th >= {roc_best_th:.4f})"
        )
    if fixed_m is not None:
        print(
            f"  3. 通用門檻 Fixed Threshold       : Precision={fixed_m['Precision']:.2%} | "
            f"Recall={fixed_m['Recall']:.2%} | F1={fixed_m['F1']:.2%}  (Th >= {args.fixed_threshold:.4f})"
        )
        if roc_best_m is not None:
            dp = fixed_m["Precision"] - roc_best_m["Precision"]
            dr = fixed_m["Recall"] - roc_best_m["Recall"]
            print(f"     ↳ 與 ROC 最佳切點落差          : ΔPrecision = {dp:+.2%}, ΔRecall = {dr:+.2%}")
    else:
        if roc_best_th is not None:
            print(f"  💡 若此為 Dataset 1，請將 T_gen = {roc_best_th:.4f} 傳給 Dataset 2 的 --fixed_threshold")

    # 3. 詳細報表
    if roc_best_m is not None:
        print_report("指標 2｜ROC 最佳切點 (Youden's J 最大)", roc_best_th, roc_best_m)
    if fixed_m is not None:
        print_report("指標 3｜通用門檻 (Fixed General Threshold)", args.fixed_threshold, fixed_m)
    print_report("輔助參考｜F1-max 切點（對齊 MuSc-V2 原論文）", best_f1_th, best_f1_m)
    print_report("輔助參考｜最高 Accuracy 切點", best_acc_th, best_acc_m)

    # 4. 各批次細部表現
    if "batch" in merged.columns:
        eval_th = args.fixed_threshold if args.fixed_threshold is not None else roc_best_th
        th_label = "通用門檻" if args.fixed_threshold is not None else "全體 ROC 最佳切點"
        if eval_th is not None:
            print("\n" + "-" * 72)
            print(f"📊 【各批次表現】套用{th_label} (Threshold >= {eval_th:.4f})：")
            for batch, grp in merged.groupby("batch", sort=True):
                b_auroc, _ = calc_threshold_free_metrics(grp["gt_label"], grp[args.score_col])
                b_auroc_s = f"{b_auroc:.2%}" if b_auroc is not None else "N/A"
                m_sub = calc_metrics(grp["gt_label"], (grp[args.score_col] >= eval_th).astype(int))
                print(
                    f"  - {batch} ({len(grp)}張): AUROC={b_auroc_s} | P={m_sub['Precision']:.2%} | "
                    f"R={m_sub['Recall']:.2%} | Acc={m_sub['Accuracy']:.2%} | "
                    f"TP={m_sub['TP']}, FN={m_sub['FN']}, FP={m_sub['FP']}, TN={m_sub['TN']}"
                )

    # 5. 繪製 ROC 曲線圖
    if auroc is not None and roc_best_m is not None:
        plot_title = args.plot_title or f"ROC Curve ({os.path.basename(args.gt)}, N={n_total}, Pos={pos_pct:.1f}%)"
        save_roc_plot(
            fpr_arr, tpr_arr, auroc, roc_best_th, roc_best_m,
            args.fixed_threshold, fixed_m, out_roc_png, plot_title
        )

    # 6. 輸出彙整摘要 CSV（方便直接貼進簡報表格）
    summary_rows = []
    if roc_best_m is not None:
        summary_rows.append({
            "Setting": "ROC_Best_Cutpoint (Youden_J)",
            "Threshold": round(roc_best_th, 6),
            "AUROC": round(auroc, 6),
            "AP": round(ap, 6),
            "Precision": round(roc_best_m["Precision"], 6),
            "Recall": round(roc_best_m["Recall"], 6),
            "F1": round(roc_best_m["F1"], 6),
            "Accuracy": round(roc_best_m["Accuracy"], 6),
            "FPR": round(roc_best_m["FPR"], 6),
            "TP": roc_best_m["TP"], "FP": roc_best_m["FP"],
            "TN": roc_best_m["TN"], "FN": roc_best_m["FN"],
        })
    if fixed_m is not None:
        summary_rows.append({
            "Setting": "Fixed_General_Threshold",
            "Threshold": round(args.fixed_threshold, 6),
            "AUROC": round(auroc, 6) if auroc is not None else None,
            "AP": round(ap, 6) if ap is not None else None,
            "Precision": round(fixed_m["Precision"], 6),
            "Recall": round(fixed_m["Recall"], 6),
            "F1": round(fixed_m["F1"], 6),
            "Accuracy": round(fixed_m["Accuracy"], 6),
            "FPR": round(fixed_m["FPR"], 6),
            "TP": fixed_m["TP"], "FP": fixed_m["FP"],
            "TN": fixed_m["TN"], "FN": fixed_m["FN"],
        })
    summary_rows.append({
        "Setting": "F1_Max_Reference",
        "Threshold": round(best_f1_th, 6),
        "AUROC": round(auroc, 6) if auroc is not None else None,
        "AP": round(ap, 6) if ap is not None else None,
        "Precision": round(best_f1_m["Precision"], 6),
        "Recall": round(best_f1_m["Recall"], 6),
        "F1": round(best_f1_m["F1"], 6),
        "Accuracy": round(best_f1_m["Accuracy"], 6),
        "FPR": round(best_f1_m["FPR"], 6),
        "TP": best_f1_m["TP"], "FP": best_f1_m["FP"],
        "TN": best_f1_m["TN"], "FN": best_f1_m["FN"],
    })
    pd.DataFrame(summary_rows).to_csv(out_summary_csv, index=False, encoding="utf-8-sig")

    # 7. 輸出每張圖詳細對答案明細 CSV
    if roc_best_th is not None:
        merged["pred_roc_best"] = (y_score >= roc_best_th).astype(int)
        merged["correct_roc_best"] = (merged["pred_roc_best"] == y_true)
    if args.fixed_threshold is not None:
        merged["pred_fixed_th"] = (y_score >= args.fixed_threshold).astype(int)
        merged["correct_fixed_th"] = (merged["pred_fixed_th"] == y_true)
    merged["pred_f1max"] = (y_score >= best_f1_th).astype(int)
    merged["correct_f1max"] = (merged["pred_f1max"] == y_true)

    merged = merged.sort_values(by=args.score_col, ascending=False)
    merged.drop(columns=["clean_key"]).to_csv(out_detail_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print(f"📊 指標摘要表已存至：{out_summary_csv}")
    print(f"💾 逐圖明細表已存至：{out_detail_csv}")
    print("=" * 72)


if __name__ == "__main__":
    main()