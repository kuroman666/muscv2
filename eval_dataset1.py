import argparse
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # 確保在無 GUI 的 Linux 伺服器 / Docker 中正常繪圖存檔
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


# ==========================================
# 1. 工具函式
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
    return roc_auc_score(y_true, y_score), average_precision_score(y_true, y_score)


def calc_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    total = len(y_true)
    acc = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "TPR": recall,
        "FPR": fpr,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
    }


def find_best_thresholds(y_true: pd.Series, y_score: pd.Series):
    """掃描所有候選切點，找出最高 Accuracy、最高 F1 與 ROC 最佳切點 (Youden's J)"""
    scores = sorted(y_score.unique())
    candidate_ths = scores + [scores[-1] + 1e-4]

    best_f1_th, best_f1_m = None, {"F1": -1}
    best_acc_th, best_acc_m = None, {"Accuracy": -1}

    for th in candidate_ths:
        y_pred = (y_score >= th).astype(int)
        m = calc_metrics(y_true, y_pred)

        if m["F1"] > best_f1_m["F1"]:
            best_f1_th, best_f1_m = th, m
        if m["Accuracy"] > best_acc_m["Accuracy"]:
            best_acc_th, best_acc_m = th, m

    # ROC 最佳切點（Youden's J = TPR - FPR 最大值）
    fpr_arr, tpr_arr, roc_ths = roc_curve(y_true, y_score)
    j_scores = tpr_arr - fpr_arr
    best_roc_idx = int(np.argmax(j_scores))
    roc_best_th = float(roc_ths[best_roc_idx])
    roc_best_m = calc_metrics(y_true, (y_score >= roc_best_th).astype(int))

    return (
        (best_acc_th, best_acc_m),
        (best_f1_th, best_f1_m),
        (roc_best_th, roc_best_m, fpr_arr, tpr_arr),
    )


def plot_roc_curve(
    fpr_arr,
    tpr_arr,
    auroc: float,
    roc_best_th: float,
    roc_best_m: dict,
    fixed_th: float,
    fixed_m: dict,
    out_png: str,
):
    """繪製 ROC 曲線，標註綠點（ROC 最佳切點）與紅菱形（固定門檻 T_gen）"""
    plt.figure(figsize=(6.5, 6.0))
    plt.plot(fpr_arr, tpr_arr, color="#1f77b4", lw=2.2, label=f"MuSc-V2 (AUROC = {auroc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1.2, linestyle="--", label="Random")

    # 綠點：ROC 最佳切點
    plt.scatter(
        roc_best_m["FPR"],
        roc_best_m["TPR"],
        color="#2ca02c",
        s=90,
        zorder=5,
        marker="o",
        label=(
            f"ROC Best (Th={roc_best_th:.4f}, "
            f"P={roc_best_m['Precision']:.1%}, R={roc_best_m['Recall']:.1%})"
        ),
    )

    # 紅菱形：套用固定門檻 T_gen
    if fixed_th is not None and fixed_m is not None:
        plt.scatter(
            fixed_m["FPR"],
            fixed_m["TPR"],
            color="#d62728",
            s=100,
            zorder=6,
            marker="D",
            label=(
                f"Fixed T_gen (Th={fixed_th:.4f}, "
                f"P={fixed_m['Precision']:.1%}, R={fixed_m['Recall']:.1%})"
            ),
        )

    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel("False Positive Rate (FPR)", fontsize=11)
    plt.ylabel("True Positive Rate (TPR / Recall)", fontsize=11)
    plt.title("ROC Curve", fontsize=13)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def print_report(title: str, th: float, m: dict):
    print(f"\n📌 【{title}】 Threshold >= {th:.4f}")
    print(f"   - Accuracy  : {m['Accuracy']:.2%} ({m['TP'] + m['TN']}/{m['TP'] + m['TN'] + m['FP'] + m['FN']})")
    print(f"   - Precision : {m['Precision']:.2%} | Recall : {m['Recall']:.2%} | F1 : {m['F1']:.2%}")
    print(f"   - 混淆矩陣  : TP={m['TP']}, FN={m['FN']} (漏抓) | TN={m['TN']}, FP={m['FP']} (誤報)")


# ==========================================
# 2. 主程式
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser(description="MuSc-V2 評估腳本（支援固定門檻 T_gen 與 ROC 繪圖）")
    parser.add_argument("--gt", default="dataset1_gt.csv", help="答案卷 CSV 路徑")
    parser.add_argument("--pred", default="escape_ranking_report.csv", help="推論報表 CSV 路徑")
    parser.add_argument(
        "--fixed_threshold",
        type=float,
        default=None,
        help="套用固定通用門檻 T_gen（跑 Dataset 2 時填入 Dataset 1 鎖定的門檻）",
    )
    parser.add_argument(
        "--out_prefix",
        default=None,
        help="輸出檔名前綴（預設自動依 --gt 命名，例如 dataset2_eval）",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 自動決定輸出檔名前綴
    if args.out_prefix:
        out_prefix = args.out_prefix
    else:
        gt_stem = os.path.splitext(os.path.basename(args.gt))[0]
        out_prefix = gt_stem.replace("_gt", "_eval") if gt_stem.endswith("_gt") else f"{gt_stem}_eval"

    out_detail_csv = f"{out_prefix}_detail.csv"
    out_summary_csv = f"{out_prefix}_summary.csv"
    out_roc_png = f"{out_prefix}_roc_curve.png"

    gt_df = pd.read_csv(args.gt)
    pred_df = pd.read_csv(args.pred)

    gt_df["clean_key"] = gt_df["filename"].apply(clean_stem)
    pred_df["clean_key"] = pred_df["Original_Filename"].apply(clean_stem)

    gt_df["gt_label"] = pd.to_numeric(gt_df["gt_label"], errors="coerce").astype(int)
    pred_df["Max_Score"] = pd.to_numeric(pred_df["Max_Score"], errors="coerce")

    pred_clean = pred_df.groupby("clean_key", as_index=False)["Max_Score"].max()
    merged = pd.merge(gt_df, pred_clean, on="clean_key", how="left")

    missing = merged[merged["Max_Score"].isna()]
    if len(missing) > 0:
        print(f"⚠️ [警告] 有 {len(missing)} 張 GT 圖片在 {args.pred} 裡找不到對應分數：")
        for f in missing["filename"].head(10):
            print(f"   -> {f}")
        merged = merged.dropna(subset=["Max_Score"]).copy()

    n_total = len(merged)
    n_pos = int((merged["gt_label"] == 1).sum())
    n_neg = int((merged["gt_label"] == 0).sum())

    print("=" * 70)
    print(f"✅ 成功比對總張數: {n_total} 張（瑕疵: {n_pos} 張 / 正常: {n_neg} 張）")
    print("=" * 70)

    # 1. 整體指標與切點
    auroc, ap = calc_threshold_free_metrics(merged["gt_label"], merged["Max_Score"])
    (best_acc_th, best_acc_m), (best_f1_th, best_f1_m), (roc_best_th, roc_best_m, fpr_arr, tpr_arr) = (
        find_best_thresholds(merged["gt_label"], merged["Max_Score"])
    )

    auroc_str = f"{auroc:.4f} ({auroc:.2%})" if auroc is not None else "N/A"
    ap_str = f"{ap:.4f} ({ap:.2%})" if ap is not None else "N/A"

    print("\n🏆 【全體總覽】")
    print(f"   - AUROC          : {auroc_str}")
    print(f"   - AP             : {ap_str}")
    print(f"   - ROC 最佳門檻   : {roc_best_th:.4f}  <-- (若為 Dataset 1，請鎖定此值作為 T_gen)")
    print(f"   - F1-max         : {best_f1_m['F1']:.2%} (Threshold >= {best_f1_th:.4f})")

    print_report("ROC 最佳切點 (Youden's J)", roc_best_th, roc_best_m)
    print_report("全體 F1-max 切點", best_f1_th, best_f1_m)

    # 2. 若有帶入固定門檻 T_gen，計算泛化表現與落差
    fixed_m = None
    delta_p, delta_r = None, None
    if args.fixed_threshold is not None:
        fixed_m = calc_metrics(merged["gt_label"], (merged["Max_Score"] >= args.fixed_threshold).astype(int))
        delta_p = fixed_m["Precision"] - roc_best_m["Precision"]
        delta_r = fixed_m["Recall"] - roc_best_m["Recall"]
        print_report(f"套用固定通用門檻 T_gen ({args.fixed_threshold:.4f})", args.fixed_threshold, fixed_m)
        print(f"   - 門檻泛化落差 (vs ROC 最佳切點): ΔP = {delta_p:+.2%} | ΔR = {delta_r:+.2%}")

    # 3. 各批次細部表現（以 T_gen 優先，否則以 ROC 最佳切點）
    ref_th = args.fixed_threshold if args.fixed_threshold is not None else roc_best_th
    ref_label = f"T_gen ({ref_th:.4f})" if args.fixed_threshold is not None else f"ROC 最佳切點 ({ref_th:.4f})"
    if "batch" in merged.columns:
        print("\n" + "-" * 70)
        print(f"📊 【各批次表現】套用 {ref_label}：")
        for batch, grp in merged.groupby("batch", sort=True):
            b_auroc, _ = calc_threshold_free_metrics(grp["gt_label"], grp["Max_Score"])
            b_auroc_s = f"{b_auroc:.2%}" if b_auroc is not None else "N/A"
            m_sub = calc_metrics(grp["gt_label"], (grp["Max_Score"] >= ref_th).astype(int))
            print(
                f"   - {batch}: AUROC={b_auroc_s} | P={m_sub['Precision']:.2%}, R={m_sub['Recall']:.2%} | "
                f"TP={m_sub['TP']}, FN={m_sub['FN']}, FP={m_sub['FP']}, TN={m_sub['TN']}"
            )

    # 4. 繪製 ROC 曲線圖
    if auroc is not None:
        plot_roc_curve(
            fpr_arr,
            tpr_arr,
            auroc,
            roc_best_th,
            roc_best_m,
            args.fixed_threshold,
            fixed_m,
            out_roc_png,
        )

    # 5. 輸出摘要 CSV（方便直接抄進簡報 / Google Sheet）
    summary_rows = [
        {"指標": "總張數 (瑕疵 / 正常)", "數值": f"{n_total} ({n_pos} / {n_neg})"},
        {"指標": "AUROC", "數值": f"{auroc:.4f}" if auroc is not None else "N/A"},
        {"指標": "ROC 最佳切點門檻", "數值": f"{roc_best_th:.4f}"},
        {"指標": "ROC 最佳切點 Precision", "數值": f"{roc_best_m['Precision']:.2%}"},
        {"指標": "ROC 最佳切點 Recall", "數值": f"{roc_best_m['Recall']:.2%}"},
        {"指標": "F1-max", "數值": f"{best_f1_m['F1']:.2%}"},
    ]
    if fixed_m is not None:
        summary_rows.extend([
            {"指標": "套用通用門檻 (T_gen)", "數值": f"{args.fixed_threshold:.4f}"},
            {"指標": "通用門檻 Precision", "數值": f"{fixed_m['Precision']:.2%}"},
            {"指標": "通用門檻 Recall", "數值": f"{fixed_m['Recall']:.2%}"},
            {"指標": "門檻泛化落差 (ΔP / ΔR)", "數值": f"{delta_p:+.2%} / {delta_r:+.2%}"},
        ])
    pd.DataFrame(summary_rows).to_csv(out_summary_csv, index=False, encoding="utf-8-sig")

    # 6. 輸出逐張明細 CSV
    merged["pred_roc_best"] = (merged["Max_Score"] >= roc_best_th).astype(int)
    merged["correct_roc_best"] = merged["pred_roc_best"] == merged["gt_label"]
    if args.fixed_threshold is not None:
        merged["pred_fixed_th"] = (merged["Max_Score"] >= args.fixed_threshold).astype(int)
        merged["correct_fixed_th"] = merged["pred_fixed_th"] == merged["gt_label"]

    merged = merged.sort_values(by="Max_Score", ascending=False)
    merged.drop(columns=["clean_key"]).to_csv(out_detail_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print(f"💾 摘要表已存至：{out_summary_csv}")
    print(f"💾 明細表已存至：{out_detail_csv}")
    if auroc is not None:
        print(f"📈 ROC 圖已存至：{out_roc_png}")
    print("=" * 70)


if __name__ == "__main__":
    main()