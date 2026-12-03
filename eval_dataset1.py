import os
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

# ==========================================
# 1. 設定檔案路徑
# ==========================================
GT_CSV = "dataset1_gt.csv"
PRED_CSV = "escape_ranking_report.csv"          # 改成 Step 2 產出的報表路徑
OUTPUT_DETAIL_CSV = "dataset1_eval_detail.csv"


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

    return {
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
    }


def find_best_thresholds(y_true: pd.Series, y_score: pd.Series):
    """掃描所有候選切點，找出最高 Accuracy 與最高 F1 切點"""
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

    return (best_acc_th, best_acc_m), (best_f1_th, best_f1_m)


def print_report(title: str, th: float, m: dict):
    print(f"\n📌 【{title}】 Threshold >= {th:.4f}")
    print(f"  - Accuracy  : {m['Accuracy']:.2%} ({m['TP'] + m['TN']}/{m['TP'] + m['TN'] + m['FP'] + m['FN']})")
    print(f"  - Precision : {m['Precision']:.2%}  |  Recall : {m['Recall']:.2%}  |  F1 : {m['F1']:.2%}")
    print(f"  - 混淆矩陣   : TP={m['TP']}, FN={m['FN']} (漏抓) | TN={m['TN']}, FP={m['FP']} (誤報)")


# ==========================================
# 3. 主程式
# ==========================================
def main():
    gt_df = pd.read_csv(GT_CSV)
    pred_df = pd.read_csv(PRED_CSV)

    gt_df["clean_key"] = gt_df["filename"].apply(clean_stem)
    pred_df["clean_key"] = pred_df["Original_Filename"].apply(clean_stem)

    gt_df["gt_label"] = pd.to_numeric(gt_df["gt_label"], errors="coerce").astype(int)
    pred_df["Max_Score"] = pd.to_numeric(pred_df["Max_Score"], errors="coerce")

    pred_clean = pred_df.groupby("clean_key", as_index=False)["Max_Score"].max()
    merged = pd.merge(gt_df, pred_clean, on="clean_key", how="left")

    missing = merged[merged["Max_Score"].isna()]
    if len(missing) > 0:
        print(f"⚠️  [警告] 有 {len(missing)} 張 GT 圖片在 {PRED_CSV} 裡找不到對應分數：")
        for f in missing["filename"].head(10):
            print(f"    -> {f}")
        merged = merged.dropna(subset=["Max_Score"]).copy()

    n_total = len(merged)
    n_pos = int((merged["gt_label"] == 1).sum())
    n_neg = int((merged["gt_label"] == 0).sum())

    print("=" * 68)
    print(f"✅ 成功比對總張數: {n_total} 張（瑕疵: {n_pos} 張 / 正常: {n_neg} 張）")
    print("=" * 68)

    # 1. 整體指標
    auroc, ap = calc_threshold_free_metrics(merged["gt_label"], merged["Max_Score"])
    (best_acc_th, best_acc_m), (best_f1_th, best_f1_m) = find_best_thresholds(
        merged["gt_label"], merged["Max_Score"]
    )

    auroc_str = f"{auroc:.2%}" if auroc is not None else "N/A"
    ap_str = f"{ap:.2%}" if ap is not None else "N/A"
    print("\n🏆 【全體總覽（原論文 Sec. IV-A2 + Accuracy）】")
    print(f"  - Best Accuracy : {best_acc_m['Accuracy']:.2%}  (Threshold >= {best_acc_th:.4f})")
    print(f"  - AUROC-cls     : {auroc_str}")
    print(f"  - AP-cls        : {ap_str}")
    print(f"  - F1-max-cls    : {best_f1_m['F1']:.2%}  (Threshold >= {best_f1_th:.4f})")

    print_report("全體最高 Accuracy 切點", best_acc_th, best_acc_m)
    print_report("全體 F1-max 切點（對齊原論文）", best_f1_th, best_f1_m)

    # 2. 各批次 Accuracy 細部表現
    if "batch" in merged.columns:
        print("\n" + "-" * 68)
        print(f"📊 【各批次 Accuracy】套用全體統一最佳切點 (Threshold >= {best_acc_th:.4f})：")
        for batch, grp in merged.groupby("batch", sort=True):
            b_auroc, b_ap = calc_threshold_free_metrics(grp["gt_label"], grp["Max_Score"])
            b_auroc_s = f"{b_auroc:.2%}" if b_auroc is not None else "N/A"
            m_sub = calc_metrics(grp["gt_label"], (grp["Max_Score"] >= best_acc_th).astype(int))
            print(
                f"  - {batch}: Accuracy={m_sub['Accuracy']:.2%} ({m_sub['TP']+m_sub['TN']}/{len(grp)}) | "
                f"AUROC={b_auroc_s} | TP={m_sub['TP']}, FN={m_sub['FN']}, FP={m_sub['FP']}, TN={m_sub['TN']}"
            )

        print("\n📊 【各批次獨立最佳 Accuracy】各自找最佳切點（對照參考）：")
        for batch, grp in merged.groupby("batch", sort=True):
            (sub_th, sub_m), _ = find_best_thresholds(grp["gt_label"], grp["Max_Score"])
            print(
                f"  - {batch}: Best Acc={sub_m['Accuracy']:.2%} ({sub_m['TP']+sub_m['TN']}/{len(grp)}) "
                f"@ Th>={sub_th:.4f} | TP={sub_m['TP']}, FN={sub_m['FN']}, FP={sub_m['FP']}, TN={sub_m['TN']}"
            )

    # 3. 輸出明細 CSV
    merged["pred_acc"] = (merged["Max_Score"] >= best_acc_th).astype(int)
    merged["correct_acc"] = (merged["pred_acc"] == merged["gt_label"])
    merged["pred_f1max"] = (merged["Max_Score"] >= best_f1_th).astype(int)
    merged["correct_f1max"] = (merged["pred_f1max"] == merged["gt_label"])

    merged = merged.sort_values(by="Max_Score", ascending=False)
    merged.drop(columns=["clean_key"]).to_csv(OUTPUT_DETAIL_CSV, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 68)
    print(f"💾 詳細對答案明細已存至：{OUTPUT_DETAIL_CSV}")


if __name__ == "__main__":
    main()