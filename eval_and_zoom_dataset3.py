#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_and_zoom_dataset3.py
對應簡報：
  - Page 8：Dataset 3（Chipping 1 + 25 = 26 張）檢出結果 / Score / Rank 計算 + 四合一局部放大視覺化
  - Page 4：底部右側「Chipping 細小瑕疵原圖 ＋ 局部放大」對照圖

使用方式：
  1. MuSc-V2 推論完後，一次算完 Page 8 排名並產生四合一局部放大圖（自動對準熱力圖最高點）：
     python3 eval_and_zoom_dataset3.py \
       --gt ./exp_dataset3_chipping/dataset3_gt.csv \
       --pred ./wafer_escape_results/inside_no_gt_muscv2_*dataset3*/<時間戳>/escape_ranking_report.csv \
       --orig_img /path/to/W649_chipping_wafer.tif \
       --amap_npy ./wafer_escape_results/.../amap_npy/<chipping_amap>.npy \
       --crop_size 512 \
       --out_dir ./fab_slide_figures

  2. 若想手動指定放大中心（例如對準真實 Chipping 崩角像素座標，或先產 Page 4 用的原圖＋放大圖）：
     python3 eval_and_zoom_dataset3.py \
       --orig_img /path/to/W649_chipping_wafer.tif \
       --cx 4200 --cy 1850 --crop_size 400 \
       --out_dir ./fab_slide_figures
"""

import os
import re
import argparse
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

DEFAULT_GT_CSV = "./exp_dataset3_chipping/dataset3_gt.csv"
DEFAULT_PRED_CSV = ""
DEFAULT_THR = 0.2690
DEFAULT_ORIG_IMG = ""
DEFAULT_AMAP_NPY = ""
DEFAULT_CROP_SIZE = 512
DEFAULT_OUT_DIR = "./fab_slide_figures"


def extract_stem_key(val):
    s = os.path.basename(str(val).strip())
    s = re.sub(r"^Rank\d+_Score[0-9.]+_Box\d+_", "", s)
    if "__" in s:
        s = s.split("__")[-1]
    return os.path.splitext(s)[0]


def load_wafer_rgb_uint8(img_path):
    """穩健讀取 8-bit 或 16-bit 產線 TIFF / PNG，轉為 8-bit RGB。"""
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        pil_img = Image.open(img_path)
        img = np.array(pil_img)

    if img.ndim == 2:
        arr = img.astype(np.float32)
        p_low, p_high = np.percentile(arr, [0.1, 99.9])
        if p_high > p_low:
            arr = np.clip((arr - p_low) / (p_high - p_low) * 255.0, 0, 255)
        else:
            arr = np.clip(arr, 0, 255)
        u8 = arr.astype(np.uint8)
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3:
        if img.dtype != np.uint8:
            arr = img.astype(np.float32)
            p_low, p_high = np.percentile(arr, [0.1, 99.9])
            if p_high > p_low:
                arr = np.clip((arr - p_low) / (p_high - p_low) * 255.0, 0, 255)
            img = arr.astype(np.uint8)
        if img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    raise ValueError(f"不支援的影像維度：{img.shape}")


def eval_dataset3_ranking(gt_path, pred_path, thr):
    gt = pd.read_csv(gt_path)
    pred = pd.read_csv(pred_path)

    gt_fcol = "filename" if "filename" in gt.columns else gt.columns[0]
    gt_lcol = "gt_label" if "gt_label" in gt.columns else "label"
    p_fcol = "Original_Filename" if "Original_Filename" in pred.columns else pred.columns[0]
    p_scol = "Max_Score" if "Max_Score" in pred.columns else "anomaly_score"

    gt["key"] = gt[gt_fcol].apply(extract_stem_key)
    pred["key"] = pred[p_fcol].apply(extract_stem_key)
    pred["score"] = pd.to_numeric(pred[p_scol], errors="coerce")

    pred_sorted = pred.sort_values(by="score", ascending=False).reset_index(drop=True)
    pred_sorted["Actual_Rank"] = pred_sorted.index + 1

    res = pd.merge(gt[gt[gt_lcol] == 1], pred_sorted, on="key", how="left")
    n_pool = len(pred_sorted)

    print("\n" + "=" * 78)
    print("【簡報 Page 8 直接填表數據 — Dataset 3 Chipping 結果】")
    print("=" * 78)
    for _, r in res.iterrows():
        if pd.isna(r["score"]):
            print(f"檔名：{r[gt_fcol]} | [警告] 未在報表中找到匹配分數！")
        else:
            detected = "檢出 (1 / 1)" if r["score"] >= thr else "未檢出 (0 / 1)"
            print(f"檔名           ：{r[gt_fcol]}")
            print(f"是否檢出       ：{detected}  (對照單一 Threshold = {thr:.4f})")
            print(f"Anomaly Score  ：{r['score']:.4f}")
            print(f"全池排名(Rank) ：Rank {int(r['Actual_Rank'])} / {n_pool}")
    print("\n[附錄參考] 26 張盲池分數前 5 名：")
    for _, r in pred_sorted.head(5).iterrows():
        is_chip = " <-- Chipping!" if r["key"] in set(gt[gt[gt_lcol] == 1]["key"]) else ""
        print(f"  Rank {int(r['Actual_Rank']):02d} | Score={r['score']:.4f} | {r[p_fcol]}{is_chip}")
    print("=" * 78 + "\n")


def compute_crop_box(H, W, cx, cy, crop_size):
    half = crop_size // 2
    x1 = max(0, min(W - crop_size, int(cx) - half))
    y1 = max(0, min(H - crop_size, int(cy) - half))
    x2 = min(W, x1 + crop_size)
    y2 = min(H, y1 + crop_size)
    return x1, y1, x2, y2


def make_zoom_figures(orig_img_path, amap_npy_path, cx, cy, crop_size, thr, out_dir):
    rgb = load_wafer_rgb_uint8(orig_img_path)
    H, W = rgb.shape[:2]

    amap = None
    if amap_npy_path and os.path.exists(amap_npy_path):
        amap = np.load(amap_npy_path).astype(np.float32)
        if amap.shape[:2] != (H, W):
            amap = cv2.resize(amap, (W, H), interpolation=cv2.INTER_LINEAR)

    # 決定放大中心：優先使用手動 --cx --cy，否則自動抓熱力圖峰值
    if cx is not None and cy is not None:
        center_x, center_y = int(cx), int(cy)
        center_src = f"Manual ({center_x}, {center_y})"
    elif amap is not None:
        py, px = np.unravel_index(np.argmax(amap), amap.shape)
        center_x, center_y = int(px), int(py)
        center_src = f"Heatmap Peak ({center_x}, {center_y}), Max={amap[py, px]:.4f}"
    else:
        center_x, center_y = W // 2, H // 2
        center_src = f"Image Center ({center_x}, {center_y}) [建議傳入 --cx --cy 或 --amap_npy]"

    print(f"[放大裁切資訊] 原圖尺寸={W}x{H} | 裁切中心={center_src} | 視窗={crop_size}x{crop_size}")
    x1, y1, x2, y2 = compute_crop_box(H, W, center_x, center_y, crop_size)
    crop_rgb = rgb[y1:y2, x1:x2]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

    # 1. 輸出 Page 4 專用：原圖標示位置 ＋ 局部放大原圖
    fig4, axes4 = plt.subplots(1, 2, figsize=(7.6, 3.8), dpi=300)
    fig4.patch.set_facecolor("white")
    axes4[0].imshow(rgb)
    rect4 = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.2, edgecolor="#EF4444", facecolor="none")
    axes4[0].add_patch(rect4)
    axes4[0].set_title("Full Wafer (Zoom Area Marked)", fontsize=10.5, fontweight="bold", color="#142A4A")
    axes4[0].axis("off")

    axes4[1].imshow(crop_rgb)
    axes4[1].set_title(f"Chipping Zoom-in ({crop_size}x{crop_size} px)", fontsize=10.5, fontweight="bold", color="#142A4A")
    axes4[1].axis("off")

    out_p4 = os.path.join(out_dir, "fig_page4_chipping_sample.png")
    plt.tight_layout()
    plt.savefig(out_p4, dpi=300, bbox_inches="tight")
    plt.close(fig4)
    print(f"[已輸出] Page 4 Chipping 原圖＋局部放大圖：{out_p4}")

    # 2. 若有 .npy 熱力圖，輸出 Page 8 專用四合一局部放大定位圖
    if amap is not None:
        crop_amap = amap[y1:y2, x1:x2]
        vmin = float(np.percentile(amap, 5))
        vmax = max(float(amap.max()), thr * 1.1, vmin + 1e-6)
        norm_amap = np.clip((crop_amap - vmin) / (vmax - vmin), 0.0, 1.0)
        heat_bgr = cv2.applyColorMap((norm_amap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(crop_rgb, 0.58, heat_rgb, 0.42, 0)

        # 在放大區域內找高於門檻（或局部前 98%）的紅框
        bbox_vis = crop_rgb.copy()
        bin_mask = (crop_amap >= thr).astype(np.uint8)
        if bin_mask.sum() == 0:
            local_thr = max(float(crop_amap.max()) * 0.75, 1e-6)
            bin_mask = (crop_amap >= local_thr).astype(np.uint8)
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            pad = 6
            cv2.rectangle(
                bbox_vis,
                (max(0, bx - pad), max(0, by - pad)),
                (min(crop_rgb.shape[1] - 1, bx + bw + pad), min(crop_rgb.shape[0] - 1, by + bh + pad)),
                (239, 68, 68), 3
            )

        fig8, axes8 = plt.subplots(1, 4, figsize=(13.2, 3.6), dpi=300)
        fig8.patch.set_facecolor("white")

        axes8[0].imshow(rgb)
        axes8[0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.2, edgecolor="#EF4444", facecolor="none"))
        axes8[0].set_title("1. Full Wafer", fontsize=10.5, fontweight="bold", color="#142A4A")

        axes8[1].imshow(crop_rgb)
        axes8[1].set_title(f"2. Zoom-in Original\n({crop_size}x{crop_size} px)", fontsize=10.5, fontweight="bold", color="#142A4A")

        axes8[2].imshow(overlay)
        axes8[2].set_title(f"3. Heatmap Overlay\n(Peak={crop_amap.max():.4f})", fontsize=10.5, fontweight="bold", color="#142A4A")

        axes8[3].imshow(bbox_vis)
        axes8[3].set_title("4. BBox Localization", fontsize=10.5, fontweight="bold", color="#142A4A")

        for ax in axes8:
            ax.axis("off")

        out_p8 = os.path.join(out_dir, "fig_page8_d3_chipping_zoom.png")
        plt.tight_layout()
        plt.savefig(out_p8, dpi=300, bbox_inches="tight")
        plt.close(fig8)
        print(f"[已輸出] Page 8 Chipping 四合一局部放大定位圖：{out_p8}")


def main():
    parser = argparse.ArgumentParser(description="Dataset 3 Chipping 排名計算與局部放大視覺化（Page 4 & Page 8）")
    parser.add_argument("--gt", type=str, default=DEFAULT_GT_CSV, help="dataset3_gt.csv 路徑")
    parser.add_argument("--pred", type=str, default=DEFAULT_PRED_CSV, help="MuSc-V2 escape_ranking_report.csv 路徑")
    parser.add_argument("--thr", type=float, default=DEFAULT_THR, help="單一門檻（預設 0.2690）")
    parser.add_argument("--orig_img", type=str, default=DEFAULT_ORIG_IMG, help="W649 Chipping 原始晶圓圖路徑")
    parser.add_argument("--amap_npy", type=str, default=DEFAULT_AMAP_NPY, help="Chipping 熱力圖 .npy 路徑（選填）")
    parser.add_argument("--cx", type=int, default=None, help="手動指定放大中心 X 像素（選填）")
    parser.add_argument("--cy", type=int, default=None, help="手動指定放大中心 Y 像素（選填）")
    parser.add_argument("--crop_size", type=int, default=DEFAULT_CROP_SIZE, help="放大裁切寬高像素（預設 512）")
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR, help="輸出圖片資料夾")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.gt and args.pred and os.path.exists(args.gt) and os.path.exists(args.pred):
        eval_dataset3_ranking(args.gt, args.pred, args.thr)
    else:
        print("[提示] 未提供完整的 --gt / --pred，略過排名計算，直接執行視覺化。")

    if args.orig_img and os.path.exists(args.orig_img):
        make_zoom_figures(args.orig_img, args.amap_npy, args.cx, args.cy, args.crop_size, args.thr, args.out_dir)
    else:
        print("[提示] 未提供有效 --orig_img，略過局部放大圖生成。")


if __name__ == "__main__":
    main()
