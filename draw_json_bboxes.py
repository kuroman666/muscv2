#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
draw_json_bboxes.py
支援前綴配對：例如 xxx_OriginalCrop.jpg <-> xxx_.tiff_1796189115514.json
自動讀取 JSON 座標並在圖片上畫框，輸出中心點 (cx, cy) 與彙整 CSV。
"""

import os
import re
import json
import csv
import glob
import argparse
import numpy as np
import cv2


def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def to_float(val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def get_prefix(img_filename):
    """從檔名取出共用前綴 xxx（例如 xxx_OriginalCrop.jpg -> xxx）。"""
    stem = os.path.splitext(img_filename)[0]
    # 移除常見圖片後綴（不分大小寫）
    prefix = re.sub(r"_OriginalCrop$", "", stem, flags=re.IGNORECASE)
    return prefix


def find_matching_json(img_path):
    """依優先順序在同資料夾尋找對應的 .json 檔。"""
    folder = os.path.dirname(img_path)
    fname = os.path.basename(img_path)
    stem = os.path.splitext(fname)[0]
    prefix = get_prefix(fname)

    # 1. 最精準：xxx_.tiff_*.json
    esc_prefix = glob.escape(prefix)
    candidates = sorted(glob.glob(os.path.join(folder, f"{esc_prefix}_.tiff_*.json")))
    if candidates:
        return candidates[-1], prefix

    # 2. 完全同名：xxx_OriginalCrop.json 或 xxx.json
    for s in (stem, prefix):
        p = os.path.join(folder, f"{s}.json")
        if os.path.isfile(p):
            return p, prefix

    # 3. 退回：xxx_*.json 或 xxx.*.json（避免 xxx 配對到 xxx2_...）
    for pat in (f"{esc_prefix}_*.json", f"{esc_prefix}.*.json"):
        candidates = sorted(glob.glob(os.path.join(folder, pat)))
        if candidates:
            return candidates[-1], prefix

    return None, prefix


def parse_box_from_dict(d):
    """嘗試從單一 dict 解析出 (x1, y1, x2, y2, label, polygon_or_none)。"""
    lm = {str(k).lower(): v for k, v in d.items()}
    label = (
        lm.get("label")
        or lm.get("class")
        or lm.get("class_name")
        or lm.get("category")
        or lm.get("name")
        or lm.get("defect_type")
        or lm.get("type")
        or "defect"
    )
    label = str(label)

    # 1. points (LabelMe / 多邊形 / 兩點矩形)
    for pk in ("points", "polygon", "pts", "coordinates", "contour"):
        if pk in lm and isinstance(lm[pk], list) and len(lm[pk]) >= 2:
            pts = []
            for p in lm[pk]:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    x, y = to_float(p[0]), to_float(p[1])
                    if x is not None and y is not None:
                        pts.append((x, y))
                elif isinstance(p, dict):
                    pl = {str(k).lower(): v for k, v in p.items()}
                    x, y = to_float(pl.get("x")), to_float(pl.get("y"))
                    if x is not None and y is not None:
                        pts.append((x, y))
            if len(pts) >= 2:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                poly = pts if len(pts) >= 3 else None
                return (min(xs), min(ys), max(xs), max(ys), label, poly)

    # 2. x1, y1, x2, y2 / xmin, ymin, xmax, ymax / left, top, right, bottom
    key_pairs = [
        ("x1", "y1", "x2", "y2"),
        ("xmin", "ymin", "xmax", "ymax"),
        ("x_min", "y_min", "x_max", "y_max"),
        ("left", "top", "right", "bottom"),
        ("start_x", "start_y", "end_x", "end_y"),
    ]
    for k1, k2, k3, k4 in key_pairs:
        if all(k in lm for k in (k1, k2, k3, k4)):
            v = [to_float(lm[k]) for k in (k1, k2, k3, k4)]
            if all(x is not None for x in v):
                return (min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3]), label, None)

    # 3. x, y, w, h
    wh_pairs = [
        ("x", "y", "w", "h"),
        ("x", "y", "width", "height"),
        ("x1", "y1", "w", "h"),
        ("left", "top", "width", "height"),
        ("bbox_x", "bbox_y", "bbox_w", "bbox_h"),
    ]
    for k1, k2, k3, k4 in wh_pairs:
        if all(k in lm for k in (k1, k2, k3, k4)):
            v = [to_float(lm[k]) for k in (k1, k2, k3, k4)]
            if all(x is not None for x in v):
                return (v[0], v[1], v[0] + v[2], v[1] + v[3], label, None)

    # 4. cx, cy, w, h
    c_pairs = [
        ("cx", "cy", "w", "h"),
        ("center_x", "center_y", "width", "height"),
        ("xc", "yc", "w", "h"),
    ]
    for k1, k2, k3, k4 in c_pairs:
        if all(k in lm for k in (k1, k2, k3, k4)):
            v = [to_float(lm[k]) for k in (k1, k2, k3, k4)]
            if all(x is not None for x in v):
                return (v[0] - v[2] / 2, v[1] - v[3] / 2, v[0] + v[2] / 2, v[1] + v[3] / 2, label, None)

    # 5. bbox / box: [a, b, c, d]
    for bk in ("bbox", "box", "bounding_box", "rect", "roi"):
        if bk in lm and isinstance(lm[bk], (list, tuple)) and len(lm[bk]) == 4:
            v = [to_float(x) for x in lm[bk]]
            if all(x is not None for x in v):
                return (v[0], v[1], v[2], v[3], label, "ARRAY_4")

    return None


def extract_boxes(obj, bbox_format="xywh", results=None):
    """遞迴掃描整個 JSON，找出所有疑似 bounding box 的結構。"""
    if results is None:
        results = []

    if isinstance(obj, dict):
        parsed = parse_box_from_dict(obj)
        if parsed is not None:
            x1, y1, x2, y2, label, extra = parsed
            if extra == "ARRAY_4":
                if bbox_format == "xywh":
                    x2 = x1 + x2
                    y2 = y1 + y2
                else:
                    x1, x2 = min(x1, x2), max(x1, x2)
                    y1, y2 = min(y1, y2), max(y1, y2)
                extra = None
            results.append((x1, y1, x2, y2, label, extra))
            return results

        for v in obj.values():
            if isinstance(v, (dict, list)):
                extract_boxes(v, bbox_format, results)

    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                extract_boxes(item, bbox_format, results)

    return results


def main():
    parser = argparse.ArgumentParser(description="依前綴配對 JSON 座標並在圖片上畫框")
    parser.add_argument("--input_dir", type=str, required=True, help="輸入資料夾路徑")
    parser.add_argument("--output_dir", type=str, required=True, help="輸出資料夾路徑")
    parser.add_argument("--bbox_format", type=str, default="xywh", choices=["xywh", "xyxy"],
                        help="JSON 內 bbox 為 4 數字陣列時的格式，預設 xywh；若畫歪請改 xyxy")
    parser.add_argument("--save_crop", action="store_true", help="是否同時輸出每個框的局部放大裁切圖")
    parser.add_argument("--crop_size", type=int, default=512, help="局部放大裁切尺寸（預設 512）")
    parser.add_argument("--recursive", action="store_true", help="是否遞迴搜尋子資料夾")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    img_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

    img_files = []
    if args.recursive:
        for root, _, files in os.walk(args.input_dir):
            for f in sorted(files):
                if f.lower().endswith(img_exts) and not f.startswith("."):
                    img_files.append(os.path.join(root, f))
    else:
        for f in sorted(os.listdir(args.input_dir)):
            full_p = os.path.join(args.input_dir, f)
            if os.path.isfile(full_p) and f.lower().endswith(img_exts) and not f.startswith("."):
                img_files.append(full_p)

    if not img_files:
        print(f"[警告] 在 {args.input_dir} 找不到任何圖片。")
        return

    summary_rows = []
    processed = 0

    for img_path in img_files:
        fname = os.path.basename(img_path)
        json_path, prefix = find_matching_json(img_path)
        if not json_path:
            print(f"[跳過] 找不到對應 JSON：{fname}（前綴：{prefix}）")
            continue

        img = imread_unicode(img_path)
        if img is None:
            print(f"[錯誤] 無法讀取圖片：{img_path}")
            continue

        h, w = img.shape[:2]
        with open(json_path, "r", encoding="utf-8", errors="ignore") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                print(f"[錯誤] JSON 解析失敗：{os.path.basename(json_path)} ({e})")
                continue

        boxes = extract_boxes(data, bbox_format=args.bbox_format)
        if not boxes:
            print(f"[警告] 無法從 {os.path.basename(json_path)} 自動辨識座標！")
            if isinstance(data, dict):
                print(f"       頂層欄位：{list(data.keys())}")
            preview = json.dumps(data, ensure_ascii=False)[:300]
            print(f"       內容預覽：{preview}...")
            continue

        vis = img.copy()
        thickness = max(2, int(min(h, w) / 450))
        font_scale = max(0.7, min(h, w) / 2200.0)

        print(f"\n[處理] {fname} ({w}x{h}) <-> {os.path.basename(json_path)} | 找到 {len(boxes)} 個框")

        for idx, (x1, y1, x2, y2, label, poly) in enumerate(boxes, start=1):
            # 若座標全部 <= 1.0，視為正規化座標
            if 0.0 <= x1 <= 1.0 and 0.0 <= y1 <= 1.0 and 0.0 <= x2 <= 1.0 and 0.0 <= y2 <= 1.0 and (x2 > 0 or y2 > 0):
                x1, x2 = x1 * w, x2 * w
                y1, y2 = y1 * h, y2 * h
                if poly:
                    poly = [(px * w, py * h) for px, py in poly]

            if x2 > w or y2 > h or x1 < 0 or y1 < 0:
                print(f"  [注意] Box #{idx} 原始座標 ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}) 超出圖片尺寸 {w}x{h}，JSON 可能是原始大圖座標！")

            ix1 = max(0, min(w - 1, int(round(x1))))
            iy1 = max(0, min(h - 1, int(round(y1))))
            ix2 = max(0, min(w - 1, int(round(x2))))
            iy2 = max(0, min(h - 1, int(round(y2))))
            bw = max(1, ix2 - ix1)
            bh = max(1, iy2 - iy1)
            cx = int(round((ix1 + ix2) / 2.0))
            cy = int(round((iy1 + iy2) / 2.0))

            # 紅框
            cv2.rectangle(vis, (ix1, iy1), (ix2, iy2), (0, 0, 255), thickness)

            # 多邊形（綠框）
            if poly and len(poly) >= 3:
                pts_arr = np.array([[int(round(px)), int(round(py))] for px, py in poly], dtype=np.int32)
                cv2.polylines(vis, [pts_arr], isClosed=True, color=(0, 255, 0), thickness=max(1, thickness // 2))

            # 框太小時加畫外圍黃色定位框
            if max(bw, bh) < min(h, w) * 0.03:
                pad = max(80, int(min(h, w) * 0.025))
                cv2.rectangle(
                    vis,
                    (max(0, cx - pad), max(0, cy - pad)),
                    (min(w - 1, cx + pad), min(h - 1, cy + pad)),
                    (0, 255, 255),
                    max(2, thickness),
                )

            text = f"#{idx} {label} ({cx},{cy})"
            ty = iy1 - 12 if iy1 > 45 else min(h - 10, iy2 + int(35 * font_scale))
            tx = max(5, min(max(5, w - 300), ix1))
            cv2.putText(vis, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), max(2, thickness // 2), cv2.LINE_AA)

            print(f"  Box #{idx} [{label}]: ({ix1}, {iy1}) ~ ({ix2}, {iy2}), size={bw}x{bh} | 直接複製 -> --cx {cx} --cy {cy}")

            summary_rows.append({
                "prefix": prefix,
                "image": fname,
                "json": os.path.basename(json_path),
                "box_id": idx,
                "label": label,
                "x1": ix1,
                "y1": iy1,
                "x2": ix2,
                "y2": iy2,
                "width": bw,
                "height": bh,
                "cx": cx,
                "cy": cy,
            })

            if args.save_crop:
                half = args.crop_size // 2
                cx1 = max(0, min(w - args.crop_size, cx - half))
                cy1 = max(0, min(h - args.crop_size, cy - half))
                cx2 = min(w, cx1 + args.crop_size)
                cy2 = min(h, cy1 + args.crop_size)
                crop = img[cy1:cy2, cx1:cx2].copy()
                cv2.rectangle(crop, (ix1 - cx1, iy1 - cy1), (ix2 - cx1, iy2 - cy1), (0, 0, 255), 2)
                crop_path = os.path.join(args.output_dir, f"{prefix}_box{idx}_crop{args.crop_size}.jpg")
                imwrite_unicode(crop_path, crop)

        out_img_path = os.path.join(args.output_dir, f"{prefix}_bbox.jpg")
        imwrite_unicode(out_img_path, vis)
        processed += 1

    if summary_rows:
        csv_path = os.path.join(args.output_dir, "bbox_summary.csv")
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\n[完成] 共處理 {processed} 張圖片，彙整表已存至：{csv_path}")
    else:
        print("\n[結束] 未產出任何畫框結果。")


if __name__ == "__main__":
    main()