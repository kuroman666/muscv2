========================================================================
1223 DA Wafer 月會簡報 — 進廠評估與視覺化程式碼速查手冊
========================================================================
將這 3 支 Python 腳本直接放進 MuSc-V2 專案根目錄下，在 conda activate muscv2
環境中執行即可（全部皆為離線、無螢幕 matplotlib Agg 模式，圖表為全英文標籤，
保證不會在 Linux Docker 容器內變成中文亂碼方框）。

------------------------------------------------------------------------
1. Page 5（ROC 曲線疊圖）& Page 6（Dataset 1 分數分佈圖）
------------------------------------------------------------------------
python3 plot_dataset1_eval.py \
  --gt ./exp_1_to_1/dataset1_gt.csv \
  --musc_csv ./wafer_escape_results/inside_no_gt_muscv2_<D1_TAG>/<時間戳>/escape_ranking_report.csv \
  --foundad_csv <FoundAD_D1分數CSV路徑_若暫無可先不填這行> \
  --out_dir ./fab_slide_figures

產出：
  - fab_slide_figures/fig_page5_d1_roc_compare.png  --> 貼 Page 5
  - fab_slide_figures/fig_page6_d1_score_dist.png   --> 貼 Page 6

------------------------------------------------------------------------
2. Page 7（Dataset 2 老師指定四欄數據 ＋ 複檢比例 vs Recall 曲線）
------------------------------------------------------------------------
python3 eval_and_plot_dataset2.py \
  --gt ./exp_dataset2_25_to_1/dataset2_gt.csv \
  --musc_csv ./wafer_escape_results/inside_no_gt_muscv2_<D2_TAG>/<時間戳>/escape_ranking_report.csv \
  --foundad_csv <FoundAD_D2_4705張分數CSV路徑_若暫無可先不填這行> \
  --out_dir ./fab_slide_figures

產出：
  - 終端機直接印出 Page 7 表格 4 欄數據（同步存成 dataset2_slide7_summary.csv）
  - fab_slide_figures/dataset2_musc_top5_caught_defects.csv --> 前 5% 抓漏成功清單（方便去 anomaly_images/ 挑三合一案例圖）
  - fab_slide_figures/fig_page7_d2_recall_curve_full.png    --> 0%–100% 完整曲線
  - fab_slide_figures/fig_page7_d2_recall_curve_zoom30.png  --> 0%–30% 局部放大版（貼 Page 7 較清晰）

------------------------------------------------------------------------
3. Page 4 & Page 8（Dataset 3 Chipping 檢出排名 ＋ 局部放大定位圖）
------------------------------------------------------------------------
python3 eval_and_zoom_dataset3.py \
  --gt ./exp_dataset3_chipping/dataset3_gt.csv \
  --pred ./wafer_escape_results/inside_no_gt_muscv2_<D3_TAG>/<時間戳>/escape_ranking_report.csv \
  --orig_img <W649_Chipping原圖路徑> \
  --amap_npy ./wafer_escape_results/inside_no_gt_muscv2_<D3_TAG>/<時間戳>/amap_npy/<Chipping檔名>.npy \
  --crop_size 512 \
  --out_dir ./fab_slide_figures

（註：若熱力圖最高點不是真實 Chipping 位置，可加上 --cx <X像素> --cy <Y像素> 手動對準真實崩角）

產出：
  - 終端機直接印出 Page 8 表格數值（是否檢出、Score、Rank / 26）
  - fab_slide_figures/fig_page4_chipping_sample.png  --> 貼 Page 4 右下預留區
  - fab_slide_figures/fig_page8_d3_chipping_zoom.png --> 貼 Page 8 四合一局部放大圖
