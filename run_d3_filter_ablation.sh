#!/usr/bin/env bash
set -o pipefail

# ======================== [請填寫路徑] ========================
D3_IMG_DIR="./exp_dataset3_chipping/images"
RUN_SCRIPT="./run_inside_muscv2.sh"
OUT_ROOT="./ablation_results"
# ==============================================================

mkdir -p "${OUT_ROOT}"
MANIFEST="${OUT_ROOT}/d3_filter_manifest.csv"
if [ ! -f "${MANIFEST}" ]; then
    echo "config,speckle_filter_ratio,raw_mode,wall_sec,run_dir,report_csv" > "${MANIFEST}"
fi

# 格式: config名稱|SPECKLE_FILTER_RATIO|RAW_SCORE_MODE
D3_CONFIGS=(
    "d3_speckle_0|0|"
    "d3_speckle_0.003|0.003|"
    "d3_raw_unfiltered|0|--raw_score_mode"
)

TMP_SCRIPT="./_tmp_run_d3.sh"

for ITEM in "${D3_CONFIGS[@]}"; do
    IFS='|' read -r CFG RATIO RAW_FLAG <<< "${ITEM}"
    CONSOLE_LOG="${OUT_ROOT}/${CFG}.log"

    echo "============================================================"
    echo "[$(date '+%F %T')] 開始執行 Dataset 3 濾波消融: ${CFG}"
    echo "============================================================"

    cp "${RUN_SCRIPT}" "${TMP_SCRIPT}"
    sed -i -E "s|^([[:space:]]*SPECKLE_FILTER_RATIO=).*|\1${RATIO}|" "${TMP_SCRIPT}"
    sed -i -E "s|^([[:space:]]*RAW_SCORE_MODE=).*|\1\"${RAW_FLAG}\"|" "${TMP_SCRIPT}"
    chmod +x "${TMP_SCRIPT}"

    T_START=$(date +%s)
    bash "${TMP_SCRIPT}" "${D3_IMG_DIR}" --all 2>&1 | tee "${CONSOLE_LOG}"
    EXIT_CODE=${PIPESTATUS[0]}
    T_END=$(date +%s)
    WALL_SEC=$((T_END - T_START))

    if [ ${EXIT_CODE} -ne 0 ]; then
        echo "[錯誤] ${CFG} 執行失敗 (exit=${EXIT_CODE})，繼續下一組。"
        echo "${CFG},${RATIO},${RAW_FLAG:-off},${WALL_SEC},FAILED,FAILED" >> "${MANIFEST}"
        continue
    fi

    LATEST_CSV=$(sed -n 's/.*最新排名報表位置[[:space:]]*:[[:space:]]*//p' "${CONSOLE_LOG}" | tail -n 1 | tr -d '\r')
    if [ -z "${LATEST_CSV}" ]; then
        LATEST_CSV=$(ls -t ./wafer_escape_results/inside_no_gt_muscv2_*/*/escape_ranking_report.csv 2>/dev/null | head -n 1)
    fi
    RUN_DIR=$(dirname "${LATEST_CSV}")
    echo "${CFG},${RATIO},${RAW_FLAG:-off},${WALL_SEC},${RUN_DIR},${LATEST_CSV}" >> "${MANIFEST}"
    echo "[完成] ${CFG} | 耗時 ${WALL_SEC}s | 報表: ${LATEST_CSV}"
done

rm -f "${TMP_SCRIPT}"
echo "============================================================"
echo "Dataset 3 濾波消融全部完成！清單已寫入: ${MANIFEST}"
echo "============================================================"