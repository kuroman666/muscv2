#!/usr/bin/env bash
set -o pipefail

# ======================== [請填寫路徑] ========================
# 請填入與當初跑 Baseline / test_mask 完全相同的路徑（自動共用切塊快取與遮罩）
W639_DIR="/請填入/W639圖片資料夾"
W646_DIR="/請填入/W646圖片資料夾"
W642_DIR="/請填入/W642圖片資料夾"

RUN_SCRIPT="./run_inside_muscv2.sh"
OUT_ROOT="./ablation_results_full"

# 若 df -h 剩餘空間 < 500GB，請改為 1（每批跑完 4 組後清除切塊暫存，不會刪原圖）
CLEAN_TILE_CACHE=0
TILE_CACHE_ROOT="./datasets"
# ==============================================================

mkdir -p "${OUT_ROOT}"
MANIFEST="${OUT_ROOT}/ablation_manifest.csv"
if [ ! -f "${MANIFEST}" ]; then
    echo "batch,config,max_peer_tiles,layers,wall_sec,run_dir,report_csv,log_txt" > "${MANIFEST}"
fi

# 由小到大排程：W639 (723) -> W646 (1647) -> W642 (2550)
BATCH_LIST=(
    "W639|${W639_DIR}"
    "W646|${W646_DIR}"
    "W642|${W642_DIR}"
)

# 格式: config名稱|MAX_PEER_TILES|FEATURE_LAYERS(逗號分隔，留空為預設4層)|顯示標籤
CONFIG_LIST=(
    "peer150_L4|150||4L_5_11_17_23"
    "peer100_L4|100||4L_5_11_17_23"
    "peer50_L4|50||4L_5_11_17_23"
    "peer150_L3|150|5,11,23|3L_5_11_23"
)

TMP_SCRIPT="./_tmp_run_speed_full.sh"

for B_ITEM in "${BATCH_LIST[@]}"; do
    IFS='|' read -r BATCH_NAME BATCH_DIR <<< "${B_ITEM}"

    if [ ! -d "${BATCH_DIR}" ]; then
        echo "[警告] 找不到批次資料夾，跳過: ${BATCH_NAME} -> ${BATCH_DIR}"
        continue
    fi

    for C_ITEM in "${CONFIG_LIST[@]}"; do
        IFS='|' read -r CFG_NAME PEER_VAL LAYER_VAL LAYER_TAG <<< "${C_ITEM}"
        RUN_TAG="${BATCH_NAME}__${CFG_NAME}"
        CONSOLE_LOG="${OUT_ROOT}/${RUN_TAG}.log"

        echo "============================================================"
        echo "[$(date '+%F %T')] [FULL] 開始: ${RUN_TAG} (peer=${PEER_VAL}, layers=${LAYER_TAG})"
        echo "============================================================"

        cp "${RUN_SCRIPT}" "${TMP_SCRIPT}"
        sed -i -E "s|^([[:space:]]*MAX_PEER_TILES=).*|\1${PEER_VAL}|" "${TMP_SCRIPT}"
        sed -i -E "s|^([[:space:]]*FEATURE_LAYERS=).*|\1\"${LAYER_VAL}\"|" "${TMP_SCRIPT}"
        chmod +x "${TMP_SCRIPT}"

        T_START=$(date +%s)
        bash "${TMP_SCRIPT}" "${BATCH_DIR}" --top_pct 5 > "${CONSOLE_LOG}" 2>&1
        EXIT_CODE=${PIPESTATUS[0]}
        T_END=$(date +%s)
        WALL_SEC=$((T_END - T_START))

        if [ ${EXIT_CODE} -ne 0 ]; then
            echo "[錯誤] ${RUN_TAG} 執行失敗 (exit=${EXIT_CODE})，請看 ${CONSOLE_LOG}"
            echo "${BATCH_NAME},${CFG_NAME},${PEER_VAL},${LAYER_TAG},${WALL_SEC},FAILED,FAILED,${CONSOLE_LOG}" >> "${MANIFEST}"
            continue
        fi

        LATEST_CSV=$(sed -n 's/.*最新排名報表位置[[:space:]]*:[[:space:]]*//p' "${CONSOLE_LOG}" | tail -n 1 | tr -d '\r')
        if [ -z "${LATEST_CSV}" ]; then
            LATEST_CSV=$(ls -t ./wafer_escape_results/inside_no_gt_muscv2_*/*/escape_ranking_report.csv 2>/dev/null | head -n 1)
        fi
        RUN_DIR=$(dirname "${LATEST_CSV}")
        INNER_LOG="${RUN_DIR}/log.txt"
        echo "${BATCH_NAME},${CFG_NAME},${PEER_VAL},${LAYER_TAG},${WALL_SEC},${RUN_DIR},${LATEST_CSV},${INNER_LOG}" >> "${MANIFEST}"
        echo "[完成] ${RUN_TAG} | 耗時 ${WALL_SEC}s | 目錄: ${RUN_DIR}"
    done

    if [ "${CLEAN_TILE_CACHE}" -eq 1 ] && [ -d "${TILE_CACHE_ROOT}" ]; then
        echo "[空間清理] 清除 ${BATCH_NAME} 切塊快取..."
        find "${TILE_CACHE_ROOT}" -maxdepth 1 -type d -iname "fab_inside_muscv2_*${BATCH_NAME}*_tiled_pool" -exec rm -rf {} +
        find "${TILE_CACHE_ROOT}" -maxdepth 1 -type f -iname "fab_inside_muscv2_*${BATCH_NAME}*_cached_tile_manifest.json" -delete
        df -h .
    fi
done

rm -f "${TMP_SCRIPT}"
echo "============================================================"
echo "[$(date '+%F %T')] [FULL] 所有速度消融排程結束！清單: ${MANIFEST}"
echo "============================================================"