#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
patch_h100.py
使用 AST 精準定位並升級 1_infer_muscv2_no_gt.py 中的
_run_msm_for_single_layer 與 run_muscv2_zero_shot_inference，
使其完全發揮 H100 80GB VRAM 效能（執行前會自動備份原檔）。
"""

import ast
import os
import shutil
import sys

TARGET_FILE = "1_infer_muscv2_no_gt.py"
BACKUP_FILE = "1_infer_muscv2_no_gt.py.bak_before_h100"

NEW_RUN_MSM_CODE = '''def _run_msm_for_single_layer(
    layer_raw_buf: torch.Tensor,
    l_idx: int,
    layer_step: int,
    r_list: List[int],
    total_tiles: int,
    num_patches: int,
    embed_dim: int,
    grid_hw: int,
    parent_ids_tensor: torch.Tensor,
    mutual_ratio: float,
    max_peer_tiles: int,
    num_layers_to_run: int,
    msm_chunk_size: int,
    device: torch.device,
    patch_scores_accum: torch.Tensor,
    t_total_infer_start: float,
) -> None:
    """針對單一層特徵：先執行原論文 SNAMD (L2正規化 + 多尺度 SWPooling 融合壓縮)，再執行單次 MSM 互評 (H100 80GB 動態 VRAM 優化版)。"""
    free_vram, total_vram = (0, 0)
    if device.type == "cuda":
        free_vram, total_vram = torch.cuda.mem_get_info(device)
        need_bank_bytes = total_tiles * num_patches * embed_dim * 2
        # 預留 14 GiB 給 einsum 中間張量 (32x64x1369x1369 fp16 ≈ 7.7 GiB) 與 PyTorch workspace
        bank_dev = device if (need_bank_bytes + 14 * (1024 ** 3)) < free_vram else torch.device("cpu")
    else:
        bank_dev = torch.device("cpu")

    bank_host = torch.empty((total_tiles, num_patches, embed_dim), dtype=torch.float16, device=bank_dev)

    is_big_gpu = (device.type == "cuda") and (total_vram >= 40 * (1024 ** 3))
    if any(r > 1 for r in r_list):
        prep_bs = 32 if is_big_gpu else 16
    else:
        prep_bs = 256 if is_big_gpu else 128

    raw_on_gpu = (layer_raw_buf.device == device)
    for b_s in range(0, total_tiles, prep_bs):
        b_e = min(total_tiles, b_s + prep_bs)
        raw_slice = layer_raw_buf[b_s:b_e] if raw_on_gpu else layer_raw_buf[b_s:b_e].to(device, non_blocking=True)
        raw_norm = F.normalize(raw_slice.float(), dim=-1)
        sub_2d = raw_norm.transpose(1, 2).reshape(b_e - b_s, embed_dim, grid_hw, grid_hw)
        fused = torch.zeros_like(raw_norm)
        for r in r_list:
            if r == 1:
                fused += raw_norm
            else:
                fused += _swpooling_2d(sub_2d, r=r)
        fused /= float(len(r_list))
        normed = F.normalize(fused, dim=-1).half()
        bank_host[b_s:b_e].copy_(normed)
        del raw_slice, raw_norm, sub_2d, fused, normed

    # 整層分數先留在 GPU 累積，算完一次搬回 CPU，避免迴圈內頻繁 GPU->CPU 同步
    layer_scores_accum = torch.zeros((total_tiles, num_patches), dtype=torch.float32, device=device)
    parent_ids_dev = parent_ids_tensor.to(device) if device.type == "cuda" else parent_ids_tensor
    bank_on_gpu = (bank_dev == device)
    peer_step = 64 if device.type == "cuda" else 32

    for q_start in range(0, total_tiles, msm_chunk_size):
        q_end = min(total_tiles, q_start + msm_chunk_size)
        q_feat = bank_host[q_start:q_end] if bank_on_gpu else bank_host[q_start:q_end].to(device, non_blocking=True)
        b_q = q_end - q_start
        q_parents = parent_ids_dev[q_start:q_end].unsqueeze(1)
        valid_peer_mask = (parent_ids_dev.unsqueeze(0) != q_parents)
        if not torch.any(valid_peer_mask):
            self_indices = torch.arange(q_start, q_end, device=device).unsqueeze(1)
            valid_peer_mask = (torch.arange(total_tiles, device=device).unsqueeze(0) != self_indices)

        if max_peer_tiles > 0 and total_tiles > max_peer_tiles:
            peer_indices_dev = torch.randperm(total_tiles, device=device)[:max_peer_tiles]
            if bank_on_gpu:
                sub_bank = bank_host[peer_indices_dev]
            else:
                sub_bank = bank_host[peer_indices_dev.cpu()].to(device, non_blocking=True)
            sub_mask = valid_peer_mask[:, peer_indices_dev]
        else:
            sub_bank = bank_host if bank_on_gpu else bank_host.to(device)
            sub_mask = valid_peer_mask

        num_sub_peers = sub_bank.shape[0]
        min_dist_chunks = []
        for p_s in range(0, num_sub_peers, peer_step):
            p_e = min(num_sub_peers, p_s + peer_step)
            # 直接用 qic,mjc->qmij，省去 .transpose(1, 2).contiguous() 的整塊記憶體複製
            sim_chunk = torch.einsum("qic,mjc->qmij", q_feat, sub_bank[p_s:p_e])
            min_dist_chunks.append((1.0 - sim_chunk.max(dim=-1).values).float())
            del sim_chunk

        min_dist_per_peer = torch.cat(min_dist_chunks, dim=1)
        del min_dist_chunks, sub_bank

        invalid_mask_3d = (~sub_mask).unsqueeze(-1).expand_as(min_dist_per_peer)
        min_dist_per_peer = min_dist_per_peer.masked_fill(invalid_mask_3d, float("inf"))
        sorted_dists, _ = torch.sort(min_dist_per_peer, dim=1)
        valid_counts = sub_mask.sum(dim=1).clamp(min=1)

        for bi in range(b_q):
            v_cnt = int(valid_counts[bi].item())
            k_take = max(1, int(round(v_cnt * mutual_ratio)))
            k_take = min(k_take, v_cnt)
            layer_scores_accum[q_start + bi] = sorted_dists[bi, :k_take, :].mean(dim=0)

        del min_dist_per_peer, sorted_dists

    patch_scores_accum += layer_scores_accum.cpu() / float(num_layers_to_run)
    del bank_host, layer_scores_accum
'''

NEW_RUN_INFER_CODE = '''@torch.inference_mode()
def run_muscv2_zero_shot_inference(
    manifest: Dict,
    tiled_pool_dir: str,
    tile_amap_dir: str,
    backbone_name: str,
    ckpt_path: str,
    r_list: List[int],
    custom_layers: List[int],
    mutual_ratio: float,
    rscon_weight: float,
    infer_batch_size: int,
    max_peer_tiles: int,
    log_files: List[str],
    num_workers: int = 8,
    amp_dtype_str: str = "bf16",
):
    """
    執行 MuSc-V2 Training-Free & Zero-Shot 互評推論管線 (H100 80GB 優化版)：
    - 依 (y, x) 座標分批執行 SNAMD (SWPooling) 與 MSM。
    - 動態偵測 GPU 剩餘 VRAM：顯存足夠時將多層特徵庫與 MSM bank_host 全程常駐 GPU。
    - 跨座標彙整每片晶圓「全片最高分 Patch」的倒數第二層特徵，最後統一執行原論文全晶圓級 RsCon (k=7 WMO)。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    amp_str = amp_dtype_str.lower().strip()
    amp_dtype = torch.bfloat16 if amp_str == "bf16" else (torch.float16 if amp_str == "fp16" else None)
    use_amp = (amp_dtype is not None) and (device.type == "cuda")

    model, embed_dim, patch_size, img_input_size, default_layers = load_muscv2_vision_backbone(
        backbone_name=backbone_name,
        ckpt_path=ckpt_path,
        device=device,
        log_files=log_files,
    )
    use_layers = custom_layers if custom_layers else default_layers
    grid_hw = img_input_size // patch_size
    num_patches = grid_hw * grid_hw
    num_layers_to_run = len(use_layers)
    penultimate_step = max(1, num_layers_to_run - 1)

    pos_groups: Dict[Tuple[int, int], List[Dict]] = {}
    img_fnames: List[str] = []
    total_tiles_all = 0
    for parent_idx, (fname, meta) in enumerate(manifest["images"].items()):
        img_fnames.append(fname)
        for t in meta["tiles"]:
            t_path = t.get("tile_abs_path") or os.path.join(tiled_pool_dir, t["tile_fname"])
            pos_key = (int(t["y"]), int(t["x"]))
            pos_groups.setdefault(pos_key, []).append({
                "parent_idx": parent_idx,
                "parent_fname": fname,
                "tile_stem": t["tile_stem"],
                "tile_fname": t["tile_fname"],
                "tile_path": t_path,
                "h": int(t["h"]),
                "w": int(t["w"]),
            })
            total_tiles_all += 1

    num_images = len(img_fnames)
    sorted_pos_keys = sorted(pos_groups.keys())
    num_positions = len(sorted_pos_keys)
    max_group_size = max(len(v) for v in pos_groups.values())

    avail_ram = get_available_ram_bytes()
    free_vram, total_vram = (0, 0)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        free_vram, total_vram = torch.cuda.mem_get_info(device)

    single_layer_bytes = max_group_size * num_patches * embed_dim * 2
    is_big_gpu = (device.type == "cuda") and (total_vram >= 40 * (1024 ** 3))

    # 預留 18 GiB 給 Forward activation + einsum + PyTorch workspace
    can_all_layers_gpu = (
        device.type == "cuda"
        and (single_layer_bytes * (num_layers_to_run + 1) + 18 * (1024 ** 3)) < free_vram
    )
    can_single_pass = can_all_layers_gpu or (
        (single_layer_bytes * (num_layers_to_run + 1)) <= int(avail_ram * 0.60)
    )
    buf_dev = device if can_all_layers_gpu else torch.device("cpu")
    bank_will_use_gpu = (
        device.type == "cuda"
        and (single_layer_bytes + 14 * (1024 ** 3)) < free_vram
    )

    if can_all_layers_gpu:
        extract_mode_str = (
            f"🚀 全層常駐 GPU VRAM (單次Forward + 零PCIe搬移, "
            f"預估峰值≈{(single_layer_bytes * (num_layers_to_run + 1))/(1024**3):.1f} / {free_vram/(1024**3):.1f} GiB)"
        )
    elif can_single_pass:
        extract_mode_str = (
            f"單次 Forward 全層存 CPU + bank_host={'GPU' if bank_will_use_gpu else 'CPU'} "
            f"(單層≈{single_layer_bytes/(1024**3):.2f} GiB, FreeVRAM={free_vram/(1024**3):.1f} GiB)"
        )
    else:
        extract_mode_str = (
            f"單層串流省記憶體模式 (AvailRAM={avail_ram/(1024**3):.1f} GiB, "
            f"FreeVRAM={free_vram/(1024**3):.1f} GiB)"
        )

    mode_desc = (
        f"同座標分批互評 Position-wise ({num_positions} 個座標格, 每格≤{max_group_size}塊)"
        if manifest.get("large_img_count", 0) > 0
        else "整張原圖直接互評 (Full-Image)"
    )
    peer_desc = (
        "全體互評 (N×N)"
        if (max_peer_tiles <= 0 or max_group_size <= max_peer_tiles)
        else f"抽樣互評 (MaxPeers={max_peer_tiles})"
    )
    msm_chunk_preview = 32 if is_big_gpu else (8 if max_group_size >= 600 else 16)
    log_and_print(
        f"\\n[Step 2 — MuSc-V2 Zero-Shot 互評推理 ({mode_desc})] Device={device} | Images={num_images} | TotalTiles={total_tiles_all}\\n"
        f" ↳ 核心演算法: Layers={use_layers} | r_list={r_list} (SNAMD SWPooling) | {peer_desc} | Mutual_Ratio={mutual_ratio:.2f} | 全晶圓級 RsCon={'ON(k=7)' if rscon_weight > 0 else 'OFF'}\\n"
        f" ↳ 加速配置 : BatchSize={infer_batch_size} | MSM_Chunk={msm_chunk_preview} | I/O Workers={num_workers} | AMP={amp_str if use_amp else 'off'} | {extract_mode_str}",
        log_files,
    )

    blocks = getattr(model, "blocks", None)
    if blocks is None:
        raise RuntimeError("載入的視覺骨幹模型不含 .blocks 屬性，無法掛載 MuSc-V2 多層特徵提取 Hook！")

    transform = transforms.Compose([
        transforms.Resize((img_input_size, img_input_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def _load_and_transform(rec: Dict) -> torch.Tensor:
        rgb = load_image_rgb_uint8(rec["tile_path"])
        return transform(Image.fromarray(rgb))

    wafer_best_score = torch.full((num_images,), -1.0, dtype=torch.float32, device="cpu")
    wafer_salient_feat = torch.zeros((num_images, embed_dim), dtype=torch.float32, device="cpu")
    os.makedirs(tile_amap_dir, exist_ok=True)
    t_total_infer_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max(1, int(num_workers))) as io_pool:
        for pos_idx, pos_key in enumerate(sorted_pos_keys, 1):
            group_recs = pos_groups[pos_key]
            m_tiles = len(group_recs)
            if m_tiles < 2:
                zero_map = np.zeros((grid_hw, grid_hw), dtype=np.float32)
                np.save(os.path.join(tile_amap_dir, f"{group_recs[0]['tile_stem']}.npy"), zero_map)
                continue

            group_patch_scores = torch.zeros((m_tiles, num_patches), dtype=torch.float32, device="cpu")
            group_salient_feats = torch.zeros((m_tiles, embed_dim), dtype=torch.float32, device="cpu")
            group_parent_ids = torch.tensor([r["parent_idx"] for r in group_recs], dtype=torch.long)

            if device.type == "cuda":
                msm_chunk_size = 32 if is_big_gpu else (8 if m_tiles >= 600 else 16)
            else:
                msm_chunk_size = 8

            if can_single_pass:
                all_layer_bufs = [
                    torch.empty((m_tiles, num_patches, embed_dim), dtype=torch.float16, device=buf_dev)
                    for _ in use_layers
                ]
                hook_holder: Dict[int, torch.Tensor] = {}
                handles = []
                for slot_i, l_idx in enumerate(use_layers):
                    def _make_hook(slot_idx: int):
                        def _hook(_mod, _inp, out):
                            hook_holder[slot_idx] = out[0] if isinstance(out, tuple) else out
                        return _hook
                    handles.append(blocks[l_idx].register_forward_hook(_make_hook(slot_i)))

                for start_i in range(0, m_tiles, infer_batch_size):
                    end_i = min(m_tiles, start_i + infer_batch_size)
                    batch_tensors = list(io_pool.map(_load_and_transform, group_recs[start_i:end_i]))
                    x_batch = torch.stack(batch_tensors, dim=0)
                    if device.type == "cuda":
                        x_batch = x_batch.pin_memory().to(device, non_blocking=True)
                    else:
                        x_batch = x_batch.to(device)
                    hook_holder.clear()
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        _ = model(x_batch)
                    for slot_i in range(num_layers_to_run):
                        tok = hook_holder[slot_i]
                        patch_tok = tok[:, -num_patches:, :]
                        if can_all_layers_gpu:
                            all_layer_bufs[slot_i][start_i:end_i].copy_(patch_tok.to(dtype=torch.float16))
                        else:
                            all_layer_bufs[slot_i][start_i:end_i].copy_(patch_tok.to(dtype=torch.float16, device="cpu"))
                        del tok, patch_tok
                    del x_batch
                    hook_holder.clear()

                for hdl in handles:
                    hdl.remove()

                for layer_step, l_idx in enumerate(use_layers, 1):
                    cur_buf = all_layer_bufs[layer_step - 1]
                    _run_msm_for_single_layer(
                        layer_raw_buf=cur_buf,
                        l_idx=l_idx,
                        layer_step=layer_step,
                        r_list=r_list,
                        total_tiles=m_tiles,
                        num_patches=num_patches,
                        embed_dim=embed_dim,
                        grid_hw=grid_hw,
                        parent_ids_tensor=group_parent_ids,
                        mutual_ratio=mutual_ratio,
                        max_peer_tiles=max_peer_tiles,
                        num_layers_to_run=num_layers_to_run,
                        msm_chunk_size=msm_chunk_size,
                        device=device,
                        patch_scores_accum=group_patch_scores,
                        t_total_infer_start=t_total_infer_start,
                    )
                    if layer_step == penultimate_step:
                        max_p_idx = group_patch_scores.argmax(dim=1).to(cur_buf.device)
                        t_idx = torch.arange(m_tiles, device=cur_buf.device)
                        group_salient_feats.copy_(cur_buf[t_idx, max_p_idx].float().cpu())
                    all_layer_bufs[layer_step - 1] = None
                    del cur_buf
                del all_layer_bufs
            else:
                cur_single_bytes = m_tiles * num_patches * embed_dim * 2
                storage_device = (
                    device
                    if (device.type == "cuda" and (cur_single_bytes * 2 + 18 * (1024 ** 3)) < free_vram)
                    else torch.device("cpu")
                )
                layer_raw_buf = torch.empty((m_tiles, num_patches, embed_dim), dtype=torch.float16, device=storage_device)
                for layer_step, l_idx in enumerate(use_layers, 1):
                    hook_holder = {}
                    def _hook(_mod, _inp, out):
                        hook_holder["feat"] = out[0] if isinstance(out, tuple) else out
                    handle = blocks[l_idx].register_forward_hook(_hook)
                    for start_i in range(0, m_tiles, infer_batch_size):
                        end_i = min(m_tiles, start_i + infer_batch_size)
                        batch_tensors = list(io_pool.map(_load_and_transform, group_recs[start_i:end_i]))
                        x_batch = torch.stack(batch_tensors, dim=0)
                        if device.type == "cuda":
                            x_batch = x_batch.pin_memory().to(device, non_blocking=True)
                        else:
                            x_batch = x_batch.to(device)
                        hook_holder.clear()
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            _ = model(x_batch)
                        tok = hook_holder["feat"]
                        patch_tok = tok[:, -num_patches:, :]
                        layer_raw_buf[start_i:end_i].copy_(patch_tok.to(dtype=torch.float16, device=storage_device))
                        del x_batch, tok, patch_tok
                        hook_holder.clear()
                    handle.remove()

                    _run_msm_for_single_layer(
                        layer_raw_buf=layer_raw_buf,
                        l_idx=l_idx,
                        layer_step=layer_step,
                        r_list=r_list,
                        total_tiles=m_tiles,
                        num_patches=num_patches,
                        embed_dim=embed_dim,
                        grid_hw=grid_hw,
                        parent_ids_tensor=group_parent_ids,
                        mutual_ratio=mutual_ratio,
                        max_peer_tiles=max_peer_tiles,
                        num_layers_to_run=num_layers_to_run,
                        msm_chunk_size=msm_chunk_size,
                        device=device,
                        patch_scores_accum=group_patch_scores,
                        t_total_infer_start=t_total_infer_start,
                    )
                    if layer_step == penultimate_step:
                        max_p_idx = group_patch_scores.argmax(dim=1).to(storage_device)
                        t_idx = torch.arange(m_tiles, device=storage_device)
                        group_salient_feats.copy_(layer_raw_buf[t_idx, max_p_idx].float().cpu())
                del layer_raw_buf

            group_tile_max = group_patch_scores.max(dim=1).values
            for i_local, rec in enumerate(group_recs):
                p_id = rec["parent_idx"]
                sc_val = float(group_tile_max[i_local].item())
                if sc_val > float(wafer_best_score[p_id].item()):
                    wafer_best_score[p_id] = sc_val
                    wafer_salient_feat[p_id].copy_(group_salient_feats[i_local])

            amap_2d_group = group_patch_scores.reshape(m_tiles, grid_hw, grid_hw).numpy()
            for i_local, rec in enumerate(group_recs):
                np.save(
                    os.path.join(tile_amap_dir, f"{rec['tile_stem']}.npy"),
                    amap_2d_group[i_local].astype(np.float32),
                )
            del group_patch_scores, group_salient_feats, amap_2d_group

            _print_inline_progress(
                stage_title="Step 2 座標分批互評總進度",
                current=pos_idx,
                total=num_positions,
                start_t=t_total_infer_start,
                extra_info=f"pos=(y={pos_key[0]},x={pos_key[1]}), N={m_tiles}",
            )
            gc.collect()

    # 全晶圓級 RsCon (原論文 Eq. 14-17)
    wafer_rscon_scale = torch.ones(num_images, dtype=torch.float32)
    if rscon_weight > 0 and num_images > 2:
        valid_scores = torch.clamp(wafer_best_score, min=0.0)
        salient_norm = F.normalize(wafer_salient_feat, dim=-1)
        w_sim = torch.mm(salient_norm, salient_norm.t())
        w_sim.fill_diagonal_(-1e4)
        k_nbr = min(7, num_images - 1)
        top_w, top_idx = torch.topk(w_sim, k=k_nbr, dim=1)
        top_w = torch.clamp(top_w, min=1e-6)
        norm_w = top_w / top_w.sum(dim=1, keepdim=True)
        nbr_scores = valid_scores[top_idx]
        calibrated_max = 0.5 * valid_scores + 0.5 * (norm_w * nbr_scores).sum(dim=1)
        wafer_rscon_scale = calibrated_max / torch.clamp(valid_scores, min=1e-6)

    for p_id, fname in enumerate(img_fnames):
        manifest["images"][fname]["rscon_scale"] = float(wafer_rscon_scale[p_id].item())

    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        log_and_print(f"[📊 Step 2 GPU VRAM 峰值] {peak_gb:.2f} GiB", log_files)

    del model, wafer_best_score, wafer_salient_feat
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
'''


def main():
    if not os.path.isfile(TARGET_FILE):
        sys.exit(f"[錯誤] 找不到 {TARGET_FILE}，請將本腳本放在 MuSc-V2 專案根目錄執行。")

    with open(TARGET_FILE, "r", encoding="utf-8") as f:
        src = f.read()

    tree = ast.parse(src, filename=TARGET_FILE)
    targets = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_run_msm_for_single_layer",
            "run_muscv2_zero_shot_inference",
        ):
            start_line = min([node.lineno] + [d.lineno for d in node.decorator_list])
            end_line = node.end_lineno
            targets[node.name] = (start_line, end_line)

    missing = {"_run_msm_for_single_layer", "run_muscv2_zero_shot_inference"} - set(targets.keys())
    if missing:
        sys.exit(f"[錯誤] 找不到預期函式：{missing}")

    if not os.path.exists(BACKUP_FILE):
        shutil.copy2(TARGET_FILE, BACKUP_FILE)
        print(f"[備份] 已備份原檔至 {BACKUP_FILE}")
    else:
        print(f"[提示] 備份檔 {BACKUP_FILE} 已存在，保留原備份。")

    lines = src.splitlines(keepends=True)
    replacements = [
        (*targets["run_muscv2_zero_shot_inference"], NEW_RUN_INFER_CODE.strip() + "\n\n"),
        (*targets["_run_msm_for_single_layer"], NEW_RUN_MSM_CODE.strip() + "\n\n"),
    ]
    # 由後往前替換，避免行號偏移
    replacements.sort(key=lambda x: x[0], reverse=True)

    for s_ln, e_ln, new_block in replacements:
        # 保留正常換行字元
        new_block = new_block.replace("\\\\n", "\\n") if False else new_block
        lines[s_ln - 1 : e_ln] = [new_block]

    new_src = "".join(lines)
    # 語法檢查
    ast.parse(new_src, filename=TARGET_FILE)

    with open(TARGET_FILE, "w", encoding="utf-8") as f:
        f.write(new_src)

    print(f"[成功] 已完成 H100 80GB 優化套用至 {TARGET_FILE}！")
    print(f"       • _run_msm_for_single_layer: 原行 {targets['_run_msm_for_single_layer'][0]}~{targets['_run_msm_for_single_layer'][1]}")
    print(f"       • run_muscv2_zero_shot_inference: 原行 {targets['run_muscv2_zero_shot_inference'][0]}~{targets['run_muscv2_zero_shot_inference'][1]}")
    print("[提示] 如需還原，執行：mv 1_infer_muscv2_no_gt.py.bak_before_h100 1_infer_muscv2_no_gt.py")


if __name__ == "__main__":
    main()