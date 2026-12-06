"""5 页一站式可视化工作台的子标签页模块（Tab 1 导入切图 / Tab 2 去重核对 / Tab 4 特征库与报告 / Tab 5 设置与体检）。"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import streamlit as st

from src import models
from src.identifier.dedup import list_dedup_backends
from src.identifier.detectors import list_backends
from src.identifier.service import IdentifierService, _expand_image_paths
from src.identifier.vision import create_vision_identifier
from src.pricing.service import PriceService
from src.reviewer.exporter import export_approved_pack
from src.reviewer.workbench_ops import (
    WORKBENCH_LOG_PATH,
    clear_logs,
    delete_batch_data,
    list_char_galleries,
    list_export_packs,
    load_env_map,
    log_event,
    read_recent_logs,
    rotate_crop_and_rep,
    rotate_group_crops_and_boxes,
    run_health_check,
    run_workbench_pipeline,
    save_env_updates,
    split_dedup_member,
    step_crop_and_dedup_only,
    step_identify_only,
    step_import_only,
    step_price_only,
)

IP_PRESETS: list[tuple[str, str]] = [
    ("自动识别（不限 IP）", ""),
    ("学园偶像大师 (学マス)", "学マス"),
    ("彩虹社 (にじさんじ)", "にじさんじ"),
    ("偶像梦幻祭 (あんスタ)", "あんスタ"),
    ("闪耀色彩 (シャニマス)", "シャニマス"),
]

CROP_BACKEND_LABELS: dict[str, str] = {
    "auto": "自动选择（推荐 · 优先本地高精度）",
    "grounding_dino": "本地高精度 AI 切图 (Grounding DINO · 需独显)",
    "openai": "云端 AI 切图 (OpenAI 兼容接口 · 无独显推荐)",
    "ollama": "本地视觉模型切图 (Ollama)",
    "opencv": "传统轮廓切图 (OpenCV · 纯本地免费)",
}

DEDUP_BACKEND_LABELS: dict[str, str] = {
    "auto": "自动选择（推荐）",
    "dinov2": "AI 视觉特征去重 (DINOv2 · 精度高，推荐有独显)",
    "phash": "快速图像指纹去重 (pHash · 纯 CPU，无独显推荐)",
}

VISION_PROVIDER_LABELS: dict[str, str] = {
    "auto": "自动选择（优先本地免费 Ollama，不可用切云端）",
    "ollama": "本地视觉模型 (Ollama · 免费，需本机运行)",
    "openai": "云端视觉接口 (OpenAI 兼容 · 无独显推荐)",
    "none": "关闭视觉模型（仅靠煤炉搜图与角色特征库）",
}


def _pick_local_folder(initial_dir: str = "") -> str:
    """通过独立子进程弹出 Windows 原生置顶文件夹选择对话框。"""
    script = (
        "import sys, tkinter as tk; from tkinter import filedialog; "
        "root = tk.Tk(); root.attributes('-topmost', True); root.lift(); root.focus_force(); root.withdraw(); "
        "init = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None; "
        "p = filedialog.askdirectory(parent=root, title='选择谷子照片所在文件夹', initialdir=init); "
        "root.destroy(); print(p or '', end='')"
    )
    init_arg = initial_dir if (initial_dir and Path(initial_dir).is_dir()) else ""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script, init_arg],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        return (proc.stdout or "").strip()
    except Exception as exc:
        log_event("folder_picker", f"弹出文件夹选择器失败: {exc}", level="WARNING")
        return ""


# ---------------------------------------------------------------------------
# Tab 1: 导入与识别切图
# ---------------------------------------------------------------------------

def _render_step3_intermediate_report(
    batch_id: str,
    batch_items: list[dict[str, Any]],
    load_img_fn: Callable[..., bytes | None] | None,
) -> None:
    """在测试控制台内直接展示第 3 步（识别）的图文中间产物报告，无需切去翻原始日志。"""
    recognized = [x for x in batch_items if x["status"] in ("identified", "pending_review", "approved")]
    if not recognized:
        return

    with st.expander(f"🔎 识别结果中间报告（批次 `{batch_id}` · 已识别 {len(recognized)} 条）", expanded=True):
        for it in recognized:
            iid = it["id"]
            is_child = it.get("parent_id") is not None
            kind_txt = f"子单品 #{iid}（属合照组 #{it['parent_id']} · ×{max(1, int(it.get('quantity') or 1))}）" if is_child else f"合照组/顶层 #{iid}"
            conf = it.get("confidence")
            tier = str(it.get("confidence_tier") or "")
            icon = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(tier, "⚪")
            conf_txt = f"{icon} {int(round(float(conf) * 100))}%" if conf is not None else "⚪ 待算"
            notes = str(it.get("confidence_notes") or "").strip()
            price_txt = f" · 建议价 **¥{it['suggested_price']}**" if it.get("suggested_price") is not None else " · 待第 4 步查价"

            c_img, c_info = st.columns([0.55, 2.45])
            imgs = it.get("image_paths") or []
            if imgs and load_img_fn is not None:
                data = load_img_fn(imgs[0], max_dim=300)
                if data:
                    c_img.image(data, width="stretch")

            c_info.markdown(
                f"**{kind_txt}** · 置信度 {conf_txt}" + (f"（{notes}）" if notes else "") + f"{price_txt}  \n"
                f"**标题**：{it.get('title') or '(未生成)'}  \n"
                f"作品(IP)：`{it.get('ip_name') or '-'}` ｜ 角色：`{it.get('character_name') or '-'}` ｜ "
                f"柄名/系列：`{it.get('series_name') or '-'}` ｜ 品类：`{it.get('category') or '-'}`"
            )

            # 简明列出角色特征库 Top-2 与煤炉搜图 Top-2 依据
            ev_parts: list[str] = []
            cands = it.get("raw_candidates") or []
            mercari_links: list[str] = []
            for c in cands:
                if not isinstance(c, dict):
                    continue
                if c.get("source") == "char_gallery" and isinstance(c.get("matches"), list):
                    tags = [
                        f"`{m.get('canonical_cn') or m.get('canonical_jp')}`({round(float(m.get('similarity', 0)) * 100)}%)"
                        for m in c["matches"][:2]
                    ]
                    if tags:
                        ev_parts.append("特征库 Top-2：" + " / ".join(tags))
                elif (c.get("source") in ("mercari_image_search", "google_lens") or c.get("link")) and c.get("title"):
                    if len(mercari_links) < 2:
                        t_clean = str(c["title"]).replace("[", "(").replace("]", ")")[:36]
                        link = str(c.get("link") or "").strip()
                        mercari_links.append(f"[{t_clean}]({link})" if link else t_clean)
            if mercari_links:
                ev_parts.append("煤炉参考：" + " ｜ ".join(mercari_links))
            if ev_parts:
                c_info.caption(" · ".join(ev_parts))
            st.divider()


def render_tab_import(
    db_path: str,
    conn,
    load_img_fn: Callable[..., bytes | None] | None = None,
) -> None:
    st.subheader("📥 导入照片 · 一键切图 / 去重 / 识别 / 查价")
    st.caption("告别命令行：可直接拖拽上传谷子合照，或填入本机图片目录；支持普通原图自动切图，也支持外部已切好单品图直接去重识别。")

    c_mode, c_ip = st.columns([1.2, 1.0])
    input_mode = c_mode.radio(
        "图片输入方式",
        ["上传图片文件", "指定本机文件夹路径"],
        horizontal=True,
        key="tab1_input_mode",
    )
    ip_labels = [x[0] for x in IP_PRESETS]
    ip_choice = c_ip.selectbox("批次 IP 先验范围（强烈推荐指定以大幅提升角色准确率）", ip_labels, key="tab1_ip_choice")
    ip_scope = dict(IP_PRESETS)[ip_choice]

    if "tab1_uploader_nonce" not in st.session_state:
        st.session_state["tab1_uploader_nonce"] = 0

    uploaded_files = None
    folder_path_str = ""
    if input_mode == "上传图片文件":
        u_col, clr_col = st.columns([3.0, 0.85])
        uploaded_files = u_col.file_uploader(
            "选择或拖入一张/多张谷子照片（支持 JPG / PNG / WEBP，导入后自动清空）",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            accept_multiple_files=True,
            key=f"tab1_uploader_{st.session_state['tab1_uploader_nonce']}",
        )
        clr_col.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if clr_col.button("🧹 一键清空已选", width="stretch", key="tab1_clear_uploads"):
            st.session_state["tab1_uploader_nonce"] += 1
            st.session_state["tab1_last_step_msg"] = "🧹 已清空上传区全部待导入文件。"
            st.rerun()
    else:
        if "tab1_folder_path" not in st.session_state:
            st.session_state["tab1_folder_path"] = ""
        fc1, fc2, fc3 = st.columns([0.9, 2.2, 0.7])
        if fc1.button("📂 选择文件夹...", width="stretch", key="tab1_browse_folder_btn"):
            picked = _pick_local_folder(st.session_state.get("tab1_folder_path", ""))
            if picked:
                st.session_state["tab1_folder_path"] = picked
                log_event("folder_picker", f"用户选择了目录: {picked}")
                st.rerun()
        folder_path_str = fc2.text_input(
            "已选文件夹路径（点击左侧按钮选择，也可直接粘贴）",
            placeholder=r"点击左侧「📂 选择文件夹...」按钮选择目录",
            label_visibility="collapsed",
            key="tab1_folder_path",
        )
        if fc3.button("🧹 清空路径", width="stretch", key="tab1_clear_folder"):
            st.session_state["tab1_folder_path"] = ""
            st.rerun()
        if folder_path_str.strip():
            cand_p = Path(folder_path_str.strip().strip('"'))
            if cand_p.exists():
                found_imgs = _expand_image_paths([cand_p])
                st.caption(f"📁 已选中：`{cand_p}`（共检测到 **{len(found_imgs)}** 张图片）")
            else:
                st.warning(f"路径不存在：`{cand_p}`")

    with st.expander("⚙️ 流水线参数（切图 / 去重 / 视觉模型 / 查价）", expanded=True):
        p1, p2, p3, p4 = st.columns(4)
        from_crops = p1.checkbox(
            "已提前抠好单品图（跳过自动切图）",
            value=False,
            help="如果文件夹里已经是外部工具抠好的单品图，勾选后将跳过合照切图，直接去重计数与识别",
            key="tab1_from_crops",
        )
        crop_backend = p2.selectbox(
            "切图方式",
            ["auto"] + list(list_backends()),
            index=0,
            format_func=lambda k: CROP_BACKEND_LABELS.get(k, k),
            disabled=from_crops,
            key="tab1_crop_backend",
        )
        dedup_backend = p3.selectbox(
            "去重方式",
            list(list_dedup_backends()),
            index=0,
            format_func=lambda k: DEDUP_BACKEND_LABELS.get(k, k),
            help="用于合并同一张合照里的重复同款谷子并自动统计数量",
            key="tab1_dedup_backend",
        )
        vision_provider = p4.selectbox(
            "视觉识图方式",
            ["auto", "ollama", "openai", "none"],
            index=0,
            format_func=lambda k: VISION_PROVIDER_LABELS.get(k, k),
            help="用于读图上文字（OCR）、判别成色与品类",
            key="tab1_vision_provider",
        )

        q1, q2, q3, q4 = st.columns(4)
        enable_image_search = q1.checkbox("启用日本煤炉以图搜图", value=True, help="免费自动搜煤炉同款商品标题与参考价", key="tab1_img_search")
        enable_pricing = q2.checkbox("识别后自动跨平台查价", value=True, help="自动查询煤炉已售/在售与骏河屋价格", key="tab1_auto_price")
        auto_orient = q3.checkbox("第2步自动扶正图片方向", value=True, help="切图后通过 4 角度人脸置信度自动将倒置/横放的谷子旋转扶正，并同步扶正总图预览", key="tab1_auto_orient")
        enable_refiner = q4.checkbox("启用本地大模型精炼（较占显存）", value=False, help="调用本地 Qwen3:30B 润色标题，通常无需勾选", key="tab1_refiner")
        batch_id = st.text_input("批次号（留空自动按时间生成）", value="", key="tab1_batch_id")

    test_mode = st.toggle(
        "🧪 测试模式（1步1步分步执行，随时看每步产物与日志）",
        value=False,
        key="tab1_test_mode",
    )

    def _collect_input_paths() -> list[Path] | None:
        if input_mode == "上传图片文件":
            if not uploaded_files:
                st.warning("请先上传至少一张图片。")
                return None
            upload_dir = Path("data") / "raw_photos" / f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            upload_dir.mkdir(parents=True, exist_ok=True)
            paths: list[Path] = []
            for uf in uploaded_files:
                dst = upload_dir / uf.name
                dst.write_bytes(uf.getvalue())
                paths.append(dst)
            return paths
        p = Path(folder_path_str.strip().strip('"'))
        if not folder_path_str.strip() or not p.exists():
            st.error(f"路径不存在：{folder_path_str}")
            return None
        return [p]

    if not test_mode:
        if st.button("🚀 一键开始导入、识别与查价", type="primary", width="stretch", key="tab1_run_btn"):
            input_paths = _collect_input_paths()
            if input_paths:
                prog = st.progress(0.0, text="正在准备流水线...")
                status_box = st.empty()
                live_log_box = st.empty()

                def _on_progress(frac: float, msg: str) -> None:
                    prog.progress(min(1.0, max(0.0, frac)), text=msg)
                    status_box.info(msg)
                    live_log_box.code(read_recent_logs(25), language="text")

                res = run_workbench_pipeline(
                    db_path,
                    input_paths,
                    batch_id=batch_id,
                    ip_scope=ip_scope,
                    from_crops=from_crops,
                    crop_backend=crop_backend,
                    dedup_backend=dedup_backend,
                    vision_provider=vision_provider,
                    auto_orient=auto_orient,
                    enable_image_search=enable_image_search,
                    enable_refiner=enable_refiner,
                    enable_pricing=enable_pricing,
                    progress_cb=_on_progress,
                )
                if input_mode == "上传图片文件":
                    st.session_state["tab1_uploader_nonce"] += 1
                live_log_box.code(read_recent_logs(30), language="text")
                st.success(
                    f"流水线执行完成！批次 `{res['batch_id']}`：导入 {res['imported']} 组/张 · "
                    f"识别 {res['identified']} 条 · 查价 {res['priced']} 条 · 耗时 {res['elapsed_s']} 秒。"
                    "现在可切换到「② 切图与去重总览」「③ 审核与导出台」或「④ 导出报告中心」查看结果。"
                )
    else:
        with st.container(border=True):
            st.markdown("#### 🧪 分步测试控制台（每步独立执行，产物实时落库与写日志）")

            # 自动列出当前库里的所有历史批次（按最新排最前），默认自动选中最新批次，方便刷新后直接续跑第 2/3/4 步
            all_db_items = models.list_items(conn)
            batch_latest_id: dict[str, int] = {}
            batch_stats: dict[str, dict[str, int]] = {}
            for x in all_db_items:
                bid_x = str(x.get("batch_id") or "").strip()
                if not bid_x:
                    continue
                batch_latest_id[bid_x] = max(batch_latest_id.get(bid_x, 0), int(x["id"]))
                st_map = batch_stats.setdefault(bid_x, {"raw": 0, "identified": 0, "pending_review": 0})
                if x["status"] in st_map:
                    st_map[x["status"]] += 1

            known_batches = sorted(batch_latest_id.keys(), key=lambda b: batch_latest_id[b], reverse=True)
            pending_bid = st.session_state.pop("_pending_test_batch_id", None)
            if pending_bid is not None:
                if pending_bid in known_batches:
                    st.session_state["tab1_active_batch_select"] = pending_bid
                elif known_batches:
                    st.session_state["tab1_active_batch_select"] = known_batches[0]
            elif "tab1_active_batch_select" not in st.session_state or st.session_state["tab1_active_batch_select"] not in known_batches:
                st.session_state["tab1_active_batch_select"] = known_batches[0] if known_batches else ""

            t1, t2, t3, t4 = st.columns([0.75, 1.35, 1.25, 0.75])
            max_photos = int(
                t1.number_input("第 1 步抽样张数上限", min_value=1, max_value=100, value=3, step=1, key="tab1_test_max")
            )
            if known_batches:
                def _fmt_batch(b: str) -> str:
                    s = batch_stats.get(b, {})
                    tag = " · 最新" if b == known_batches[0] else ""
                    return f"{b}{tag}（未识别 {s.get('raw', 0)} / 待查价 {s.get('identified', 0)} / 待审 {s.get('pending_review', 0)}）"

                cur_test_batch = t2.selectbox(
                    "选择要续跑的历史批次（默认选中最新）",
                    known_batches,
                    format_func=_fmt_batch,
                    key="tab1_active_batch_select",
                )
            else:
                t2.text_input("当前测试批次", value="（暂无批次，请先点第 1 步导入）", disabled=True)
                cur_test_batch = ""

            # 显示该测试批次的实时队列状态，并自动高亮下一步应点击的按钮
            batch_items = [x for x in models.list_items(conn) if cur_test_batch and x.get("batch_id") == cur_test_batch]
            b_raw = sum(1 for x in batch_items if x["status"] == "raw")
            b_id = sum(1 for x in batch_items if x["status"] == "identified")
            b_pr = sum(1 for x in batch_items if x["status"] == "pending_review")
            raw_tops_uncropped = [
                x for x in models.list_top_level_items(conn, "raw")
                if cur_test_batch and x.get("batch_id") == cur_test_batch and not models.list_children(conn, x["id"])
            ]
            can_step2 = bool(cur_test_batch and not from_crops and raw_tops_uncropped)
            can_step3 = bool(cur_test_batch and b_raw > 0)
            can_step4 = bool(cur_test_batch and b_id > 0)

            if can_step2:
                next_hint = "👉 下一步请点：**2️⃣ 仅切图 + 去重**"
                primary_step = 2
            elif can_step3:
                next_hint = "👉 下一步请点：**3️⃣ 仅识别（视觉/搜图/库）**"
                primary_step = 3
            elif can_step4:
                next_hint = "👉 下一步请点：**4️⃣ 仅查价（煤炉/骏河屋）**"
                primary_step = 4
            elif b_pr > 0:
                next_hint = "✅ 全流程已完成！请切到 **③ 审核与导出台** 核对结果"
                primary_step = 0
            else:
                next_hint = "👉 请先点：**1️⃣ 仅导入原图**"
                primary_step = 1

            t3.markdown(
                f"**批次实时状态**：`{cur_test_batch or '(待第 1 步生成)'}`  \n"
                f"待切图/识别: **{b_raw}** · 待查价: **{b_id}** · 待人工审核: **{b_pr}**  \n"
                f"{next_hint}"
            )
            t4.markdown("<div style='height:22px;'></div>", unsafe_allow_html=True)
            if t4.button(
                "🗑️ 撤销当前批次",
                width="stretch",
                disabled=(not cur_test_batch),
                help="后悔药：一键删除当前测试批次在数据库中的全部记录及切图临时目录（不删相册原图）",
                key="btn_clear_test_batch",
            ):
                del_res = delete_batch_data(db_path, cur_test_batch)
                st.session_state["_pending_test_batch_id"] = ""
                st.session_state["tab1_uploader_nonce"] += 1
                st.session_state["tab1_last_step_msg"] = (
                    f"🗑️ 已撤销并清除批次 `{cur_test_batch}`（删除 {del_res['deleted_rows']} 条记录"
                    + ("，并清理切图临时目录" if del_res["removed_crop_dir"] else "")
                    + "），现在可重新选图开始！"
                )
                st.rerun()

            last_msg = st.session_state.get("tab1_last_step_msg")
            if last_msg:
                st.success(last_msg)

            s1, s2, s3, s4 = st.columns(4)
            if s1.button(
                "1️⃣ 仅导入原图",
                type="primary" if primary_step == 1 else "secondary",
                width="stretch",
                key="btn_step1",
            ):
                input_paths = _collect_input_paths()
                if input_paths:
                    res = step_import_only(
                        db_path,
                        input_paths,
                        batch_id=None,
                        ip_scope=ip_scope,
                        from_crops=from_crops,
                        max_photos=max_photos,
                        dedup_backend=dedup_backend,
                    )
                    st.session_state["_pending_test_batch_id"] = res["batch_id"]
                    if input_mode == "上传图片文件":
                        st.session_state["tab1_uploader_nonce"] += 1
                    st.session_state["tab1_last_step_msg"] = (
                        f"✅ 第 1 步导入完成！新批次 `{res['batch_id']}`：共发现 {res['total_found']} 张，"
                        f"本次导入 {len(res['created_ids'])} 张（编号 {res['created_ids']}），耗时 {res['elapsed_s']}s。"
                        + ("（上传区已自动清空）" if input_mode == "上传图片文件" else "")
                    )
                    st.rerun()

            if s2.button(
                "2️⃣ 仅切图 + 去重",
                type="primary" if primary_step == 2 else "secondary",
                width="stretch",
                disabled=(not can_step2),
                key="btn_step2",
            ):
                prog = st.progress(0.0, text="正在执行第 2 步：切图与单图内去重...")
                box = st.empty()

                def _cb2(frac: float, msg: str) -> None:
                    prog.progress(min(1.0, max(0.0, frac)), text=msg)
                    box.info(msg)

                res = step_crop_and_dedup_only(
                    db_path,
                    cur_test_batch,
                    crop_backend=crop_backend,
                    dedup_backend=dedup_backend,
                    auto_orient=auto_orient,
                    progress_cb=_cb2,
                )
                st.session_state["tab1_last_step_msg"] = (
                    f"✅ 第 2 步切图+去重完成！处理 {res['processed']} 张，切出 {res['total_boxes']} 框，"
                    f"去重生成 {res['unique_children']} 款子单品（耗时 {res['elapsed_s']}s）。可先去「② 去重与数量核对」检查，或继续第 3 步！"
                )
                st.rerun()

            if s3.button(
                "3️⃣ 仅识别（视觉/搜图/库）",
                type="primary" if primary_step == 3 else "secondary",
                width="stretch",
                disabled=(not can_step3),
                key="btn_step3",
            ):
                prog = st.progress(0.0, text="正在执行第 3 步：视觉/搜图/特征库识别...")
                box = st.empty()

                def _cb3(frac: float, msg: str) -> None:
                    prog.progress(min(1.0, max(0.0, frac)), text=msg)
                    box.info(msg)

                res = step_identify_only(
                    db_path,
                    cur_test_batch,
                    ip_scope=ip_scope,
                    vision_provider=vision_provider,
                    enable_image_search=enable_image_search,
                    enable_refiner=enable_refiner,
                    progress_cb=_cb3,
                )
                st.session_state["tab1_last_step_msg"] = (
                    f"✅ 第 3 步识别完成！共识别 {res['identified']} 条（耗时 {res['elapsed_s']}s），请继续第 4 步查价！"
                )
                st.rerun()

            if s4.button(
                "4️⃣ 仅查价（煤炉/骏河屋）",
                type="primary" if primary_step == 4 else "secondary",
                width="stretch",
                disabled=(not can_step4),
                key="btn_step4",
            ):
                prog = st.progress(0.0, text="正在执行第 4 步：跨平台查价...")
                box = st.empty()

                def _cb4(frac: float, msg: str) -> None:
                    prog.progress(min(1.0, max(0.0, frac)), text=msg)
                    box.info(msg)

                res = step_price_only(db_path, cur_test_batch, progress_cb=_cb4)
                st.session_state["tab1_last_step_msg"] = (
                    f"✅ 第 4 步查价完成！完成 {res['priced']}/{res.get('total', 0)} 条（耗时 {res['elapsed_s']}s），"
                    "全流程已走通，可切到「③ 审核与导出台」查看最终效果！"
                )
                st.rerun()

            _render_step3_intermediate_report(cur_test_batch, batch_items, load_img_fn)

    with st.expander("📜 实时运行日志（最近 30 行 · data/logs/workbench.log）", expanded=True):
        st.code(read_recent_logs(30), language="text")

    # 补跑未完成商品（例如在 Tab 2 手动拆出新单品后，一键补识别 + 补查价）
    raw_items = models.list_items(conn, "raw")
    identified_items = models.list_items(conn, "identified")
    if raw_items or identified_items:
        st.divider()
        st.markdown("#### 🔄 补跑未完成队列")
        r1, r2 = st.columns(2)
        if r1.button(
            f"补识别全部未识别商品 ({len(raw_items)})",
            disabled=(len(raw_items) == 0),
            width="stretch",
            key="tab1_resume_raw",
        ):
            vision = create_vision_identifier(vision_provider)
            svc = IdentifierService(vision=vision, enable_image_search=enable_image_search)
            prog = st.progress(0.0, text="开始补识别...")
            for idx, it in enumerate(raw_items, start=1):
                prog.progress(idx / len(raw_items), text=f"正在识别 #{it['id']} ({idx}/{len(raw_items)})...")
                cur_it = models.get_item(conn, it["id"])
                if not cur_it or cur_it["status"] != "raw":
                    continue
                try:
                    svc.identify_item(conn, it["id"], ip_scope=ip_scope or it.get("ip_name") or None, split_groups=False)
                except Exception as exc:
                    log_event("resume_identify", f"#{it['id']} 补识别失败: {exc}", level="ERROR")
            log_event("resume_identify", f"补识别完成 {len(raw_items)} 条")
            st.success(f"已补识别 {len(raw_items)} 条商品")
            st.rerun()

        if r2.button(
            f"补查价全部未查价商品 ({len(identified_items)})",
            disabled=(len(identified_items) == 0),
            width="stretch",
            key="tab1_resume_price",
        ):
            psvc = PriceService()
            prog = st.progress(0.0, text="开始补查价...")
            for idx, it in enumerate(identified_items, start=1):
                prog.progress(idx / len(identified_items), text=f"正在查价 #{it['id']} ({idx}/{len(identified_items)})...")
                try:
                    psvc.price_item(conn, it["id"])
                except Exception as exc:
                    log_event("resume_price", f"#{it['id']} 补查价失败: {exc}", level="WARNING")
            log_event("resume_price", f"补查价完成 {len(identified_items)} 条")
            st.success(f"已补查价 {len(identified_items)} 条商品")
            st.rerun()


# ---------------------------------------------------------------------------
# Tab 2: 去重与数量核对（支持复数簇手动拆分）
# ---------------------------------------------------------------------------

def _find_manifest_for_group(group: dict[str, Any], children: list[dict[str, Any]]) -> Path | None:
    cands: list[Path] = []
    for ch in children:
        c_imgs = ch.get("image_paths") or []
        if c_imgs:
            cp = Path(c_imgs[0]).parent
            if cp.name == "representatives":
                cands.append(cp.parent / "dedup_manifest.json")
            cands.append(cp / "_dedup" / "dedup_manifest.json")
            break
    batch_id = str(group.get("batch_id") or "").strip()
    if batch_id:
        cands.append(Path("data") / "cropped" / batch_id / f"item_{group['id']}" / "_dedup" / "dedup_manifest.json")
    return next((p for p in cands if p.is_file()), None)


def render_tab_dedup(
    conn,
    load_img_fn: Callable[..., bytes | None],
    *,
    render_svg_fn: Callable[..., str | None] | None = None,
    find_boxes_fn: Callable[..., Path | None] | None = None,
    load_trace_fn: Callable[..., dict[str, Any]] | None = None,
    svg_style: dict[str, Any] | None = None,
) -> None:
    st.subheader("🧩 切图与去重过程总览（报告视图）")
    st.caption("左侧查看合照总图与切图框号，右侧直观对照每款单品的切图结果与合并去向。")

    only_merged_clusters = st.checkbox("仅看发生合并的复数项（数量 ≥ 2）", value=False, key="tab2_only_multi")
    top_items = models.list_top_level_items(conn, None)
    s_cfg = svg_style or {
        "font_scale": 1.0,
        "stroke_scale": 1.0,
        "box_color": "#00e5ff",
        "main_bg": "#0f172a",
        "main_fg": "#ffe600",
        "show_merged": True,
        "show_labels": True,
    }

    # 按批次（每一次导入）聚合，并按最新批次排在最前
    batches: dict[str, list[dict[str, Any]]] = {}
    for g in top_items:
        children = models.list_children(conn, g["id"])
        if not children:
            continue
        manifest_path = _find_manifest_for_group(g, children)
        if manifest_path is None:
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        clusters = manifest.get("clusters") or []
        multi_clusters = [cl for cl in clusters if len(cl.get("members") or []) > 1]
        target_clusters = multi_clusters if only_merged_clusters else clusters
        if not target_clusters:
            continue
        bid = str(g.get("batch_id") or "").strip() or "(未分批次)"
        batches.setdefault(bid, []).append({
            "group": g,
            "children": children,
            "manifest_path": manifest_path,
            "manifest": manifest,
            "clusters": clusters,
            "multi_clusters": multi_clusters,
            "target_clusters": target_clusters,
        })

    if not batches:
        st.info("当前数据库下暂无切图与去重记录。请先在「① 导入与识别切图」执行第 2 步切图与去重。")
        return

    # 按该批次内最大 Group ID 倒序排列（最新批次在最前面），通过下拉框 + 分页避免 47 张大批次卡死浏览器
    sorted_batches = sorted(
        batches.items(),
        key=lambda kv: max(int(entry["group"]["id"]) for entry in kv[1]),
        reverse=True,
    )
    batch_keys = [bid for bid, _ in sorted_batches]
    batch_map = dict(sorted_batches)

    def _fmt_t2_batch(b: str) -> str:
        ents = batch_map[b]
        tc = sum(int(e["manifest"].get("total_crops") or sum(len(c.get("members") or []) for c in e["clusters"])) for e in ents)
        uq = sum(len(e["clusters"]) for e in ents)
        tag = " · 最新" if b == batch_keys[0] else ""
        return f"📦 {b}{tag} ｜ {len(ents)} 组合照 ｜ 切出 {tc} 框 → 去重 {uq} 款"

    bcol, pcol = st.columns([2.4, 1.0])
    sel_bid = bcol.selectbox(
        "选择要查看的批次（按最新倒序）",
        batch_keys,
        index=0,
        format_func=_fmt_t2_batch,
        key="tab2_selected_batch",
    )
    entries = sorted(batch_map[sel_bid], key=lambda e: int(e["group"]["id"]))
    page_size = 5
    total_pages = max(1, (len(entries) + page_size - 1) // page_size)
    cur_page = int(
        pcol.number_input(
            f"页码（共 {total_pages} 页 · 每页 {page_size} 组）",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1,
            key=f"tab2_page_{sel_bid}",
        )
    )
    page_entries = entries[(cur_page - 1) * page_size : cur_page * page_size]

    for entry in page_entries:
        g = entry["group"]
        children = entry["children"]
        manifest_path = entry["manifest_path"]
        manifest = entry["manifest"]
        clusters = entry["clusters"]
        multi_clusters = entry["multi_clusters"]
        target_clusters = entry["target_clusters"]

        gid = g["id"]
        crop_dir = manifest_path.parent.parent
        total_crops = int(manifest.get("total_crops") or sum(len(c.get("members") or []) for c in clusters))

        with st.container(border=True):
            st.markdown(
                f"#### 合照组 #{gid} — {g.get('title') or '(未命名合照)'}  "
                f"（切出 **{total_crops}** 框 → 去重后 **{len(clusters)}** 款，其中 **{len(multi_clusters)}** 款发生合并）"
            )
            col_overview, col_flow = st.columns([1.15, 1.85])

            # 左侧：总图（带 SVG 框标）
            with col_overview:
                imgs = g.get("image_paths") or []
                rendered_svg = False
                if imgs and render_svg_fn and find_boxes_fn and load_trace_fn:
                    boxes_p = find_boxes_fn(g, children)
                    trace = load_trace_fn(g, children)
                    if boxes_p is not None:
                        svg_html = render_svg_fn(
                            imgs[0],
                            boxes_p,
                            trace,
                            main_bg=str(s_cfg["main_bg"]),
                            main_fg=str(s_cfg["main_fg"]),
                            box_color=str(s_cfg.get("box_color", "#00e5ff")),
                            font_scale=float(s_cfg["font_scale"]),
                            stroke_scale=float(s_cfg["stroke_scale"]),
                            show_merged=bool(s_cfg.get("show_merged", True)),
                            show_labels=bool(s_cfg.get("show_labels", True)),
                            max_dim=1400,
                        )
                        if svg_html:
                            st.markdown(svg_html, unsafe_allow_html=True)
                            rendered_svg = True
                if not rendered_svg and imgs:
                    data = load_img_fn(imgs[0], max_dim=1400)
                    if data:
                        st.image(data, width="stretch")

            # 右侧：切图与合并过程卡片（纯展示报告风格）
            with col_flow:
                for cl in target_clusters:
                    members = cl.get("members") or []
                    rep_fname = str(cl.get("representative_filename") or Path(str(cl.get("representative") or "")).name)
                    rep_m = re.search(r"_crop_(\d+)", rep_fname, re.IGNORECASE)
                    rep_tag = f"#{int(rep_m.group(1)):02d}" if rep_m else rep_fname
                    min_sim = cl.get("min_similarity")

                    other_tags = []
                    for m in members:
                        mf = str(m.get("filename") if isinstance(m, dict) else Path(str(m)).name)
                        if mf == rep_fname:
                            continue
                        mm = re.search(r"_crop_(\d+)", mf, re.IGNORECASE)
                        other_tags.append(f"#{int(mm.group(1)):02d}" if mm else mf)

                    if other_tags:
                        sim_txt = f" · 相似度 ≥ {min_sim}" if min_sim is not None else ""
                        header = f"**代表图 `{rep_tag}`（共 {len(members)} 件）** ← 合并自 `{'`、`'.join(other_tags)}`{sim_txt}"
                    else:
                        header = f"**独立单品 `{rep_tag}`（1 件）** · 未与其他框合并"

                    st.markdown(header)
                    thumb_cols = st.columns(min(6, max(3, len(members))))
                    for idx_m, m in enumerate(members):
                        mf = str(m.get("filename") if isinstance(m, dict) else Path(str(m)).name)
                        mp = Path(m["path"]) if isinstance(m, dict) and m.get("path") else (crop_dir / mf)
                        if not mp.is_file():
                            mp = crop_dir / mf
                        mm = re.search(r"_crop_(\d+)", mf, re.IGNORECASE)
                        m_tag = f"#{int(mm.group(1)):02d}" if mm else mf
                        c_box = thumb_cols[idx_m % len(thumb_cols)]
                        if mp.is_file():
                            img_data = load_img_fn(str(mp), max_dim=360)
                            if img_data:
                                c_box.image(img_data, width="stretch")
                        c_box.caption(f"⭐ {m_tag}（保留）" if mf == rep_fname else f"↳ {m_tag} → {rep_tag}")
                    st.divider()


# ---------------------------------------------------------------------------
# Tab 4: 角色特征库 & 报告中心
# ---------------------------------------------------------------------------

def render_tab_gallery_and_reports(conn=None) -> None:
    st.subheader("📦 导出报告与自动化上架包中心")
    st.caption("无需强制审核：查价完成后可直接导出「整套 + 拆单单品」完整对比报告；若已在 Tab 3 人工审核拍板，也可仅导出已批准结果。")

    # 顶部：按批次一键生成报告（免审批导出整套+拆单全量 / 仅导出已人工批准）
    if conn is not None:
        all_items = models.list_items(conn)
        batch_latest_id: dict[str, int] = {}
        batch_counts: dict[str, dict[str, int]] = {}
        for x in all_items:
            bid_x = str(x.get("batch_id") or "").strip() or "(未分批次)"
            batch_latest_id[bid_x] = max(batch_latest_id.get(bid_x, 0), int(x["id"]))
            m = batch_counts.setdefault(bid_x, {"exportable": 0, "approved": 0, "groups": 0, "children": 0})
            if x["status"] in ("pending_review", "approved", "identified", "skipped"):
                m["exportable"] += 1
            if x["status"] == "approved":
                m["approved"] += 1
            if x.get("parent_id") is None and x.get("item_type") in ("set_group", "mixed_group"):
                m["groups"] += 1
            elif x.get("parent_id") is not None:
                m["children"] += 1

        known_batches = sorted(batch_latest_id.keys(), key=lambda b: batch_latest_id[b], reverse=True)
        if known_batches:
            with st.container(border=True):
                st.markdown("#### 📊 按批次一键生成报告（最新批次默认排最前）")
                e1, e2, e3 = st.columns([1.8, 1.2, 1.1])

                def _fmt_exp_batch(b: str) -> str:
                    c = batch_counts[b]
                    tag = " · 最新" if b == known_batches[0] else ""
                    return f"{b}{tag}（整套 {c['groups']} + 单品 {c['children']} · 可导出 {c['exportable']} / 已审批 {c['approved']}）"

                sel_bid = e1.selectbox(
                    "选择要导出报告的批次",
                    known_batches,
                    format_func=_fmt_exp_batch,
                    key="tab4_export_batch_sel",
                )
                sel_counts = batch_counts[sel_bid]
                target_bid_arg = None if sel_bid == "(未分批次)" else sel_bid

                e2.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                if e2.button(
                    f"📊 一键导出完整报告（整套+单品共 {sel_counts['exportable']} 条）",
                    type="primary",
                    disabled=(sel_counts["exportable"] == 0),
                    width="stretch",
                    key="tab4_export_full_btn",
                ):
                    res = export_approved_pack(
                        conn,
                        batch_id=target_bid_arg,
                        statuses=("approved", "pending_review", "identified", "skipped"),
                    )
                    log_event("export_full_report", f"免审批导出批次 {sel_bid} 完整报告 ({res['count']} 条)", out_dir=res["output_dir"])
                    st.success(f"✅ 已生成完整报告包（共 {res['count']} 条，含整套与拆单查价）：`{res['output_dir']}`")
                    st.rerun()

                e3.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                if e3.button(
                    f"✅ 仅导出已审批 ({sel_counts['approved']} 条)",
                    disabled=(sel_counts["approved"] == 0),
                    width="stretch",
                    key="tab4_export_approved_btn",
                ):
                    res = export_approved_pack(
                        conn,
                        batch_id=target_bid_arg,
                        statuses=("approved",),
                    )
                    log_event("export_approved_report", f"导出批次 {sel_bid} 已审批报告 ({res['count']} 条)", out_dir=res["output_dir"])
                    st.success(f"✅ 已生成人工审批结果包（共 {res['count']} 条）：`{res['output_dir']}`")
                    st.rerun()

    st.markdown("#### 🗂️ 历史导出记录（按最新倒序折叠）")
    packs = list_export_packs()
    if not packs:
        st.info("暂无已导出的报告包。点击上方「📊 一键导出完整报告」即可立即生成并下载。")
    else:
        for idx, pk in enumerate(packs):
            newest_tag = " · 最新" if idx == 0 else ""
            cnt_txt = f" ｜ {pk['item_count']} 款商品" if pk["item_count"] is not None else ""
            with st.expander(
                f"📦 `{pk['name']}`{newest_tag}{cnt_txt} ｜ {pk['updated_at']}",
                expanded=(idx == 0),
            ):
                st.caption(f"本地目录：`{pk['path']}`")
                c2, c3, c4 = st.columns(3)
                if pk["report_html"]:
                    c2.download_button(
                        "下载图文报告 (HTML)",
                        data=Path(pk["report_html"]).read_bytes(),
                        file_name=f"{pk['name']}_report.html",
                        mime="text/html",
                        key=f"dl_html_{idx}",
                        width="stretch",
                    )
                if pk["payload_json"]:
                    c3.download_button(
                        "下载自动化数据 (JSON)",
                        data=Path(pk["payload_json"]).read_bytes(),
                        file_name=f"{pk['name']}_automation_payload.json",
                        mime="application/json",
                        key=f"dl_json_{idx}",
                        width="stretch",
                    )
                if pk["csv_file"]:
                    c4.download_button(
                        "下载表格 (CSV)",
                        data=Path(pk["csv_file"]).read_bytes(),
                        file_name=f"{pk['name']}_approved_items.csv",
                        mime="text/csv",
                        key=f"dl_csv_{idx}",
                        width="stretch",
                    )

    galleries = list_char_galleries()
    if galleries:
        st.divider()
        ip_names = {"gakumas": "学园偶像大师", "nijisanji": "彩虹社", "enstars": "偶像梦幻祭", "shinycolors": "闪耀色彩"}
        summary = " · ".join(
            f"{ip_names.get(g['ip_key'], g['ip_key'])}（{g['char_count']} 位角色）"
            for g in galleries
        )
        st.caption(f"✨ 已内置角色视觉增强库：{summary}（由官方预置维护，无需手动训练）")


# ---------------------------------------------------------------------------
# Tab 5: 设置与一键体检 + 实时运行日志
# ---------------------------------------------------------------------------

def render_tab_settings_and_logs() -> None:
    st.subheader("🎨 审核台原图切图框样式（SVG 矢量叠层）")
    cur_style = st.session_state.get("svg_style") or {
        "font_scale": 1.0,
        "stroke_scale": 1.0,
        "box_color": "#00e5ff",
        "main_bg": "#0f172a",
        "main_fg": "#ffe600",
        "show_merged": True,
        "show_labels": True,
    }
    with st.container(border=True):
        s1, s2 = st.columns(2)
        svg_font_scale = s1.slider("原图编号字号倍率", min_value=0.5, max_value=2.2, value=float(cur_style["font_scale"]), step=0.1, key="set_svg_font")
        svg_stroke_scale = s2.slider("原图框线粗细倍率", min_value=0.5, max_value=2.2, value=float(cur_style["stroke_scale"]), step=0.1, key="set_svg_stroke")
        c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1.3, 1.1])
        svg_box_color = c1.color_picker("主框线颜色", value=str(cur_style["box_color"]), key="set_svg_box")
        svg_main_bg = c2.color_picker("原图标签底色", value=str(cur_style["main_bg"]), key="set_svg_bg")
        svg_main_fg = c3.color_picker("原图标签字色", value=str(cur_style["main_fg"]), key="set_svg_fg")
        svg_show_merged = c4.checkbox("显示去重归并虚线框", value=bool(cur_style["show_merged"]), key="set_svg_merged")
        svg_show_labels = c5.checkbox("显示框号标签", value=bool(cur_style["show_labels"]), key="set_svg_labels")
        st.session_state["svg_style"] = {
            "font_scale": svg_font_scale,
            "stroke_scale": svg_stroke_scale,
            "box_color": svg_box_color,
            "main_bg": svg_main_bg,
            "main_fg": svg_main_fg,
            "show_merged": svg_show_merged,
            "show_labels": svg_show_labels,
        }

    st.divider()
    st.subheader("🩺 一键硬件与网络体检")
    if st.button("运行全面体检（GPU / Ollama / 云端 API / 煤炉 / 骏河屋 / 特征库）", type="primary", key="tab5_health_btn"):
        with st.spinner("正在检测本地硬件与外部平台连通性..."):
            st.session_state["health_results"] = run_health_check()

    checks = st.session_state.get("health_results")
    if checks:
        for c in checks:
            icon = {"ok": "🟢", "warn": "🟡", "error": "🔴"}.get(c["status"], "⚪")
            st.markdown(f"- {icon} **{c['name']}**：{c['detail']}")
    else:
        st.caption("点击上方按钮即可一键检测环境状态，结果也会同步记录到运行日志。")

    st.divider()
    st.subheader("⚙️ 系统运行配置（自动保存到 `.env`，支持无独显笔记本轻装模式）")
    env_map = load_env_map()

    col_preset, _ = st.columns([1.2, 2.0])
    if col_preset.button("💻 一键套用「无独显笔记本」轻装预设", key="tab5_laptop_preset"):
        save_env_updates({
            "VISION_PROVIDER": "openai",
            "CROP_BACKEND": "openai",
            "DEDUP_BACKEND": "phash",
        })
        st.success("已切换为无独显轻装预设（云端识图 + 云端切图 + 快速指纹去重），请补填下方接口密钥后保存。")
        st.rerun()

    with st.form("env_settings_form"):
        e1, e2, e3 = st.columns(3)
        vision_provider = e1.selectbox(
            "视觉识图方式 (VISION_PROVIDER)",
            ["auto", "ollama", "openai", "none"],
            index=["auto", "ollama", "openai", "none"].index(env_map.get("VISION_PROVIDER", "auto"))
            if env_map.get("VISION_PROVIDER", "auto") in ("auto", "ollama", "openai", "none")
            else 0,
            format_func=lambda k: VISION_PROVIDER_LABELS.get(k, k),
        )
        crop_backend = e2.selectbox(
            "默认切图方式 (CROP_BACKEND)",
            ["auto", "grounding_dino", "openai", "ollama", "opencv"],
            index=["auto", "grounding_dino", "openai", "ollama", "opencv"].index(env_map.get("CROP_BACKEND", "auto"))
            if env_map.get("CROP_BACKEND", "auto") in ("auto", "grounding_dino", "openai", "ollama", "opencv")
            else 0,
            format_func=lambda k: CROP_BACKEND_LABELS.get(k, k),
        )
        dedup_backend = e3.selectbox(
            "默认去重方式 (DEDUP_BACKEND)",
            ["dinov2", "phash"],
            index=0 if env_map.get("DEDUP_BACKEND", "dinov2") != "phash" else 1,
            format_func=lambda k: DEDUP_BACKEND_LABELS.get(k, k),
        )

        f1, f2, f3 = st.columns(3)
        vision_api_base = f1.text_input(
            "云端识图接口地址 (API Base URL)",
            value=env_map.get("VISION_API_BASE") or env_map.get("LLM_API_BASE") or "https://api.openai.com/v1",
        )
        vision_api_key = f2.text_input(
            "云端识图密钥 (API Key)",
            value=env_map.get("VISION_API_KEY") or env_map.get("LLM_API_KEY") or "",
            type="password",
        )
        vision_model = f3.text_input(
            "云端识图模型名 (Model)",
            value=env_map.get("VISION_MODEL") or "gpt-4o-mini",
        )

        g1, g2 = st.columns(2)
        ollama_url = g1.text_input("本地 Ollama 服务地址", value=env_map.get("OLLAMA_BASE_URL") or "http://localhost:11434")
        local_v_model = g2.text_input("本地 Ollama 视觉模型名", value=env_map.get("LOCAL_VISION_MODEL") or "qwen2.5vl:7b")

        if st.form_submit_button("💾 保存配置到 .env（立即生效）", type="primary"):
            updates = {
                "VISION_PROVIDER": vision_provider,
                "CROP_BACKEND": crop_backend,
                "DEDUP_BACKEND": dedup_backend,
                "VISION_API_BASE": vision_api_base,
                "VISION_API_KEY": vision_api_key,
                "VISION_MODEL": vision_model,
                "CROP_OPENAI_BASE_URL": vision_api_base,
                "CROP_OPENAI_API_KEY": vision_api_key,
                "CROP_OPENAI_MODEL": vision_model,
                "OLLAMA_BASE_URL": ollama_url,
                "LOCAL_VISION_MODEL": local_v_model,
            }
            save_env_updates(updates)
            st.success("已保存到 `.env` 并同步刷新当前环境变量！")

    st.divider()
    st.subheader(f"📜 实时运行日志（`{WORKBENCH_LOG_PATH}`）")
    l1, l2, l3 = st.columns([1.0, 1.0, 1.0])
    if l1.button("🔄 刷新日志", width="stretch", key="tab5_log_refresh"):
        st.rerun()
    if l2.button("🗑️ 清空日志", width="stretch", key="tab5_log_clear"):
        clear_logs()
        st.rerun()
    log_text = read_recent_logs(200)
    l3.download_button(
        "⬇️ 下载完整日志",
        data=log_text.encode("utf-8"),
        file_name="workbench.log",
        mime="text/plain",
        width="stretch",
        key="tab5_log_dl",
    )
    st.code(log_text, language="text")
