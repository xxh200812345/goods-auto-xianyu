"""Streamlit 可视化 Group / Set 审核界面：支持整套出 vs 拆单出对比拍板与一键导出上架包。

启动方式：
    streamlit run src/reviewer/web.py
或通过统一 CLI：
    python -m src.cli review-ui
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path
from statistics import median
from typing import Any

from PIL import Image, ImageOps
from dotenv import load_dotenv
import streamlit as st

from src import models
from src.identifier.confidence import compute_item_confidence
from src.reviewer.exporter import export_approved_pack
from src.reviewer.workbench_ops import log_event
from src.reviewer.workbench_tabs import (
    render_tab_dedup,
    render_tab_gallery_and_reports,
    render_tab_import,
    render_tab_settings_and_logs,
)

ACCURACY_LABELS: dict[str, str] = {
    "unchecked": "未核对",
    "correct": "准确 ✓",
    "edited": "已修正 ✎",
    "wrong": "误识别 ✗",
}
ACCURACY_KEYS = list(ACCURACY_LABELS.keys())

STATUS_LABELS: dict[str, str] = {
    "pending_review": "待审核",
    "all": "全部状态",
    "approved": "已批准上架",
    "identified": "已识别待查价",
    "skipped": "已跳过",
    "raw": "未识别",
}

ITEM_TYPE_LABELS: dict[str, str] = {
    "single": "单品",
    "set_group": "整套/合照",
    "mixed_group": "混合合照",
    "set_child": "子单品",
}

SELL_MODE_LABELS: dict[str, str] = {
    "undecided": "待拍板",
    "single": "单品出",
    "as_set": "整套出",
    "split": "拆单出",
}


def _format_conf_badge(item: dict[str, Any]) -> str:
    conf = item.get("confidence")
    tier = str(item.get("confidence_tier") or "")
    notes = str(item.get("confidence_notes") or "").strip()
    if conf is None:
        return "⚪ 置信度待算"
    pct = int(round(float(conf) * 100))
    icon = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(tier, "⚪")
    return f"{icon} 置信度 {pct}%" + (f"（{notes}）" if notes else "")


def _backfill_missing_confidence(conn, items: list[dict[str, Any]]) -> None:
    for it in items:
        if it.get("confidence") is None and it.get("status") != "raw":
            score, tier, notes = compute_item_confidence(it)
            models.update_item(
                conn,
                it["id"],
                confidence=score,
                confidence_tier=tier,
                confidence_notes=notes,
            )
            it["confidence"] = score
            it["confidence_tier"] = tier
            it["confidence_notes"] = notes


@st.cache_data(show_spinner=False, max_entries=256)
def _load_image_bytes_cached(path_str: str, max_dim: int, rotate_cw: int, mtime_ns: int) -> bytes | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        with Image.open(p) as im:
            oriented = ImageOps.exif_transpose(im)
            deg = int(rotate_cw) % 360
            if deg:
                oriented = oriented.rotate(-deg, expand=True)
            if max_dim > 0 and max(oriented.size) > max_dim:
                oriented.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            if oriented.mode not in ("RGB", "RGBA"):
                oriented = oriented.convert("RGB")
            elif oriented.mode == "RGBA":
                bg = Image.new("RGBA", oriented.size, (255, 255, 255, 255))
                bg.alpha_composite(oriented)
                oriented = bg.convert("RGB")
            buf = io.BytesIO()
            oriented.save(buf, format="JPEG", quality=88)
            return buf.getvalue()
    except Exception:
        return p.read_bytes()


def _load_image_bytes(path_str: str, max_dim: int = 1600, rotate_cw: int = 0) -> bytes | None:
    """读取图片并自动按 EXIF 方向矫正（支持按文件修改时间自动失效缓存与按需顺时针旋转预览）。"""
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        mtime_ns = p.stat().st_mtime_ns
    except Exception:
        mtime_ns = 0
    return _load_image_bytes_cached(path_str, max_dim, int(rotate_cw) % 360, mtime_ns)


def _find_debug_overlay_path(group: dict[str, Any], children: list[dict[str, Any]]) -> Path | None:
    """查找该合照对应的带切图框标质检图（*_debug.jpg），便于人工一眼排查漏切。"""
    img_paths = group.get("image_paths") or []
    if not img_paths:
        return None
    orig_stem = Path(img_paths[0]).stem
    debug_name = f"{orig_stem}_debug.jpg"

    search_dirs: list[Path] = []
    # 1. 从子单品路径反推对应的切图目录
    for ch in children:
        c_imgs = ch.get("image_paths") or []
        if c_imgs:
            cp = Path(c_imgs[0]).parent
            if cp.name == "representatives":
                search_dirs.append(cp.parent.parent)
            search_dirs.append(cp)
            break
    # 2. 按 batch_id / item_id 查找默认切图目录
    batch_id = str(group.get("batch_id") or "").strip()
    if batch_id:
        search_dirs.append(Path("data") / "cropped" / batch_id / f"item_{group['id']}")
        search_dirs.append(Path("data") / "cropped" / batch_id)
    # 3. 兼容已有批处理质检目录
    search_dirs.append(Path("data") / "cropped" / "batch_47_dino")

    for d in search_dirs:
        cand = d / debug_name
        if cand.is_file():
            return cand
    return None


def _find_boxes_json_path(group: dict[str, Any], children: list[dict[str, Any]]) -> Path | None:
    """查找该合照对应的切图坐标 JSON（*_boxes.json），用于渲染无损 SVG 外部矢量叠层。"""
    img_paths = group.get("image_paths") or []
    if not img_paths:
        return None
    orig_stem = Path(img_paths[0]).stem
    boxes_name = f"{orig_stem}_boxes.json"

    search_dirs: list[Path] = []
    for ch in children:
        c_imgs = ch.get("image_paths") or []
        if c_imgs:
            cp = Path(c_imgs[0]).parent
            if cp.name == "representatives":
                search_dirs.append(cp.parent.parent)
            search_dirs.append(cp)
            break
    batch_id = str(group.get("batch_id") or "").strip()
    if batch_id:
        search_dirs.append(Path("data") / "cropped" / batch_id / f"item_{group['id']}")
        search_dirs.append(Path("data") / "cropped" / batch_id)
    search_dirs.append(Path("data") / "cropped" / "batch_47_dino")

    for d in search_dirs:
        cand = d / boxes_name
        if cand.is_file():
            return cand
    return None


def _overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _place_pill(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    pill_w: int,
    pill_h: int,
    img_w: int,
    img_h: int,
    placed: list[tuple[int, int, int, int]],
) -> tuple[int, int]:
    """为编号标签挑选不与已有标签重叠的位置，确保密集切图时每个编号都能清楚辨认。"""
    pad = 6
    candidates = [
        (x1 + pad, y1 + pad),
        (x1, y1 - pill_h - 4),
        (x1 + pad, y2 - pill_h - pad),
        (x2 - pill_w - pad, y1 + pad),
        (x2 - pill_w - pad, y2 - pill_h - pad),
        (x1 + (x2 - x1 - pill_w) // 2, y1 + (y2 - y1 - pill_h) // 2),
        (x1 + pad, y1 + pill_h + pad * 2),
        (x1 + pad, y1 + pill_h * 2 + pad * 3),
    ]
    best_pos = (min(max(4, x1 + pad), max(4, img_w - pill_w - 4)), min(max(4, y1 + pad), max(4, img_h - pill_h - 4)))
    best_cost = 10**18
    for cx, cy in candidates:
        px = min(max(4, cx), max(4, img_w - pill_w - 4))
        py = min(max(4, cy), max(4, img_h - pill_h - 4))
        rect = (px, py, px + pill_w, py + pill_h)
        cost = sum(_overlap_area(rect, r) for r in placed)
        if cost == 0:
            placed.append(rect)
            return px, py
        if cost < best_cost:
            best_cost = cost
            best_pos = (px, py)
    placed.append((best_pos[0], best_pos[1], best_pos[0] + pill_w, best_pos[1] + pill_h))
    return best_pos


def _render_svg_annotated_photo(
    img_path: str,
    boxes_json_path: Path,
    dedup_trace: dict[str, Any],
    *,
    main_bg: str = "#0f172a",
    main_fg: str = "#ffe600",
    box_color: str = "#00e5ff",
    font_scale: float = 1.0,
    stroke_scale: float = 1.0,
    show_merged: bool = True,
    show_labels: bool = True,
    highlight_tag: str | None = None,
    max_dim: int = 1600,
) -> str | None:
    """用外部 HTML 标题栏 + 无损 SVG 矢量叠层渲染切图框标与去重去向，绝不遮挡原图内容。"""
    try:
        meta = json.loads(boxes_json_path.read_text(encoding="utf-8"))
        orig_w = int(meta["width"])
        orig_h = int(meta["height"])
        raw_boxes = meta.get("boxes") or []
        backend = str(meta.get("backend") or "detector")
        rot_cw = int(meta.get("display_rotate_cw") or 0) % 360
    except Exception:
        return None

    # 若在 Step 2 或 Tab 2 中记录了预览旋转角，同步旋转预览图与框坐标（不改动原图文件）
    if rot_cw == 90:
        w, h = orig_h, orig_w
        boxes = [
            {**b, "x1": orig_h - int(b["y2"]), "y1": int(b["x1"]), "x2": orig_h - int(b["y1"]), "y2": int(b["x2"])}
            for b in raw_boxes
        ]
    elif rot_cw == 180:
        w, h = orig_w, orig_h
        boxes = [
            {**b, "x1": orig_w - int(b["x2"]), "y1": orig_h - int(b["y2"]), "x2": orig_w - int(b["x1"]), "y2": orig_h - int(b["y1"])}
            for b in raw_boxes
        ]
    elif rot_cw == 270:
        w, h = orig_h, orig_w
        boxes = [
            {**b, "x1": int(b["y1"]), "y1": orig_w - int(b["x2"]), "x2": int(b["y2"]), "y2": orig_w - int(b["x1"])}
            for b in raw_boxes
        ]
    else:
        w, h = orig_w, orig_h
        boxes = raw_boxes

    img_bytes = _load_image_bytes(img_path, max_dim=max_dim, rotate_cw=rot_cw)
    if not img_bytes or w <= 0 or h <= 0:
        return None
    b64 = base64.b64encode(img_bytes).decode("ascii")

    # 构建 dropped_tag -> target_rep_tag 映射（用于在原图上直接标出 "#01→#03"）
    merged_to: dict[str, str] = {}
    entered_set = set(dedup_trace.get("entered_tags") or [])
    for t_info in (dedup_trace.get("by_rep_name") or {}).values():
        rep_tag = str(t_info.get("rep_tag") or "")
        for dt in t_info.get("dropped_tags") or []:
            merged_to[str(dt)] = rep_tag

    # 按框密度自适应字号与线宽，避免 10+ 密集单品时标签互相覆盖
    b_widths = [max(1, int(b["x2"]) - int(b["x1"])) for b in boxes] or [w // 4]
    b_heights = [max(1, int(b["y2"]) - int(b["y1"])) for b in boxes] or [h // 4]
    med_bw = float(median(b_widths))
    med_bh = float(median(b_heights))

    base_stroke = min(w, h) / 220.0
    stroke_w = max(3, int(round(base_stroke * max(0.5, min(2.5, stroke_scale)))))
    adaptive_font = min(min(w, h) / 28.0, med_bw * 0.22, med_bh * 0.20)
    font_sz = max(24, int(round(adaptive_font * max(0.5, min(2.5, font_scale)))))

    box_elems: list[str] = []
    label_elems: list[str] = []
    placed_pills: list[tuple[int, int, int, int]] = []

    sorted_boxes = sorted(boxes, key=lambda b: (int(b["y1"]), int(b["x1"]), int(b["index"])))
    for b in sorted_boxes:
        idx = int(b["index"])
        tag = f"#{idx:02d}"
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        target_rep = merged_to.get(tag)
        is_merged = target_rep is not None and tag not in entered_set
        if is_merged and not show_merged:
            continue

        is_dimmed = bool(highlight_tag and highlight_tag != tag)
        group_opacity = "0.22" if is_dimmed else "1.0"
        active_sw = stroke_w + (4 if highlight_tag == tag else 0)

        if is_merged:
            label = f"{tag}→{target_rep}"
            tip = f"{label}（去重归并至 {target_rep}）"
            box_elems.append(
                f'<g opacity="{group_opacity}"><title>{tip}</title>'
                f'<rect x="{x1}" y="{y1}" width="{bw}" height="{bh}" fill="none" '
                f'stroke="#ffffff" stroke-width="{active_sw + 3}" stroke-dasharray="{stroke_w * 3},{stroke_w * 2}" opacity="0.85"/>'
                f'<rect x="{x1}" y="{y1}" width="{bw}" height="{bh}" fill="none" '
                f'stroke="#94a3b8" stroke-width="{active_sw}" stroke-dasharray="{stroke_w * 3},{stroke_w * 2}"/>'
                f'</g>'
            )
            pill_bg, pill_fg, pill_bd = "#334155", "#f8fafc", "#cbd5e1"
            cur_font = max(20, int(round(font_sz * 0.85)))
        else:
            label = tag
            tip = f"{tag}（进入检测代表框）"
            cur_box_color = "#ff3b30" if highlight_tag == tag else box_color
            box_elems.append(
                f'<g opacity="{group_opacity}"><title>{tip}</title>'
                f'<rect x="{x1}" y="{y1}" width="{bw}" height="{bh}" fill="none" '
                f'stroke="#ffffff" stroke-width="{active_sw + 4}"/>'
                f'<rect x="{x1}" y="{y1}" width="{bw}" height="{bh}" fill="none" '
                f'stroke="{cur_box_color}" stroke-width="{active_sw}"/>'
                f'</g>'
            )
            pill_bg, pill_fg, pill_bd = main_bg, main_fg, main_fg
            cur_font = font_sz

        if show_labels:
            pill_w = int(len(label) * cur_font * 0.62 + cur_font * 0.65)
            pill_h = int(cur_font * 1.38)
            px, py = _place_pill(x1, y1, x2, y2, pill_w, pill_h, w, h, placed_pills)
            rx = max(6, pill_h // 5)
            label_elems.append(
                f'<g opacity="{group_opacity}"><title>{tip}</title>'
                f'<rect x="{px}" y="{py}" width="{pill_w}" height="{pill_h}" rx="{rx}" '
                f'fill="{pill_bg}" fill-opacity="0.92" stroke="{pill_bd}" stroke-width="{max(2, stroke_w // 2)}"/>'
                f'<text x="{px + pill_w // 2}" y="{py + int(pill_h * 0.74)}" '
                f'text-anchor="middle" font-family="Arial, Microsoft YaHei, sans-serif" '
                f'font-size="{cur_font}" font-weight="700" fill="{pill_fg}">{label}</text>'
                f'</g>'
            )

    entered_cnt = len(entered_set) if entered_set else len(boxes)
    svg_content = "".join(box_elems) + "".join(label_elems)
    return (
        f'<div style="border-radius:10px;overflow:hidden;border:1px solid #475569;background:#0f172a;">'
        f'  <div style="padding:7px 12px;color:#e2e8f0;font-size:13px;font-weight:600;display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;">'
        f'    <span>原图切图框 · 引擎: {backend} · 共 {len(boxes)} 框</span>'
        f'    <span style="color:#94a3b8;">实线=进入检测({entered_cnt}) · 虚线=去重归并</span>'
        f'  </div>'
        f'  <div style="position:relative;width:100%;line-height:0;">'
        f'    <img src="data:image/jpeg;base64,{b64}" style="width:100%;height:auto;display:block;"/>'
        f'    <svg viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid meet" '
        f'         style="position:absolute;inset:0;width:100%;height:100%;pointer-events:auto;">'
        f'      {svg_content}'
        f'    </svg>'
        f'  </div>'
        f'</div>'
    )


_CROP_NUM_RE = re.compile(r"_crop_(\d+)", re.IGNORECASE)


def _crop_tag(filename: str) -> str:
    m = _CROP_NUM_RE.search(filename)
    return f"#{int(m.group(1)):02d}" if m else Path(filename).stem


def _load_group_dedup_trace(group: dict[str, Any], children: list[dict[str, Any]]) -> dict[str, Any]:
    """读取该合照的 _dedup/dedup_manifest.json，还原每个切图编号(#01~#N)的去向：哪些进了检测、哪些被合并。"""
    cand_manifests: list[Path] = []
    for ch in children:
        c_imgs = ch.get("image_paths") or []
        if c_imgs:
            cp = Path(c_imgs[0]).parent
            if cp.name == "representatives":
                cand_manifests.append(cp.parent / "dedup_manifest.json")
            cand_manifests.append(cp / "_dedup" / "dedup_manifest.json")
            break
    batch_id = str(group.get("batch_id") or "").strip()
    if batch_id:
        cand_manifests.append(Path("data") / "cropped" / batch_id / f"item_{group['id']}" / "_dedup" / "dedup_manifest.json")

    manifest_path = next((p for p in cand_manifests if p.is_file()), None)
    if manifest_path is None:
        return {}

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    clusters = data.get("clusters") or []
    by_rep_name: dict[str, dict[str, Any]] = {}
    entered_tags: list[str] = []
    merged_map: list[str] = []
    all_tags: list[str] = []

    for cl in clusters:
        rep_fname = str(cl.get("representative_filename") or Path(str(cl.get("representative") or "")).name)
        rep_tag = _crop_tag(rep_fname)
        entered_tags.append(rep_tag)
        members = cl.get("members") or []
        m_tags: list[str] = []
        for m in members:
            mf = m.get("filename") if isinstance(m, dict) else Path(str(m)).name
            if mf:
                t = _crop_tag(str(mf))
                m_tags.append(t)
                all_tags.append(t)
        m_tags = sorted(set(m_tags))
        dropped = [t for t in m_tags if t != rep_tag]
        if dropped:
            merged_map.append(f"{', '.join(dropped)} → {rep_tag}")
        by_rep_name[rep_fname] = {
            "rep_tag": rep_tag,
            "member_tags": m_tags,
            "dropped_tags": dropped,
            "min_sim": cl.get("min_similarity"),
        }

    return {
        "total_crops": int(data.get("total_crops") or len(set(all_tags))),
        "all_tags": sorted(set(all_tags)),
        "entered_tags": sorted(set(entered_tags)),
        "merged_map": merged_map,
        "by_rep_name": by_rep_name,
    }


def _render_evidence_block(item: dict[str, Any], *, compact: bool = False) -> None:
    """在审核卡片中展示煤炉以图搜图 Top-3 参考链接与角色特征库匹配依据，方便人工 1 秒核对。"""
    cands = item.get("raw_candidates") or []
    mercari_hits: list[dict[str, Any]] = []
    char_hits: list[dict[str, Any]] = []
    for c in cands:
        if not isinstance(c, dict):
            continue
        src = str(c.get("source") or "")
        if src == "char_gallery" and isinstance(c.get("matches"), list):
            char_hits = c["matches"][:3]
        elif (src in ("mercari_image_search", "google_lens") or c.get("link")) and c.get("title"):
            mercari_hits.append(c)

    if not mercari_hits and not char_hits:
        return

    lines: list[str] = []
    if char_hits:
        tags = [
            f"`{m.get('canonical_cn') or m.get('canonical_jp')}` ({round(float(m.get('similarity', 0)) * 100)}%)"
            for m in char_hits[:2]
        ]
        lines.append("**角色特征库 Top-2**：" + " / ".join(tags))

    if mercari_hits:
        for idx, h in enumerate(mercari_hits[:3], start=1):
            title = str(h.get("title") or "").replace("[", "(").replace("]", ")")[:48]
            link = str(h.get("link") or h.get("url") or "").strip()
            price_jpy = h.get("price_jpy")
            sold_tag = "已售" if h.get("is_sold") else "在售"
            price_txt = f"¥{int(round(float(price_jpy))):,} JPY ({sold_tag})" if price_jpy else sold_tag
            if link:
                lines.append(f"{idx}. [{title}]({link}) — `{price_txt}`")
            else:
                lines.append(f"{idx}. {title} — `{price_txt}`")

    if compact:
        with st.expander("查看煤炉搜图 Top-3 参考依据", expanded=False):
            st.markdown("\n".join(lines))
    else:
        st.markdown("\n".join(lines))


def _render_single_card(conn, item: dict[str, Any]) -> None:
    iid = item["id"]
    with st.container(border=True):
        c_img, c_info = st.columns([1, 2.2])
        with c_img:
            img_paths = item.get("image_paths") or []
            if img_paths:
                data = _load_image_bytes(img_paths[0])
                if data:
                    st.image(data, width="stretch")
            st.caption(
                f"编号 #{iid} | 状态: `{STATUS_LABELS.get(item['status'], item['status'])}` | "
                f"条形码(JAN): `{item.get('jan_code') or '-'}`"
            )
            st.caption(_format_conf_badge(item))

        with c_info:
            r1, r2, r3, r4 = st.columns(4)
            ip_val = r1.text_input("作品/企划 (IP)", value=item.get("ip_name") or "", key=f"ip_{iid}")
            series_val = r2.text_input("柄名/系列", value=item.get("series_name") or "", key=f"series_{iid}")
            char_val = r3.text_input("角色", value=item.get("character_name") or "", key=f"char_{iid}")
            cat_val = r4.text_input("品类", value=item.get("category") or "", key=f"cat_{iid}")

            title_val = st.text_input("闲鱼标题（≤30字）", value=item.get("title") or "", max_chars=30, key=f"title_{iid}")
            desc_val = st.text_area("闲鱼描述", value=item.get("description") or "", height=88, key=f"desc_{iid}")

            ref_txt = (
                f"参考区间 ¥{item['ref_price_min']} ~ ¥{item['ref_price_max']} | 建议价 ¥{item['suggested_price']}"
                if item.get("ref_price_min") is not None
                else "暂无参考价"
            )
            st.info(ref_txt)
            _render_evidence_block(item, compact=True)

            default_price = float(item.get("final_price") or item.get("suggested_price") or 0.0)
            default_qty = max(1, int(item.get("quantity") or 1))
            cur_acc = str(item.get("accuracy_check") or "unchecked")
            if cur_acc not in ACCURACY_KEYS:
                cur_acc = "unchecked"
            q_col, p_col, acc_col = st.columns([0.8, 1.1, 1.1])
            qty_val = int(q_col.number_input("数量", min_value=1, step=1, value=default_qty, key=f"qty_{iid}"))
            final_price = p_col.number_input("最终单价 (RMB)", min_value=0.0, step=1.0, value=default_price, key=f"price_{iid}")
            acc_val = acc_col.selectbox(
                "准确度打卡",
                ACCURACY_KEYS,
                index=ACCURACY_KEYS.index(cur_acc),
                format_func=lambda k: ACCURACY_LABELS[k],
                key=f"acc_{iid}",
            )
            s_old = {
                "ip_name": item.get("ip_name") or "",
                "series_name": item.get("series_name") or "",
                "character_name": item.get("character_name") or "",
                "category": item.get("category") or "",
                "title": item.get("title") or "",
                "description": item.get("description") or "",
                "quantity": default_qty,
                "final_price": float(default_price),
                "accuracy_check": cur_acc,
            }
            s_new = {
                "ip_name": ip_val,
                "series_name": series_val,
                "character_name": char_val,
                "category": cat_val,
                "title": title_val[:30],
                "description": desc_val,
                "quantity": qty_val,
                "final_price": float(final_price),
                "accuracy_check": acc_val,
            }
            s_originals = _save_item_with_diff(conn, item, s_old, s_new)
            _render_edit_diff_caption(s_originals, s_new)


FIELD_LABELS_CN: dict[str, str] = {
    "ip_name": "作品(IP)",
    "series_name": "柄名/系列",
    "character_name": "角色",
    "category": "品类",
    "title": "标题",
    "description": "描述",
    "quantity": "数量",
    "final_price": "价格",
    "accuracy_check": "准确度",
}


def _get_edit_originals(item: dict[str, Any]) -> dict[str, Any]:
    for c in (item.get("raw_candidates") or []):
        if isinstance(c, dict) and c.get("source") == "edit_history" and isinstance(c.get("originals"), dict):
            return dict(c["originals"])
    return {}


def _save_item_with_diff(
    conn,
    item: dict[str, Any],
    old_values: dict[str, Any],
    new_values: dict[str, Any],
    extra_updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """自动保存修改并在 raw_candidates 中持久记录各字段的首次原始值，便于在输入框附近展示「修改前 → 修改后」。"""
    originals = _get_edit_originals(item)
    changed_any = False
    for k, new_v in new_values.items():
        old_v = old_values.get(k)
        is_diff = (
            abs(float(new_v) - float(old_v)) > 1e-6
            if isinstance(new_v, (int, float)) and isinstance(old_v, (int, float))
            else (new_v != old_v)
        )
        if is_diff:
            changed_any = True
            if k not in originals:
                originals[k] = old_v
            # 若改回原始值，则清除该字段的修改记录
            orig_v = originals.get(k)
            is_back = (
                abs(float(new_v) - float(orig_v)) <= 1e-6
                if isinstance(new_v, (int, float)) and isinstance(orig_v, (int, float))
                else (new_v == orig_v)
            )
            if is_back:
                originals.pop(k, None)

    if not changed_any and not extra_updates:
        return originals

    cands = [
        c for c in (item.get("raw_candidates") or [])
        if not (isinstance(c, dict) and c.get("source") == "edit_history")
    ]
    if originals:
        cands.append({"source": "edit_history", "originals": originals})

    updates: dict[str, Any] = {**new_values, **(extra_updates or {}), "raw_candidates": cands or None}
    if originals and "accuracy_check" not in updates:
        updates["accuracy_check"] = "edited"
    models.update_item(conn, item["id"], **updates)
    item.update(updates)
    log_event("auto_save", f"自动保存 #{item['id']} 修改", fields=",".join(sorted(originals.keys())))
    return originals


def _render_edit_diff_caption(originals: dict[str, Any], current: dict[str, Any]) -> None:
    """在输入框下方直接展示醒目的「修改前 → 修改后」明细条。"""
    if not originals:
        return
    segs: list[str] = []
    for k, orig_v in originals.items():
        cur_v = current.get(k)
        label = FIELD_LABELS_CN.get(k, k)
        if k == "final_price":
            o_txt = f"¥{float(orig_v):.1f}" if orig_v is not None else "无"
            c_txt = f"¥{float(cur_v):.1f}" if cur_v is not None else "无"
        elif k == "accuracy_check":
            o_txt = ACCURACY_LABELS.get(str(orig_v or ""), str(orig_v or "未核对"))
            c_txt = ACCURACY_LABELS.get(str(cur_v or ""), str(cur_v or "未核对"))
        else:
            o_txt = str(orig_v) if str(orig_v or "").strip() else "(空)"
            c_txt = str(cur_v) if str(cur_v or "").strip() else "(空)"
        segs.append(
            f'<span style="margin-right:12px;">{label}：'
            f'<span style="text-decoration:line-through;opacity:0.75;">{o_txt}</span> → '
            f'<strong style="color:#fbbf24;">{c_txt}</strong></span>'
        )
    if segs:
        st.markdown(
            f'<div style="background:rgba(245,158,11,0.14);border-left:3px solid #f59e0b;'
            f'padding:6px 10px;border-radius:6px;font-size:13px;margin:4px 0 8px;">'
            f'✎ <strong>已自动保存修改</strong> ｜ {"".join(segs)}</div>',
            unsafe_allow_html=True,
        )


def _badge_html(
    text: str,
    bg: str,
    fg: str = "#111827",
    font_px: int = 15,
    border: str | None = None,
) -> str:
    bdr = f"border:1px solid {border};" if border else ""
    return (
        f'<span style="display:inline-block;background:{bg};color:{fg};{bdr}'
        f'font-size:{font_px}px;font-weight:600;padding:2px 9px;border-radius:6px;'
        f'margin:0 6px 4px 0;line-height:1.4;vertical-align:middle;">{text}</span>'
    )


@st.dialog("原图与切图框标 · 放大核对", width="large")
def _show_group_zoom_dialog(
    gid: int,
    title: str,
    img_path: str,
    boxes_path: Path | None,
    debug_path: Path | None,
    dedup_trace: dict[str, Any],
    s_cfg: dict[str, Any],
) -> None:
    st.markdown(f"**合照组 #{gid}** — {title or '(未命名合照)'}")
    c1, c2 = st.columns([1.2, 1.8])
    dlg_show_boxes = c1.toggle("显示切图框标（关闭可对照纯原图）", value=True, key=f"dlg_show_{gid}")
    all_tags: list[str] = []
    if boxes_path is not None and boxes_path.is_file():
        try:
            meta = json.loads(boxes_path.read_text(encoding="utf-8"))
            all_tags = [f"#{int(b['index']):02d}" for b in (meta.get("boxes") or [])]
        except Exception:
            all_tags = []
    highlight_choice = c2.selectbox(
        "聚焦单个框号（其余自动变淡）",
        ["全部显示"] + all_tags,
        key=f"dlg_hl_{gid}",
        disabled=(not dlg_show_boxes or not all_tags),
    )
    hl_tag = None if highlight_choice == "全部显示" else highlight_choice

    if dlg_show_boxes and boxes_path is not None:
        svg_html = _render_svg_annotated_photo(
            img_path,
            boxes_path,
            dedup_trace,
            main_bg=str(s_cfg["main_bg"]),
            main_fg=str(s_cfg["main_fg"]),
            box_color=str(s_cfg.get("box_color", "#00e5ff")),
            font_scale=float(s_cfg["font_scale"]),
            stroke_scale=float(s_cfg["stroke_scale"]),
            show_merged=bool(s_cfg.get("show_merged", True)),
            show_labels=bool(s_cfg.get("show_labels", True)),
            highlight_tag=hl_tag,
            max_dim=2000,
        )
        if svg_html:
            st.markdown(svg_html, unsafe_allow_html=True)
            return

    disp = str(debug_path) if (dlg_show_boxes and debug_path is not None) else img_path
    data = _load_image_bytes(disp, max_dim=2000)
    if data:
        st.image(data, width="stretch")


def _render_group_card(
    conn,
    group: dict[str, Any],
    children: list[dict[str, Any]],
    *,
    tier_filter: str = "all",
    svg_style: dict[str, Any] | None = None,
) -> None:
    s_cfg = svg_style or {
        "font_scale": 1.0,
        "stroke_scale": 1.0,
        "box_color": "#00e5ff",
        "main_bg": "#0f172a",
        "main_fg": "#ffe600",
        "show_merged": True,
        "show_labels": True,
    }
    # 网页卡片内文字徽章保持固定清爽规范，侧边栏样式仅控制原图 SVG 叠层
    font_px = 14
    main_bg = "#0f172a"
    main_fg = "#ffe600"
    gid = group["id"]
    total_pieces = sum(max(1, int(c.get("quantity") or 1)) for c in children)
    child_sum = round(
        sum(float(c.get("suggested_price") or 0.0) * max(1, int(c.get("quantity") or 1)) for c in children),
        1,
    )
    set_price = float(group.get("final_price") or group.get("suggested_price") or child_sum or 0.0)

    with st.container(border=True):
        type_cn = ITEM_TYPE_LABELS.get(str(group.get("item_type") or ""), str(group.get("item_type") or "合照"))
        st.subheader(
            f"合照组 #{gid} [{type_cn}] — {group.get('title') or '(未命名合照)'} "
            f"（去重后 {len(children)} 款 / 共 {total_pieces} 件）"
        )
        c_img, c_meta = st.columns([1.45, 1.55])
        with c_img:
            img_paths = group.get("image_paths") or []
            debug_path = _find_debug_overlay_path(group, children)
            boxes_path = _find_boxes_json_path(group, children)
            dedup_trace = _load_group_dedup_trace(group, children)

            ctl_l, ctl_r = st.columns([1.15, 1.0])
            show_boxes = False
            if boxes_path is not None or debug_path is not None:
                show_boxes = ctl_l.checkbox("显示切图框标（排查漏切）", value=True, key=f"dbg_{gid}")
            if img_paths:
                if ctl_r.button("🔍 放大核对原图", key=f"zoom_{gid}", width="stretch"):
                    _show_group_zoom_dialog(
                        gid,
                        str(group.get("title") or ""),
                        img_paths[0],
                        boxes_path,
                        debug_path,
                        dedup_trace,
                        s_cfg,
                    )

            rendered_svg = False
            if show_boxes and boxes_path is not None and img_paths:
                svg_html = _render_svg_annotated_photo(
                    img_paths[0],
                    boxes_path,
                    dedup_trace,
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

            if not rendered_svg:
                display_path = str(debug_path) if (show_boxes and debug_path is not None) else (img_paths[0] if img_paths else "")
                if display_path:
                    data = _load_image_bytes(display_path, max_dim=1400)
                    if data:
                        st.image(data, width="stretch")
                if show_boxes and boxes_path is None and debug_path is not None:
                    st.caption("⚠️ 当前组缺少切图坐标文件（*_boxes.json），暂退回静态质检图（侧边栏框标样式不会生效）")
            st.caption(
                f"状态: `{STATUS_LABELS.get(group['status'], group['status'])}` | "
                f"当前决策: `{SELL_MODE_LABELS.get(str(group.get('sell_mode') or 'undecided'), group.get('sell_mode'))}`"
            )
            if dedup_trace:
                entered_badges = "".join(_badge_html(t, main_bg, main_fg, font_px) for t in dedup_trace["entered_tags"])
                if dedup_trace["merged_map"]:
                    merged_badges = "".join(
                        _badge_html(m, "#f1f5f9", "#334155", max(12, font_px - 1), border="#cbd5e1")
                        for m in dedup_trace["merged_map"]
                    )
                else:
                    merged_badges = _badge_html("无合并（全部独立）", "#f8fafc", "#64748b", max(12, font_px - 1), border="#e2e8f0")
                st.markdown(
                    f'<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:10px 12px;margin-top:6px;">'
                    f'<div style="font-size:{font_px}px;font-weight:700;color:#0f172a;margin-bottom:6px;">切图去向追踪（共 {dedup_trace["total_crops"]} 框）</div>'
                    f'<div style="margin-bottom:6px;"><span style="font-size:{max(12, font_px - 1)}px;color:#475569;margin-right:6px;">进入检测</span>{entered_badges}</div>'
                    f'<div><span style="font-size:{max(12, font_px - 1)}px;color:#475569;margin-right:6px;">去重归并</span>{merged_badges}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            elif debug_path is not None and show_boxes:
                st.caption("绿框为已自动切出区域，若桌面有未框中物品即为漏切")

        with c_meta:
            m1, m2, m3 = st.columns(3)
            m1.metric("整套出建议价", f"¥{group.get('suggested_price') or '-'}")
            m2.metric(f"拆单合计建议价 ({total_pieces}件)", f"¥{child_sum}" if child_sum > 0 else "-")
            diff = round(child_sum - float(group.get("suggested_price") or 0.0), 1) if (child_sum and group.get("suggested_price")) else 0.0
            m3.metric("拆单 - 整套差价", f"{diff:+.1f} 元" if diff else "-")

            r1, r2, r3 = st.columns(3)
            g_ip = r1.text_input("作品/企划 (IP)", value=group.get("ip_name") or "", key=f"g_ip_{gid}")
            g_series = r2.text_input("柄名/系列", value=group.get("series_name") or "", key=f"g_series_{gid}")
            g_title = r3.text_input("整套闲鱼标题", value=group.get("title") or "", max_chars=30, key=f"g_title_{gid}")

            g_price = st.number_input("整套最终价 (RMB)", min_value=0.0, step=1.0, value=set_price, key=f"g_price_{gid}")

            # 自动即时保存合照组字段修改，并在下方直接展示「修改前 → 修改后」
            g_old = {
                "ip_name": group.get("ip_name") or "",
                "series_name": group.get("series_name") or "",
                "title": group.get("title") or "",
                "final_price": float(set_price),
            }
            g_new = {
                "ip_name": g_ip,
                "series_name": g_series,
                "title": g_title[:30],
                "final_price": float(g_price),
            }
            g_originals = _save_item_with_diff(conn, group, g_old, g_new)
            _render_edit_diff_caption(g_originals, g_new)

        # 展开子单品供用户逐个微调与核对
        child_edits: dict[int, dict[str, Any]] = {}

        # 低置信子单品优先排在前面，并严格按侧边栏置信度筛选显示子单品
        sorted_children = sorted(children, key=lambda c: float(c.get("confidence") if c.get("confidence") is not None else 0.5))
        visible_children = (
            [c for c in sorted_children if c.get("confidence_tier") == tier_filter]
            if tier_filter != "all"
            else sorted_children
        )
        exp_label = (
            f"查看 / 勾选子单品明细（当前筛选 {len(visible_children)} / 共 {len(children)} 款 · {total_pieces} 件）"
            if tier_filter != "all"
            else f"查看 / 勾选子单品明细（{len(children)} 款 / 共 {total_pieces} 件）"
        )
        with st.expander(exp_label, expanded=True):
            if not visible_children:
                st.caption("该组合下暂无符合当前置信度筛选条件的子单品。")
            for ch in visible_children:
                cid = ch["id"]
                c_imgs = ch.get("image_paths") or []
                parts: list[str] = [
                    f'<span style="font-size:{font_px}px;font-weight:700;color:inherit;margin-right:8px;">子项 #{cid}</span>'
                ]
                if c_imgs:
                    fname = Path(c_imgs[0]).name
                    t_info = (dedup_trace.get("by_rep_name") or {}).get(fname)
                    if t_info:
                        parts.append(_badge_html(f"原图框 {t_info['rep_tag']}", main_bg, main_fg, font_px))
                        if t_info["dropped_tags"]:
                            parts.append(
                                _badge_html(
                                    f"归并 {' '.join(t_info['dropped_tags'])} · 相似度≥{t_info['min_sim']}",
                                    "#f1f5f9",
                                    "#334155",
                                    max(12, font_px - 1),
                                    border="#cbd5e1",
                                )
                            )
                        else:
                            parts.append(_badge_html("独立", "#f8fafc", "#64748b", max(12, font_px - 1), border="#e2e8f0"))
                    else:
                        parts.append(_badge_html(f"原图框 {_crop_tag(fname)}", main_bg, main_fg, font_px))

                # 语义色严格只留给置信度（柔和浅底 + 深色文字，克制清爽不杂乱）
                tier = str(ch.get("confidence_tier") or "")
                tier_palette = {
                    "high": ("#dcfce7", "#166534", "#bbf7d0"),
                    "medium": ("#fef3c7", "#92400e", "#fde68a"),
                    "low": ("#fee2e2", "#991b1b", "#fecaca"),
                }
                t_bg, t_fg, t_bd = tier_palette.get(tier, ("#f1f5f9", "#475569", "#e2e8f0"))
                parts.append(_badge_html(_format_conf_badge(ch), t_bg, t_fg, max(12, font_px - 1), border=t_bd))
                st.markdown(f'<div style="margin:6px 0 4px;">{"".join(parts)}</div>', unsafe_allow_html=True)
                cc2, cc3, cc4, cc5, cc6, cc7 = st.columns([0.75, 1.25, 1.8, 0.65, 0.9, 1.0])
                if c_imgs:
                    c_bytes = _load_image_bytes(c_imgs[0], max_dim=640)
                    if c_bytes:
                        cc2.image(c_bytes, width="stretch")
                c_char = cc3.text_input("角色", value=ch.get("character_name") or "", key=f"c_char_{cid}")
                c_title = cc4.text_input("单品标题", value=ch.get("title") or "", max_chars=30, key=f"c_title_{cid}")
                c_qty = int(
                    cc5.number_input("数量", min_value=1, step=1, value=max(1, int(ch.get("quantity") or 1)), key=f"c_qty_{cid}")
                )
                c_default_p = float(ch.get("final_price") or ch.get("suggested_price") or 0.0)
                c_price = cc6.number_input("单价", min_value=0.0, step=1.0, value=c_default_p, key=f"c_price_{cid}")
                c_cur_acc = str(ch.get("accuracy_check") or "unchecked")
                if c_cur_acc not in ACCURACY_KEYS:
                    c_cur_acc = "unchecked"
                c_acc = cc7.selectbox(
                    "准确度",
                    ACCURACY_KEYS,
                    index=ACCURACY_KEYS.index(c_cur_acc),
                    format_func=lambda k: ACCURACY_LABELS[k],
                    key=f"c_acc_{cid}",
                )
                # 自动即时保存子单品字段修改，并在下方直接展示「修改前 → 修改后」
                c_old = {
                    "character_name": ch.get("character_name") or "",
                    "title": ch.get("title") or "",
                    "quantity": max(1, int(ch.get("quantity") or 1)),
                    "final_price": float(c_default_p),
                    "accuracy_check": c_cur_acc,
                }
                c_new = {
                    "character_name": c_char,
                    "title": c_title[:30],
                    "quantity": c_qty,
                    "final_price": float(c_price),
                    "accuracy_check": c_acc,
                }
                c_originals = _save_item_with_diff(conn, ch, c_old, c_new)
                _render_edit_diff_caption(c_originals, c_new)
                _render_evidence_block(ch, compact=True)


def _discover_local_dbs(default_db: str) -> list[str]:
    found = [str(p) for p in sorted(Path("data").glob("*.db"))] if Path("data").is_dir() else []
    if default_db and default_db not in found:
        found.insert(0, default_db)
    return found or [str(models.DEFAULT_DB_PATH)]


def _render_review_desk(
    conn,
    *,
    status_filter: str,
    tier_filter: str,
    low_first: bool,
    svg_style: dict[str, Any],
) -> None:
    top_items = models.list_top_level_items(conn, None if status_filter == "all" else status_filter)
    if tier_filter != "all":
        filtered_tops: list[dict[str, Any]] = []
        for it in top_items:
            ch_list = models.list_children(conn, it["id"])
            if it.get("confidence_tier") == tier_filter or any(c.get("confidence_tier") == tier_filter for c in ch_list):
                filtered_tops.append(it)
        top_items = filtered_tops

    if not top_items:
        id_cnt = len(models.list_items(conn, "identified")) if status_filter == "pending_review" else 0
        extra_tip = (
            f"（检测到库中有 **{id_cnt}** 条「已识别待查价」商品：可在左侧把「筛选商品状态」切为「已识别待查价」直接预览，或回 Tab 1 执行第 4 步查价）"
            if id_cnt > 0
            else "可先到「📥 ① 导入与识别切图」导入照片，或在侧边栏切换数据库。"
        )
        st.info(f"当前筛选（{STATUS_LABELS.get(status_filter, status_filter)} / {tier_filter}）下暂无商品。{extra_tip}")
        return

    # 按批次（每一次导入）聚合，最新批次排在最前且默认展开，历史批次默认折叠
    batches: dict[str, list[dict[str, Any]]] = {}
    for it in top_items:
        bid = str(it.get("batch_id") or "").strip() or "(未分批次)"
        batches.setdefault(bid, []).append(it)

    sorted_batches = sorted(
        batches.items(),
        key=lambda kv: max(int(x["id"]) for x in kv[1]),
        reverse=True,
    )

    def _min_conf(it: dict[str, Any]) -> float:
        chs = models.list_children(conn, it["id"])
        vals = [float(it.get("confidence") if it.get("confidence") is not None else 0.5)]
        vals.extend(float(c.get("confidence") if c.get("confidence") is not None else 0.5) for c in chs)
        return min(vals)

    # 仅渲染当前选中的批次（默认最新批次），避免历史多批次全部重绘导致页面卡顿
    batch_keys = [bid for bid, _ in sorted_batches]
    batch_map = dict(sorted_batches)

    def _fmt_rev_batch(b: str) -> str:
        items_b = batch_map[b]
        tag = " · 最新" if b == batch_keys[0] else ""
        ids_p = " / ".join(f"#{x['id']}" for x in items_b[:6]) + (f" …等{len(items_b)}项" if len(items_b) > 6 else "")
        return f"📦 {b}{tag} ｜ 含 {len(items_b)} 项（{ids_p}）"

    bc, pc = st.columns([2.4, 1.0])
    sel_rev_batch = bc.selectbox(
        "选择要审核的批次（按最新倒序）",
        batch_keys,
        index=0,
        format_func=_fmt_rev_batch,
        key="tab3_selected_batch",
    )
    b_items = list(batch_map[sel_rev_batch])
    if low_first:
        b_items.sort(key=_min_conf)
    else:
        b_items.sort(key=lambda x: int(x["id"]))

    page_size = 5
    total_pages = max(1, (len(b_items) + page_size - 1) // page_size)
    cur_page = int(
        pc.number_input(
            f"页码（共 {total_pages} 页 · 每页 {page_size} 项）",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1,
            key=f"tab3_page_{sel_rev_batch}",
        )
    )
    page_items = b_items[(cur_page - 1) * page_size : cur_page * page_size]

    for item in page_items:
        children = models.list_children(conn, item["id"])
        if children:
            _render_group_card(conn, item, children, tier_filter=tier_filter, svg_style=svg_style)
        else:
            _render_single_card(conn, item)


def main() -> None:
    load_dotenv(override=False)
    st.set_page_config(page_title="谷子一站式工作台 · 切图/去重/审核/导出", layout="wide")
    st.title("谷子识别查价 · 一站式可视化工作台")

    default_db = os.getenv("GOODS_DB_PATH") or str(models.DEFAULT_DB_PATH)
    known_dbs = _discover_local_dbs(default_db)
    with st.sidebar:
        st.markdown("### 🗄️ 当前工作库")
        quick_db = st.selectbox(
            "快速切换已有数据库",
            known_dbs + ["自定义路径..."],
            index=known_dbs.index(default_db) if default_db in known_dbs else 0,
            format_func=lambda p: Path(p).name if p != "自定义路径..." else p,
            key="sidebar_quick_db",
        )
        if quick_db == "自定义路径...":
            db_path = st.text_input("SQLite 数据库路径", value=default_db, key="sidebar_custom_db")
        else:
            db_path = quick_db

        st.divider()
        st.markdown("### 🔍 审核台筛选")
        status_filter = st.selectbox(
            "筛选商品状态",
            ["all", "pending_review", "identified", "approved", "skipped", "raw"],
            format_func=lambda k: STATUS_LABELS.get(k, k),
        )
        tier_filter = st.selectbox("按置信度筛选", ["all", "low", "medium", "high"], format_func=lambda k: {"all": "全部置信度", "low": "🔴 仅看低置信 (<55%)", "medium": "🟡 仅看中置信 (55~79%)", "high": "🟢 仅看高置信 (≥80%)"}[k])
        low_first = st.checkbox("低置信度优先置顶", value=True)
        st.caption("🎨 原图框标样式可在顶部「⚙️ ⑤ 设置与一键体检」中调整")

    svg_style = st.session_state.get("svg_style") or {
        "font_scale": 1.0,
        "stroke_scale": 1.0,
        "box_color": "#00e5ff",
        "main_bg": "#0f172a",
        "main_fg": "#ffe600",
        "show_merged": True,
        "show_labels": True,
    }

    conn = models.connect(db_path)
    try:
        all_items = models.list_items(conn)
        _backfill_missing_confidence(conn, all_items)

        pending_cnt = sum(1 for x in all_items if x["status"] == "pending_review")
        approved_cnt = sum(1 for x in all_items if x["status"] == "approved")
        skipped_cnt = sum(1 for x in all_items if x["status"] == "skipped")

        high_cnt = sum(1 for x in all_items if x.get("confidence_tier") == "high")
        med_cnt = sum(1 for x in all_items if x.get("confidence_tier") == "medium")
        low_cnt = sum(1 for x in all_items if x.get("confidence_tier") == "low")

        checked_items = [x for x in all_items if x.get("accuracy_check") in ("correct", "edited", "wrong")]
        correct_cnt = sum(1 for x in checked_items if x.get("accuracy_check") == "correct")
        acc_rate = f"{round(correct_cnt / len(checked_items) * 100, 1)}%" if checked_items else "待核对"

        high_pending_singles = [
            x for x in all_items
            if x["status"] == "pending_review"
            and x.get("confidence_tier") == "high"
            and x.get("item_type") in ("single", "set_child")
        ]

        with st.sidebar:
            st.divider()
            c1, c2, c3 = st.columns(3)
            c1.metric("待审", pending_cnt)
            c2.metric("已批", approved_cnt)
            c3.metric("跳过", skipped_cnt)
            st.caption(f"置信分布：🟢 {high_cnt} | 🟡 {med_cnt} | 🔴 {low_cnt}")
            st.metric("人工复核准确率", acc_rate, help=f"已核对 {len(checked_items)} 条，其中直接准确 {correct_cnt} 条")
            st.divider()
            if st.button(
                f"一键批准全部高置信单品 ({len(high_pending_singles)})",
                width="stretch",
                disabled=(len(high_pending_singles) == 0),
            ):
                for x in high_pending_singles:
                    fp = x.get("final_price") if x.get("final_price") is not None else x.get("suggested_price")
                    models.transition(
                        conn,
                        x["id"],
                        "approved",
                        final_price=fp,
                        accuracy_check="correct" if (x.get("accuracy_check") or "unchecked") == "unchecked" else x["accuracy_check"],
                    )
                log_event("batch_approve", f"一键批准高置信单品 {len(high_pending_singles)} 件", db=db_path)
                st.success(f"已批量批准 {len(high_pending_singles)} 件高置信单品")
                st.rerun()

            exportable_cnt = approved_cnt if approved_cnt > 0 else pending_cnt
            export_label = (
                f"导出已审批报告包 ({approved_cnt})"
                if approved_cnt > 0
                else f"直接导出待审完整报告 ({pending_cnt})"
            )
            if st.button(export_label, type="primary", width="stretch", disabled=(exportable_cnt == 0)):
                target_statuses = ("approved",) if approved_cnt > 0 else ("approved", "pending_review", "identified", "skipped")
                res = export_approved_pack(conn, statuses=target_statuses)
                log_event("export_pack", f"导出 {res['count']} 款商品", out_dir=res["output_dir"], statuses=",".join(target_statuses))
                st.success(
                    f"已导出 {res['count']} 款商品：\n"
                    f"- 报告：`{res['report_html_path']}`\n"
                    f"- 自动化文件：`{res['automation_json_path']}`"
                )

        nav_pages = [
            "📥 ① 导入与识别切图",
            "🧩 ② 切图与去重总览",
            f"✅ ③ 审核与导出台 ({pending_cnt})",
            "📦 ④ 导出报告中心",
            "⚙️ ⑤ 设置与一键体检",
        ]
        if "active_nav_idx" not in st.session_state:
            st.session_state["active_nav_idx"] = 0
        active_idx = st.radio(
            "功能页切换",
            range(len(nav_pages)),
            format_func=lambda i: nav_pages[i],
            horizontal=True,
            label_visibility="collapsed",
            key="active_nav_idx",
        )
        st.divider()

        if active_idx == 0:
            render_tab_import(db_path, conn, load_img_fn=_load_image_bytes)
        elif active_idx == 1:
            render_tab_dedup(
                conn,
                _load_image_bytes,
                render_svg_fn=_render_svg_annotated_photo,
                find_boxes_fn=_find_boxes_json_path,
                load_trace_fn=_load_group_dedup_trace,
                svg_style=svg_style,
            )
        elif active_idx == 2:
            _render_review_desk(
                conn,
                status_filter=status_filter,
                tier_filter=tier_filter,
                low_first=low_first,
                svg_style=svg_style,
            )
        elif active_idx == 3:
            render_tab_gallery_and_reports(conn)
        elif active_idx == 4:
            render_tab_settings_and_logs()
    finally:
        conn.close()


if __name__ == "__main__":
    main()
