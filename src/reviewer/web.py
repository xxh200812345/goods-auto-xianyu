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
from typing import Any

from PIL import Image, ImageOps
import streamlit as st

from src import models
from src.identifier.confidence import compute_item_confidence
from src.reviewer.exporter import export_approved_pack

ACCURACY_LABELS: dict[str, str] = {
    "unchecked": "未核对",
    "correct": "准确 ✓",
    "edited": "已修正 ✎",
    "wrong": "误识别 ✗",
}
ACCURACY_KEYS = list(ACCURACY_LABELS.keys())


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


def _load_image_bytes(path_str: str) -> bytes | None:
    """读取图片并自动按 EXIF 方向矫正，确保竖拍/手机原图在审核台里方向正确。"""
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        with Image.open(p) as im:
            oriented = ImageOps.exif_transpose(im)
            if oriented.mode not in ("RGB", "RGBA"):
                oriented = oriented.convert("RGB")
            elif oriented.mode == "RGBA":
                bg = Image.new("RGBA", oriented.size, (255, 255, 255, 255))
                bg.alpha_composite(oriented)
                oriented = bg.convert("RGB")
            buf = io.BytesIO()
            oriented.save(buf, format="JPEG", quality=90)
            return buf.getvalue()
    except Exception:
        return p.read_bytes()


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


def _render_svg_annotated_photo(
    img_path: str,
    boxes_json_path: Path,
    dedup_trace: dict[str, Any],
    *,
    main_bg: str = "#0f172a",
    main_fg: str = "#ffe600",
    font_scale: float = 1.0,
    stroke_scale: float = 1.0,
) -> str | None:
    """用外部 HTML 标题栏 + 无损 SVG 矢量叠层渲染切图框标与去重去向，绝不遮挡原图内容。"""
    try:
        meta = json.loads(boxes_json_path.read_text(encoding="utf-8"))
        w = int(meta["width"])
        h = int(meta["height"])
        boxes = meta.get("boxes") or []
        backend = str(meta.get("backend") or "detector")
    except Exception:
        return None

    img_bytes = _load_image_bytes(img_path)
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

    stroke_w = max(3, int(round(min(w, h) / 200 * max(0.5, min(2.0, stroke_scale)))))
    font_sz = max(24, int(round(min(w, h) / 22 * max(0.6, min(2.0, font_scale)))))
    svg_elems: list[str] = []

    for b in boxes:
        idx = int(b["index"])
        tag = f"#{idx:02d}"
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        target_rep = merged_to.get(tag)
        is_merged = target_rep is not None and tag not in entered_set

        if is_merged:
            # 被去重归并掉的框：柔和虚线 + 标注 "#01→#03"，一眼看清被并去了哪里
            label = f"{tag}→{target_rep}"
            svg_elems.append(
                f'<rect x="{x1}" y="{y1}" width="{bw}" height="{bh}" fill="none" '
                f'stroke="#ffffff" stroke-width="{stroke_w + 3}" stroke-dasharray="{stroke_w * 3},{stroke_w * 2}" opacity="0.85"/>'
            )
            svg_elems.append(
                f'<rect x="{x1}" y="{y1}" width="{bw}" height="{bh}" fill="none" '
                f'stroke="#94a3b8" stroke-width="{stroke_w}" stroke-dasharray="{stroke_w * 3},{stroke_w * 2}"/>'
            )
            pill_bg, pill_fg, pill_bd = "#334155", "#f8fafc", "#cbd5e1"
        else:
            # 进入检测的代表框：双层实线亮青框 + 用户配色的深底亮字大编号
            label = tag
            svg_elems.append(
                f'<rect x="{x1}" y="{y1}" width="{bw}" height="{bh}" fill="none" '
                f'stroke="#ffffff" stroke-width="{stroke_w + 4}"/>'
            )
            svg_elems.append(
                f'<rect x="{x1}" y="{y1}" width="{bw}" height="{bh}" fill="none" '
                f'stroke="#00e5ff" stroke-width="{stroke_w}"/>'
            )
            pill_bg, pill_fg, pill_bd = main_bg, main_fg, main_fg

        pill_w = int(len(label) * font_sz * 0.64 + font_sz * 0.7)
        pill_h = int(font_sz * 1.42)
        px = min(max(4, x1), max(4, w - pill_w - 4))
        py = y1 - pill_h - 4 if y1 - pill_h - 4 >= 4 else min(y1 + 6, max(4, h - pill_h - 4))
        svg_elems.append(
            f'<rect x="{px}" y="{py}" width="{pill_w}" height="{pill_h}" rx="10" '
            f'fill="{pill_bg}" stroke="{pill_bd}" stroke-width="{max(2, stroke_w // 2)}"/>'
        )
        svg_elems.append(
            f'<text x="{px + pill_w // 2}" y="{py + int(pill_h * 0.74)}" '
            f'text-anchor="middle" font-family="Arial, Microsoft YaHei, sans-serif" '
            f'font-size="{font_sz}" font-weight="700" fill="{pill_fg}">{label}</text>'
        )

    entered_cnt = len(entered_set) if entered_set else len(boxes)
    return (
        f'<div style="border-radius:10px;overflow:hidden;border:1px solid #cbd5e1;background:#0f172a;">'
        f'  <div style="padding:7px 12px;color:#e2e8f0;font-size:13px;font-weight:600;display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;">'
        f'    <span>切图引擎: {backend} · 共 {len(boxes)} 框</span>'
        f'    <span style="color:#94a3b8;">实线=进入检测({entered_cnt}) · 虚线=去重归并</span>'
        f'  </div>'
        f'  <div style="position:relative;width:100%;line-height:0;">'
        f'    <img src="data:image/jpeg;base64,{b64}" style="width:100%;height:auto;display:block;"/>'
        f'    <svg viewBox="0 0 {w} {h}" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;">'
        f'      {"".join(svg_elems)}'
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
                    st.image(data, use_container_width=True)
            st.caption(f"#{iid} | 状态: `{item['status']}` | JAN: `{item.get('jan_code') or '-'}`")
            st.caption(_format_conf_badge(item))

        with c_info:
            r1, r2, r3, r4 = st.columns(4)
            ip_val = r1.text_input("IP", value=item.get("ip_name") or "", key=f"ip_{iid}")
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
            q_col, p_col, acc_col, b1, b2 = st.columns([0.65, 1.0, 1.0, 0.9, 0.7])
            qty_val = int(q_col.number_input("数量", min_value=1, step=1, value=default_qty, key=f"qty_{iid}"))
            final_price = p_col.number_input("最终单价 (RMB)", min_value=0.0, step=1.0, value=default_price, key=f"price_{iid}")
            acc_val = acc_col.selectbox(
                "准确度打卡",
                ACCURACY_KEYS,
                index=ACCURACY_KEYS.index(cur_acc),
                format_func=lambda k: ACCURACY_LABELS[k],
                key=f"acc_{iid}",
            )

            if b1.button("批准上架", key=f"approve_{iid}", type="primary", use_container_width=True):
                edited = (
                    ip_val != (item.get("ip_name") or "")
                    or char_val != (item.get("character_name") or "")
                    or cat_val != (item.get("category") or "")
                )
                final_acc = acc_val if acc_val != "unchecked" else ("edited" if edited else "correct")
                fields = {
                    "ip_name": ip_val,
                    "series_name": series_val,
                    "character_name": char_val,
                    "category": cat_val,
                    "quantity": qty_val,
                    "title": title_val[:30],
                    "description": desc_val,
                    "final_price": final_price,
                    "accuracy_check": final_acc,
                    "sell_mode": "single",
                }
                if item["status"] == "pending_review":
                    models.transition(conn, iid, "approved", **fields)
                else:
                    models.update_item(conn, iid, **fields)
                st.success(f"#{iid} 已批准上架（¥{final_price}）")
                st.rerun()

            if b2.button("跳过", key=f"skip_{iid}", use_container_width=True):
                if item["status"] == "pending_review":
                    models.transition(conn, iid, "skipped")
                else:
                    models.update_item(conn, iid, sell_mode="undecided")
                st.warning(f"#{iid} 已跳过")
                st.rerun()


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


def _render_group_card(
    conn,
    group: dict[str, Any],
    children: list[dict[str, Any]],
    *,
    tier_filter: str = "all",
    svg_style: dict[str, Any] | None = None,
) -> None:
    s_cfg = svg_style or {"font_scale": 1.0, "stroke_scale": 1.0, "main_bg": "#0f172a", "main_fg": "#ffe600"}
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
        st.subheader(
            f"Group #{gid} [{group.get('item_type')}] — {group.get('title') or '(未命名合照)'} "
            f"（去重后 {len(children)} 款 / 共 {total_pieces} 件）"
        )
        c_img, c_meta = st.columns([1, 2.2])
        with c_img:
            img_paths = group.get("image_paths") or []
            debug_path = _find_debug_overlay_path(group, children)
            boxes_path = _find_boxes_json_path(group, children)
            dedup_trace = _load_group_dedup_trace(group, children)
            show_boxes = False
            if boxes_path is not None or debug_path is not None:
                show_boxes = st.checkbox("显示切图框标（排查漏切）", value=True, key=f"dbg_{gid}")

            rendered_svg = False
            if show_boxes and boxes_path is not None and img_paths:
                svg_html = _render_svg_annotated_photo(
                    img_paths[0],
                    boxes_path,
                    dedup_trace,
                    main_bg=str(s_cfg["main_bg"]),
                    main_fg=str(s_cfg["main_fg"]),
                    font_scale=float(s_cfg["font_scale"]),
                    stroke_scale=float(s_cfg["stroke_scale"]),
                )
                if svg_html:
                    st.markdown(svg_html, unsafe_allow_html=True)
                    rendered_svg = True

            if not rendered_svg:
                display_path = str(debug_path) if (show_boxes and debug_path is not None) else (img_paths[0] if img_paths else "")
                if display_path:
                    data = _load_image_bytes(display_path)
                    if data:
                        st.image(data, use_container_width=True)
            st.caption(f"状态: `{group['status']}` | 当前决策: `{group.get('sell_mode')}`")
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
            m1.metric("Set 整套建议价", f"¥{group.get('suggested_price') or '-'}")
            m2.metric(f"拆单合计建议价 ({total_pieces}件)", f"¥{child_sum}" if child_sum > 0 else "-")
            diff = round(child_sum - float(group.get("suggested_price") or 0.0), 1) if (child_sum and group.get("suggested_price")) else 0.0
            m3.metric("拆单 - 整套差价", f"{diff:+.1f} 元" if diff else "-")

            r1, r2, r3 = st.columns(3)
            g_ip = r1.text_input("组 IP", value=group.get("ip_name") or "", key=f"g_ip_{gid}")
            g_series = r2.text_input("组柄名/系列", value=group.get("series_name") or "", key=f"g_series_{gid}")
            g_title = r3.text_input("整套闲鱼标题", value=group.get("title") or "", max_chars=30, key=f"g_title_{gid}")

            g_price = st.number_input("整套最终价 (RMB)", min_value=0.0, step=1.0, value=set_price, key=f"g_price_{gid}")

        # 展开子单品供用户逐个勾选与微调
        selected_ids: list[int] = []
        child_prices: dict[int, float] = {}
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
                    f'<span style="font-size:{font_px}px;font-weight:700;color:#0f172a;margin-right:8px;">子项 #{cid}</span>'
                ]
                if c_imgs:
                    fname = Path(c_imgs[0]).name
                    t_info = (dedup_trace.get("by_rep_name") or {}).get(fname)
                    if t_info:
                        parts.append(_badge_html(f"原图框 {t_info['rep_tag']}", main_bg, main_fg, font_px))
                        if t_info["dropped_tags"]:
                            parts.append(
                                _badge_html(
                                    f"归并 {' '.join(t_info['dropped_tags'])} · sim≥{t_info['min_sim']}",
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
                cc1, cc2, cc3, cc4, cc5, cc6, cc7 = st.columns([0.45, 0.75, 1.2, 1.65, 0.65, 0.9, 0.95])
                checked = cc1.checkbox("选", value=(ch["status"] != "skipped"), key=f"chk_{cid}")
                if c_imgs:
                    c_bytes = _load_image_bytes(c_imgs[0])
                    if c_bytes:
                        cc2.image(c_bytes, use_container_width=True)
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
                if checked:
                    selected_ids.append(cid)
                    child_prices[cid] = c_price
                c_edited = c_char != (ch.get("character_name") or "") or c_title != (ch.get("title") or "")
                child_edits[cid] = {
                    "character_name": c_char,
                    "title": c_title[:30],
                    "series_name": g_series,
                    "quantity": c_qty,
                    "accuracy_check": c_acc if c_acc != "unchecked" else ("edited" if c_edited else "correct"),
                }
                _render_evidence_block(ch, compact=True)

        b_set, b_split = st.columns(2)
        if b_set.button("按整套出 (Set 批准，子项跳过)", key=f"btn_set_{gid}", type="primary", use_container_width=True):
            models.update_item(conn, gid, ip_name=g_ip, series_name=g_series, title=g_title[:30])
            models.decide_group_sell_mode(conn, gid, "as_set", group_final_price=g_price)
            st.success(f"Group #{gid} 已设为整套出（¥{g_price}）")
            st.rerun()

        if b_split.button(
            f"按拆单出 (批准勾选的 {len(selected_ids)} 件子单品)",
            key=f"btn_split_{gid}",
            use_container_width=True,
        ):
            models.update_item(conn, gid, ip_name=g_ip, series_name=g_series, title=g_title[:30])
            for cid, fields in child_edits.items():
                models.update_item(conn, cid, **fields)
            models.decide_group_sell_mode(
                conn,
                gid,
                "split",
                selected_child_ids=selected_ids,
                child_final_prices=child_prices,
            )
            st.success(f"Group #{gid} 已设为拆单出（批准 {len(selected_ids)} 件）")
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="谷子 Group 审核与上架台", layout="wide")
    st.title("谷子识别查价 · Group 审核与上架台")

    default_db = os.getenv("GOODS_DB_PATH") or str(models.DEFAULT_DB_PATH)
    with st.sidebar:
        db_path = st.text_input("SQLite 数据库路径", value=default_db)
        status_filter = st.selectbox("筛选顶层状态", ["pending_review", "all", "approved", "identified", "skipped"])
        tier_filter = st.selectbox("按置信度筛选", ["all", "low", "medium", "high"], format_func=lambda k: {"all": "全部置信度", "low": "🔴 仅看低置信 (<55%)", "medium": "🟡 仅看中置信 (55~79%)", "high": "🟢 仅看高置信 (≥80%)"}[k])
        low_first = st.checkbox("低置信度优先置顶", value=True)
        with st.expander("🎨 原图 SVG 框标样式", expanded=False):
            svg_font_scale = st.slider("原图编号字号倍率", min_value=0.7, max_value=1.8, value=1.0, step=0.1)
            svg_stroke_scale = st.slider("原图框线粗细倍率", min_value=0.6, max_value=1.8, value=1.0, step=0.1)
            svg_main_bg = st.color_picker("原图标签底色", value="#0f172a")
            svg_main_fg = st.color_picker("原图标签字色", value="#ffe600")
        svg_style = {
            "font_scale": svg_font_scale,
            "stroke_scale": svg_stroke_scale,
            "main_bg": svg_main_bg,
            "main_fg": svg_main_fg,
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
                use_container_width=True,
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
                st.success(f"已批量批准 {len(high_pending_singles)} 件高置信单品")
                st.rerun()

            if st.button("导出细节报告 + 自动化包", type="primary", use_container_width=True, disabled=(approved_cnt == 0)):
                res = export_approved_pack(conn)
                st.success(
                    f"已导出 {res['count']} 款商品：\n"
                    f"- 报告：`{res['report_html_path']}`\n"
                    f"- 自动化文件：`{res['automation_json_path']}`"
                )

        top_items = models.list_top_level_items(conn, None if status_filter == "all" else status_filter)
        if tier_filter != "all":
            filtered_tops: list[dict[str, Any]] = []
            for it in top_items:
                ch_list = models.list_children(conn, it["id"])
                if it.get("confidence_tier") == tier_filter or any(c.get("confidence_tier") == tier_filter for c in ch_list):
                    filtered_tops.append(it)
            top_items = filtered_tops

        if low_first:
            def _min_conf(it: dict[str, Any]) -> float:
                chs = models.list_children(conn, it["id"])
                vals = [float(it.get("confidence") if it.get("confidence") is not None else 0.5)]
                vals.extend(float(c.get("confidence") if c.get("confidence") is not None else 0.5) for c in chs)
                return min(vals)

            top_items.sort(key=_min_conf)

        if not top_items:
            st.info(f"当前筛选（{status_filter} / {tier_filter}）下暂无顶层商品。")
            return

        for item in top_items:
            children = models.list_children(conn, item["id"])
            if children:
                _render_group_card(conn, item, children, tier_filter=tier_filter, svg_style=svg_style)
            else:
                _render_single_card(conn, item)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
