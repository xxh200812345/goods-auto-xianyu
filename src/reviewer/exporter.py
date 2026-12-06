"""已批准（approved）商品一键导出：可视化细节报告（report.html）+ 自动化标准文件（automation_payload.json）+ CSV/MD/图片包。"""
from __future__ import annotations

import base64
import csv
import html
import io
import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from src import models
from src.identifier.confidence import compute_item_confidence


def export_approved_pack(
    conn: sqlite3.Connection,
    output_dir: str | Path | None = None,
    *,
    batch_id: str | None = None,
    statuses: tuple[str, ...] = ("approved",),
) -> dict[str, Any]:
    """将指定状态/批次的商品导出为可读图文报告 + 自动化标准上架包（默认导出 approved，也支持免审批导出整套+拆单全量报告）。"""
    status_set = set(statuses)
    items = [
        x for x in models.list_items(conn)
        if x.get("status") in status_set and (not batch_id or x.get("batch_id") == batch_id)
    ]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"{batch_id}_" if batch_id else "xianyu_pack_"
    out_root = Path(output_dir) if output_dir else Path("data") / "exports" / f"{prefix}{ts}"
    img_dir = out_root / "images"
    out_root.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    exported_records: list[dict[str, Any]] = []
    automation_items: list[dict[str, Any]] = []
    md_lines: list[str] = [f"# 闲鱼待上架谷子清单（共 {len(items)} 款）\n"]

    tier_counts = {"high": 0, "medium": 0, "low": 0}
    acc_counts = {"correct": 0, "edited": 0, "wrong": 0, "unchecked": 0}
    total_pieces = 0
    total_value_cny = 0.0

    for item in items:
        copied_imgs: list[str] = []
        abs_imgs: list[str] = []
        for idx, raw_p in enumerate(item.get("image_paths") or [], start=1):
            src_p = Path(raw_p)
            if src_p.is_file():
                ext = src_p.suffix.lower() or ".jpg"
                dst_p = img_dir / f"item_{item['id']}_{idx}{ext}"
                shutil.copy2(src_p, dst_p)
                copied_imgs.append(str(dst_p.relative_to(out_root)).replace("\\", "/"))
                abs_imgs.append(str(dst_p.resolve()))

        final_price = item.get("final_price")
        if final_price is None:
            final_price = item.get("suggested_price")
        qty = max(1, int(item.get("quantity") or 1))
        total_pieces += qty
        if final_price is not None:
            total_value_cny += float(final_price) * qty

        conf_score = item.get("confidence")
        conf_tier = item.get("confidence_tier")
        conf_notes = item.get("confidence_notes") or ""
        if conf_score is None or not conf_tier:
            conf_score, conf_tier, conf_notes = compute_item_confidence(item)
        tier_counts[conf_tier] = tier_counts.get(conf_tier, 0) + 1

        acc_check = str(item.get("accuracy_check") or "unchecked")
        if acc_check not in acc_counts:
            acc_check = "unchecked"
        acc_counts[acc_check] += 1

        mercari_refs = _extract_mercari_refs(item)
        crop_boxes = _load_item_boxes(item)

        rec = {
            "id": item["id"],
            "item_type": item.get("item_type") or "single",
            "sell_mode": item.get("sell_mode") or "single",
            "parent_id": item.get("parent_id"),
            "quantity": qty,
            "ip_name": item.get("ip_name") or "",
            "series_name": item.get("series_name") or "",
            "character_name": item.get("character_name") or "",
            "category": item.get("category") or "",
            "condition": item.get("condition") or "",
            "suggested_price": item.get("suggested_price"),
            "final_price": final_price,
            "confidence": round(float(conf_score), 3),
            "confidence_tier": conf_tier,
            "confidence_notes": conf_notes,
            "accuracy_check": acc_check,
            "title": item.get("title") or "",
            "description": item.get("description") or "",
            "images": "; ".join(copied_imgs),
        }
        exported_records.append(rec)

        automation_items.append(
            {
                "id": item["id"],
                "parent_id": item.get("parent_id"),
                "item_type": rec["item_type"],
                "sell_mode": rec["sell_mode"],
                "title": rec["title"],
                "description": rec["description"],
                "price_cny": final_price,
                "suggested_price_cny": item.get("suggested_price"),
                "ref_price_range_cny": [item.get("ref_price_min"), item.get("ref_price_max")],
                "quantity": qty,
                "condition": rec["condition"],
                "quad": {
                    "ip": rec["ip_name"],
                    "series": rec["series_name"],
                    "character": rec["character_name"],
                    "category": rec["category"],
                },
                "confidence": {
                    "score": rec["confidence"],
                    "tier": conf_tier,
                    "notes": conf_notes,
                },
                "accuracy_check": acc_check,
                "image_files": copied_imgs,
                "image_abs_paths": abs_imgs,
                "mercari_refs": mercari_refs[:3],
                "crop_boxes": crop_boxes,
            }
        )

        md_lines.extend(
            [
                f"## #{rec['id']} {rec['title']}" + (f" ×{qty}" if qty > 1 else ""),
                f"- **单价**：`¥{rec['final_price']}`（参考建议价：¥{rec['suggested_price']}） | **数量**：`×{qty}` | **置信度**：`{int(round(rec['confidence'] * 100))}% ({conf_tier})`",
                f"- **四元组**：IP `{rec['ip_name']}` | 柄名 `{rec['series_name']}` | 角色 `{rec['character_name']}` | 品类 `{rec['category']}`",
                f"- **出物方式**：`{rec['sell_mode']}` | **准确度标记**：`{acc_check}` | **图片**：`{rec['images'] or '无'}`",
                "```text",
                rec["description"],
                "```",
                "",
            ]
        )

    csv_path = out_root / "approved_items.csv"
    fieldnames = [
        "id",
        "item_type",
        "sell_mode",
        "parent_id",
        "quantity",
        "ip_name",
        "series_name",
        "character_name",
        "category",
        "condition",
        "suggested_price",
        "final_price",
        "confidence",
        "confidence_tier",
        "confidence_notes",
        "accuracy_check",
        "title",
        "description",
        "images",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(exported_records)

    json_path = out_root / "approved_items.json"
    json_path.write_text(json.dumps(exported_records, ensure_ascii=False, indent=2), encoding="utf-8")

    checked_total = acc_counts["correct"] + acc_counts["edited"] + acc_counts["wrong"]
    human_accuracy_rate = round(acc_counts["correct"] / checked_total, 4) if checked_total > 0 else None

    automation_payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "total_skus": len(automation_items),
            "total_pieces": total_pieces,
            "total_estimated_cny": round(total_value_cny, 2),
            "confidence_distribution": tier_counts,
            "accuracy_counts": acc_counts,
            "human_accuracy_rate": human_accuracy_rate,
        },
        "items": automation_items,
    }
    automation_json_path = out_root / "automation_payload.json"
    automation_json_path.write_text(
        json.dumps(automation_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md_path = out_root / "copy_paste_guide.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    report_html_path = out_root / "report.html"
    report_html_path.write_text(
        _render_report_html(automation_payload),
        encoding="utf-8",
    )

    return {
        "count": len(exported_records),
        "total_pieces": total_pieces,
        "total_estimated_cny": round(total_value_cny, 2),
        "output_dir": str(out_root),
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "automation_json_path": str(automation_json_path),
        "report_html_path": str(report_html_path),
        "md_path": str(md_path),
    }


def _load_item_boxes(item: dict[str, Any]) -> dict[str, Any] | None:
    """尝试查找该商品原图对应的 *_boxes.json 坐标（用于 report.html 纯 SVG 无损叠层）。"""
    img_paths = item.get("image_paths") or []
    if not img_paths:
        return None
    orig_stem = Path(img_paths[0]).stem
    boxes_name = f"{orig_stem}_boxes.json"
    cands: list[Path] = [Path(img_paths[0]).parent / boxes_name]
    batch_id = str(item.get("batch_id") or "").strip()
    if batch_id:
        cands.append(Path("data") / "cropped" / batch_id / f"item_{item['id']}" / boxes_name)
        cands.append(Path("data") / "cropped" / batch_id / boxes_name)
    for p in cands:
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def _extract_mercari_refs(item: dict[str, Any]) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for c in item.get("raw_candidates") or []:
        if not isinstance(c, dict):
            continue
        src = str(c.get("source") or "")
        if (src in ("mercari_image_search", "google_lens") or c.get("link")) and c.get("title"):
            refs.append(
                {
                    "title": str(c.get("title") or ""),
                    "price_jpy": c.get("price_jpy"),
                    "is_sold": bool(c.get("is_sold")),
                    "url": str(c.get("link") or c.get("url") or ""),
                }
            )
    return refs


def _image_to_data_uri(img_path: str | Path, *, max_dim: int = 1200, rotate_cw: int = 0) -> str:
    """将图片按 EXIF 矫正 + 可选顺时针旋转 + 缩放到 max_dim 后转为自包含 Data URI，确保单文件 HTML 离线可见。"""
    p = Path(img_path)
    if not p.is_file():
        return ""
    try:
        with Image.open(p) as im:
            oriented = ImageOps.exif_transpose(im)
            deg = int(rotate_cw) % 360
            if deg:
                oriented = oriented.rotate(-deg, expand=True)
            if max_dim > 0 and max(oriented.size) > max_dim:
                oriented.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            if oriented.mode == "RGBA":
                bg = Image.new("RGBA", oriented.size, (255, 255, 255, 255))
                bg.alpha_composite(oriented)
                oriented = bg.convert("RGB")
            elif oriented.mode != "RGB":
                oriented = oriented.convert("RGB")
            buf = io.BytesIO()
            oriented.save(buf, format="JPEG", quality=86)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""


def _build_report_svg_overlay(cb: dict[str, Any] | None) -> tuple[str, int]:
    """根据 crop_boxes（支持 display_rotate_cw）构建高清 SVG 切图框标，返回 (svg_html, rotate_cw)。"""
    if not isinstance(cb, dict) or not cb.get("width") or not cb.get("height") or not cb.get("boxes"):
        return "", 0
    orig_w, orig_h = int(cb["width"]), int(cb["height"])
    rot_cw = int(cb.get("display_rotate_cw") or 0) % 360
    raw_boxes = cb["boxes"]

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

    sw = max(4, int(round(min(w, h) / 220)))
    b_ws = [max(1, int(b["x2"]) - int(b["x1"])) for b in boxes] or [w // 4]
    b_ws_sorted = sorted(b_ws)
    med_bw = b_ws_sorted[len(b_ws_sorted) // 2]
    fsz = max(24, int(round(min(min(w, h) / 28.0, med_bw * 0.24))))

    elems: list[str] = []
    for b in boxes:
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        tag = f"#{int(b['index']):02d}"
        pw = int(len(tag) * fsz * 0.64 + fsz * 0.6)
        ph = int(fsz * 1.36)
        px = min(max(4, x1 + 4), max(4, w - pw - 4))
        py = min(max(4, y1 + 4), max(4, h - ph - 4))
        elems.append(
            f'<rect x="{x1}" y="{y1}" width="{bw}" height="{bh}" fill="none" stroke="#ffffff" stroke-width="{sw + 3}"/>'
            f'<rect x="{x1}" y="{y1}" width="{bw}" height="{bh}" fill="none" stroke="#00e5ff" stroke-width="{sw}"/>'
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="#0f172a" fill-opacity="0.92" stroke="#ffe600" stroke-width="{max(2, sw // 2)}"/>'
            f'<text x="{px + pw // 2}" y="{py + int(ph * 0.74)}" text-anchor="middle" font-family="Arial, Microsoft YaHei, sans-serif" font-size="{fsz}" font-weight="700" fill="#ffe600">{tag}</text>'
        )
    svg = (
        f'<svg class="box-overlay" viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid meet" '
        f'style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;">{"".join(elems)}</svg>'
    )
    return svg, rot_cw


def _render_report_html(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    tiers = s["confidence_distribution"]
    items = payload["items"]

    # 建立父子分组结构：合照组下挂载全部拆单子项，独立单品单独成卡
    children_by_parent: dict[int, list[dict[str, Any]]] = {}
    top_items: list[dict[str, Any]] = []
    item_ids = {int(it["id"]) for it in items}
    for it in items:
        pid = it.get("parent_id")
        if pid is not None and int(pid) in item_ids:
            children_by_parent.setdefault(int(pid), []).append(it)
        else:
            top_items.append(it)

    def _refs_html(it: dict[str, Any]) -> str:
        if not it.get("mercari_refs"):
            return ""
        lis = []
        for r in it["mercari_refs"]:
            t = html.escape(str(r.get("title") or "")[:44])
            p = f"¥{int(round(float(r['price_jpy']))):,} JPY" if r.get("price_jpy") else ""
            st_txt = "已售" if r.get("is_sold") else "在售"
            if r.get("url"):
                lis.append(f'<li><a href="{html.escape(r["url"])}" target="_blank">{t}</a> <span>{p} ({st_txt})</span></li>')
            else:
                lis.append(f"<li>{t} <span>{p} ({st_txt})</span></li>")
        return f'<ul class="refs">{"".join(lis)}</ul>'

    def _item_img_uri(it: dict[str, Any], *, max_dim: int, rotate_cw: int = 0) -> str:
        abs_list = it.get("image_abs_paths") or []
        if abs_list:
            uri = _image_to_data_uri(abs_list[0], max_dim=max_dim, rotate_cw=rotate_cw)
            if uri:
                return uri
        rel_list = it.get("image_files") or []
        return html.escape(rel_list[0]) if rel_list else ""

    sections_html: list[str] = []
    for top in top_items:
        tid = int(top["id"])
        kids = children_by_parent.get(tid, [])
        tier = top["confidence"]["tier"]
        pct = int(round(float(top["confidence"]["score"]) * 100))
        q = top["quad"]
        svg_overlay, rot_cw = _build_report_svg_overlay(top.get("crop_boxes"))
        top_uri = _item_img_uri(top, max_dim=1400 if kids else 720, rotate_cw=rot_cw)
        top_price = top["price_cny"] if top["price_cny"] is not None else 0.0
        kid_sum = round(
            sum(float(k["price_cny"] or 0.0) * max(1, int(k.get("quantity") or 1)) for k in kids),
            1,
        )

        img_block = (
            f'<div class="photo-box" onclick="openZoom(this)" title="点击放大查看全屏大图">'
            f'  <img src="{top_uri}" alt="item #{tid}"/>{svg_overlay}'
            f'  <span class="zoom-hint">🔍 点击放大核对</span>'
            f'</div>'
            if top_uri
            else '<div class="no-img">无图</div>'
        )

        kids_html: list[str] = []
        for ch in kids:
            cid = int(ch["id"])
            ctier = ch["confidence"]["tier"]
            cpct = int(round(float(ch["confidence"]["score"]) * 100))
            cq = ch["quad"]
            c_uri = _item_img_uri(ch, max_dim=480)
            c_price = ch["price_cny"] if ch["price_cny"] is not None else 0.0
            c_qty = max(1, int(ch.get("quantity") or 1))
            c_thumb = (
                f'<div class="child-thumb" onclick="openZoom(this)" title="点击放大">'
                f'  <img src="{c_uri}" alt="child #{cid}"/>'
                f'</div>'
                if c_uri
                else '<div class="child-thumb">无图</div>'
            )
            kids_html.append(
                f"""
                <div class="child-row editable-item" data-id="{cid}" data-parent="{tid}" data-tier="{ctier}">
                  {c_thumb}
                  <div class="child-fields">
                    <div class="row-meta">
                      <span class="id">子单品 #{cid}</span>
                      <span class="badge tier-{ctier}">置信度 {cpct}%</span>
                      <span class="notes">{html.escape(str(ch['confidence']['notes'] or ''))}</span>
                    </div>
                    <div class="grid-inputs">
                      <label>角色<input data-field="character" data-orig="{html.escape(cq['character'] or '')}" value="{html.escape(cq['character'] or '')}"/></label>
                      <label>品类<input data-field="category" data-orig="{html.escape(cq['category'] or '')}" value="{html.escape(cq['category'] or '')}"/></label>
                      <label class="wide">单品标题<input data-field="title" data-orig="{html.escape(ch['title'] or '')}" value="{html.escape(ch['title'] or '')}"/></label>
                      <label class="narrow">数量<input type="number" min="1" step="1" data-field="quantity" data-orig="{c_qty}" value="{c_qty}"/></label>
                      <label class="narrow">单价(¥)<input type="number" min="0" step="0.5" data-field="price_cny" data-orig="{c_price}" value="{c_price}"/></label>
                    </div>
                    <div class="diff-bar" style="display:none;"></div>
                    {_refs_html(ch)}
                  </div>
                </div>
                """
            )

        kids_block = (
            f'<div class="children-wrap"><div class="children-title">📋 拆单子单品明细（共 {len(kids)} 款 · 拆单合计 <strong class="group-split-sum" data-parent="{tid}">¥{kid_sum:.1f}</strong>）</div>{"".join(kids_html)}</div>'
            if kids
            else ""
        )

        kind_label = "合照整套" if kids else "独立单品"
        sections_html.append(
            f"""
            <section class="group-card" data-group-id="{tid}" data-tier="{tier}">
              <div class="group-top editable-item" data-id="{tid}" data-tier="{tier}">
                <div class="group-left">{img_block}</div>
                <div class="group-right">
                  <div class="row-meta">
                    <span class="id">{kind_label} #{tid}</span>
                    <span class="badge tier-{tier}">置信度 {pct}%</span>
                    <span class="notes">{html.escape(str(top['confidence']['notes'] or ''))}</span>
                  </div>
                  <div class="grid-inputs">
                    <label>作品(IP)<input data-field="ip" data-orig="{html.escape(q['ip'] or '')}" value="{html.escape(q['ip'] or '')}"/></label>
                    <label>柄名/系列<input data-field="series" data-orig="{html.escape(q['series'] or '')}" value="{html.escape(q['series'] or '')}"/></label>
                    <label class="wide">闲鱼标题<input data-field="title" data-orig="{html.escape(top['title'] or '')}" value="{html.escape(top['title'] or '')}"/></label>
                    <label class="narrow">整套价(¥)<input type="number" min="0" step="0.5" data-field="price_cny" data-orig="{top_price}" value="{top_price}"/></label>
                    <label class="narrow">数量<input type="number" min="1" step="1" data-field="quantity" data-orig="{max(1, int(top.get('quantity') or 1))}" value="{max(1, int(top.get('quantity') or 1))}"/></label>
                  </div>
                  <div class="diff-bar" style="display:none;"></div>
                  {_refs_html(top)}
                </div>
              </div>
              {kids_block}
            </section>
            """
        )

    payload_json_safe = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>谷子识别与查价交互报告（可编辑 / 可放大）</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --card2:#162032; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --warn:#f59e0b; }}
  * {{ box-sizing:border-box; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); margin:0; padding:18px 22px 60px; }}
  .wrap {{ max-width:1360px; margin:0 auto; }}
  .topbar {{ position:sticky; top:0; z-index:40; background:rgba(15,23,42,0.95); backdrop-filter:blur(8px); border-bottom:1px solid var(--border); padding:12px 0; margin-bottom:18px; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; }}
  h1 {{ margin:0; font-size:20px; }}
  .sub {{ color:var(--muted); font-size:12px; margin-top:2px; }}
  .actions {{ display:flex; gap:8px; flex-wrap:wrap; }}
  button {{ border:1px solid var(--border); background:#1e293b; color:var(--text); padding:7px 13px; border-radius:8px; cursor:pointer; font-size:13px; font-weight:600; }}
  button:hover {{ border-color:var(--accent); }}
  button.primary {{ background:#0284c7; border-color:#0284c7; color:#fff; }}
  button.active {{ background:#38bdf8; color:#0f172a; border-color:#38bdf8; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 15px; }}
  .kpi .lbl {{ font-size:12px; color:var(--muted); }}
  .kpi .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .group-card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:18px; }}
  .group-top {{ display:grid; grid-template-columns:minmax(300px, 440px) 1fr; gap:18px; align-items:start; }}
  .photo-box {{ position:relative; width:100%; border-radius:10px; overflow:hidden; border:1px solid var(--border); cursor:zoom-in; background:#020617; line-height:0; }}
  .photo-box img {{ width:100%; height:auto; display:block; }}
  .zoom-hint {{ position:absolute; right:8px; bottom:8px; background:rgba(15,23,42,0.82); color:#e2e8f0; font-size:12px; padding:4px 8px; border-radius:6px; line-height:1.2; pointer-events:none; }}
  .row-meta {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:10px; }}
  .id {{ font-weight:700; font-size:15px; color:#e2e8f0; }}
  .badge {{ font-size:12px; padding:2px 8px; border-radius:999px; font-weight:600; }}
  .tier-high {{ background:#14532d; color:#bbf7d0; }}
  .tier-medium {{ background:#713f12; color:#fef08a; }}
  .tier-low {{ background:#7f1d1d; color:#fecaca; }}
  .notes {{ font-size:12px; color:var(--muted); }}
  .grid-inputs {{ display:grid; grid-template-columns:repeat(4, minmax(110px, 1fr)); gap:8px; }}
  .grid-inputs label {{ display:flex; flex-direction:column; gap:4px; font-size:12px; color:var(--muted); }}
  .grid-inputs label.wide {{ grid-column:span 2; }}
  .grid-inputs input {{ background:#0f172a; border:1px solid var(--border); color:var(--text); border-radius:6px; padding:7px 9px; font-size:13px; width:100%; }}
  .grid-inputs input:focus {{ outline:none; border-color:var(--accent); }}
  .grid-inputs input.modified {{ border-color:var(--warn); background:rgba(245,158,11,0.10); }}
  .diff-bar {{ margin-top:8px; background:rgba(245,158,11,0.14); border-left:3px solid var(--warn); padding:6px 10px; border-radius:6px; font-size:12px; color:#fef3c7; }}
  .diff-bar del {{ opacity:0.7; margin-right:4px; }}
  .children-wrap {{ margin-top:16px; border-top:1px solid var(--border); padding-top:12px; }}
  .children-title {{ font-size:14px; font-weight:600; margin-bottom:10px; color:#e2e8f0; }}
  .child-row {{ display:grid; grid-template-columns:108px 1fr; gap:14px; background:var(--card2); border:1px solid var(--border); border-radius:10px; padding:10px 12px; margin-bottom:10px; align-items:start; }}
  .child-thumb {{ width:108px; height:108px; border-radius:8px; overflow:hidden; cursor:zoom-in; background:#020617; display:flex; align-items:center; justify-content:center; }}
  .child-thumb img {{ width:100%; height:100%; object-fit:cover; display:block; }}
  .refs {{ margin:6px 0 0; padding-left:18px; font-size:12px; color:var(--muted); }}
  .refs a {{ color:#7dd3fc; text-decoration:none; }}
  .refs a:hover {{ text-decoration:underline; }}
  .lightbox {{ position:fixed; inset:0; z-index:100; background:rgba(2,6,23,0.92); display:none; flex-direction:column; align-items:center; justify-content:center; padding:24px; }}
  .lightbox.open {{ display:flex; }}
  .lb-bar {{ width:min(1100px, 95vw); display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }}
  .lb-stage {{ position:relative; max-width:95vw; max-height:84vh; overflow:auto; border-radius:10px; border:1px solid var(--border); background:#020617; line-height:0; }}
  .lb-stage img {{ max-width:92vw; max-height:82vh; width:auto; height:auto; display:block; }}
  @media (max-width: 900px) {{ .group-top {{ grid-template-columns:1fr; }} .kpis {{ grid-template-columns:repeat(2,1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>谷子识别与查价 · 可编辑交互报告</h1>
      <div class="sub">生成时间：{html.escape(payload['generated_at'])} · 单文件离线自包含（点击任意图片可全屏放大，修改任意框自动记录）</div>
    </div>
    <div class="actions">
      <button class="active" onclick="filterTier('all', this)">全部</button>
      <button onclick="filterTier('low', this)">🔴 低置信 ({tiers['low']})</button>
      <button onclick="filterTier('medium', this)">🟡 中置信 ({tiers['medium']})</button>
      <button onclick="filterTier('high', this)">🟢 高置信 ({tiers['high']})</button>
      <button id="btn-svg" onclick="toggleBoxes(this)">👁️ 隐藏切图框</button>
      <button class="primary" onclick="downloadUpdatedHtml()">💾 保存修改后 HTML</button>
      <button onclick="downloadUpdatedJson()">📥 导出 JSON</button>
      <button onclick="downloadUpdatedCsv()">📊 导出 CSV</button>
    </div>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">合照组 / 独立条目</div><div class="val">{len(top_items)} 组 · 共 {s['total_skus']} 条</div></div>
    <div class="kpi"><div class="lbl">总件数</div><div class="val" id="kpi-pieces">{s['total_pieces']} 件</div></div>
    <div class="kpi"><div class="lbl">总估值 (RMB)</div><div class="val" id="kpi-value">¥{s['total_estimated_cny']}</div></div>
    <div class="kpi"><div class="lbl">置信分布 (高/中/低)</div><div class="val">🟢{tiers['high']} 🟡{tiers['medium']} 🔴{tiers['low']}</div></div>
  </div>
  <div id="report-root">{"".join(sections_html)}</div>
</div>

<div id="lightbox" class="lightbox" onclick="if(event.target===this) closeZoom()">
  <div class="lb-bar">
    <span style="font-weight:700;">🔍 放大核对大图（点击空白处或按 ESC 关闭）</span>
    <div style="display:flex;gap:8px;">
      <button onclick="toggleLightboxSvg()">👁️ 切换框标 / 纯原图</button>
      <button onclick="closeZoom()">✕ 关闭</button>
    </div>
  </div>
  <div id="lb-stage" class="lb-stage"></div>
</div>

<script id="initial-payload" type="application/json">{payload_json_safe}</script>
<script>
const STORAGE_KEY = "goods_report_edits_" + {json.dumps(payload['generated_at'])};
let showSvg = true;

function updateItemDiff(container) {{
  const inputs = container.querySelectorAll('input[data-field]');
  const diffs = [];
  const names = {{ip:'作品(IP)', series:'柄名', character:'角色', category:'品类', title:'标题', quantity:'数量', price_cny:'价格'}};
  inputs.forEach(inp => {{
    const orig = inp.dataset.orig ?? '';
    const cur = inp.value ?? '';
    const changed = (inp.type === 'number') ? (Math.abs(parseFloat(cur || '0') - parseFloat(orig || '0')) > 1e-6) : (cur !== orig);
    inp.classList.toggle('modified', changed);
    if (changed) {{
      const lbl = names[inp.dataset.field] || inp.dataset.field;
      const oTxt = orig === '' ? '(空)' : (inp.dataset.field === 'price_cny' ? '¥' + orig : orig);
      const cTxt = cur === '' ? '(空)' : (inp.dataset.field === 'price_cny' ? '¥' + cur : cur);
      diffs.push(lbl + '：<del>' + oTxt + '</del>→ <strong>' + cTxt + '</strong>');
    }}
  }});
  const bar = container.querySelector('.diff-bar');
  if (bar) {{
    if (diffs.length) {{
      bar.innerHTML = '✎ 已修改 ｜ ' + diffs.join(' ｜ ');
      bar.style.display = 'block';
    }} else {{
      bar.style.display = 'none';
    }}
  }}
}}

function recalcTotals() {{
  let totalPieces = 0, totalVal = 0;
  document.querySelectorAll('.group-split-sum').forEach(el => {{
    const pid = el.dataset.parent;
    let sum = 0;
    document.querySelectorAll('.child-row[data-parent="' + pid + '"]').forEach(row => {{
      const q = parseInt(row.querySelector('input[data-field="quantity"]').value || '1', 10) || 1;
      const p = parseFloat(row.querySelector('input[data-field="price_cny"]').value || '0') || 0;
      sum += q * p;
    }});
    el.textContent = '¥' + sum.toFixed(1);
  }});
  document.querySelectorAll('.editable-item').forEach(box => {{
    const q = parseInt(box.querySelector('input[data-field="quantity"]').value || '1', 10) || 1;
    const p = parseFloat(box.querySelector('input[data-field="price_cny"]').value || '0') || 0;
    totalPieces += q;
    totalVal += q * p;
  }});
  document.getElementById('kpi-pieces').textContent = totalPieces + ' 件';
  document.getElementById('kpi-value').textContent = '¥' + totalVal.toFixed(1);
}}

function saveLocalEdits() {{
  const state = {{}};
  document.querySelectorAll('.editable-item').forEach(box => {{
    const id = box.dataset.id;
    state[id] = {{}};
    box.querySelectorAll('input[data-field]').forEach(inp => {{ state[id][inp.dataset.field] = inp.value; }});
  }});
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); }} catch (e) {{}}
}}

function restoreLocalEdits() {{
  try {{
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const state = JSON.parse(raw);
    document.querySelectorAll('.editable-item').forEach(box => {{
      const saved = state[box.dataset.id];
      if (!saved) return;
      box.querySelectorAll('input[data-field]').forEach(inp => {{
        if (saved[inp.dataset.field] !== undefined) inp.value = saved[inp.dataset.field];
      }});
      updateItemDiff(box);
    }});
    recalcTotals();
  }} catch (e) {{}}
}}

document.addEventListener('input', e => {{
  const box = e.target.closest('.editable-item');
  if (!box) return;
  updateItemDiff(box);
  recalcTotals();
  saveLocalEdits();
}});

function filterTier(tier, btn) {{
  document.querySelectorAll('.topbar .actions button').forEach(b => {{
    if (b.getAttribute('onclick')?.startsWith('filterTier')) b.classList.remove('active');
  }});
  btn.classList.add('active');
  document.querySelectorAll('.child-row').forEach(r => {{
    r.style.display = (tier === 'all' || r.dataset.tier === tier) ? 'grid' : 'none';
  }});
}}

function toggleBoxes(btn) {{
  showSvg = !showSvg;
  document.querySelectorAll('.box-overlay').forEach(s => {{ s.style.display = showSvg ? 'block' : 'none'; }});
  btn.textContent = showSvg ? '👁️ 隐藏切图框' : '👁️ 显示切图框';
}}

function openZoom(el) {{
  const stage = document.getElementById('lb-stage');
  stage.innerHTML = '';
  const img = el.querySelector('img');
  if (img) stage.appendChild(img.cloneNode(true));
  const svg = el.querySelector('svg.box-overlay');
  if (svg) {{
    const clone = svg.cloneNode(true);
    clone.style.display = showSvg ? 'block' : 'none';
    stage.appendChild(clone);
  }}
  document.getElementById('lightbox').classList.add('open');
}}

function toggleLightboxSvg() {{
  const svg = document.querySelector('#lb-stage svg.box-overlay');
  if (svg) svg.style.display = (svg.style.display === 'none') ? 'block' : 'none';
}}

function closeZoom() {{ document.getElementById('lightbox').classList.remove('open'); }}
document.addEventListener('keydown', e => {{ if (e.key === 'Escape') closeZoom(); }});

function collectUpdatedPayload() {{
  const payload = JSON.parse(document.getElementById('initial-payload').textContent);
  const byId = {{}};
  document.querySelectorAll('.editable-item').forEach(box => {{
    const vals = {{}};
    box.querySelectorAll('input[data-field]').forEach(inp => {{ vals[inp.dataset.field] = inp.value; }});
    byId[box.dataset.id] = vals;
  }});
  payload.items.forEach(it => {{
    const v = byId[String(it.id)];
    if (!v) return;
    if (v.ip !== undefined) it.quad.ip = v.ip;
    if (v.series !== undefined) it.quad.series = v.series;
    if (v.character !== undefined) it.quad.character = v.character;
    if (v.category !== undefined) it.quad.category = v.category;
    if (v.title !== undefined) it.title = v.title;
    if (v.quantity !== undefined) it.quantity = parseInt(v.quantity || '1', 10) || 1;
    if (v.price_cny !== undefined) it.price_cny = parseFloat(v.price_cny || '0') || 0;
  }});
  return payload;
}}

function triggerDownload(filename, content, mime) {{
  const blob = new Blob([content], {{type: mime}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}}

function downloadUpdatedHtml() {{
  document.querySelectorAll('input[data-field]').forEach(inp => inp.setAttribute('value', inp.value));
  triggerDownload('goods_report_edited.html', '<!doctype html>\\n' + document.documentElement.outerHTML, 'text/html;charset=utf-8');
}}

function downloadUpdatedJson() {{
  triggerDownload('automation_payload_edited.json', JSON.stringify(collectUpdatedPayload(), null, 2), 'application/json;charset=utf-8');
}}

function downloadUpdatedCsv() {{
  const p = collectUpdatedPayload();
  const cols = ['id','parent_id','item_type','ip','series','character','category','title','quantity','price_cny'];
  const esc = v => '"' + String(v ?? '').replace(/"/g, '""') + '"';
  const rows = [cols.join(',')];
  p.items.forEach(it => rows.push([it.id, it.parent_id ?? '', it.item_type, it.quad.ip, it.quad.series, it.quad.character, it.quad.category, it.title, it.quantity, it.price_cny].map(esc).join(',')));
  triggerDownload('goods_report_edited.csv', '\\uFEFF' + rows.join('\\n'), 'text/csv;charset=utf-8');
}}

restoreLocalEdits();
</script>
</body>
</html>
"""
