"""已批准（approved）商品一键导出：可视化细节报告（report.html）+ 自动化标准文件（automation_payload.json）+ CSV/MD/图片包。"""
from __future__ import annotations

import csv
import html
import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from src import models
from src.identifier.confidence import compute_item_confidence


def export_approved_pack(
    conn: sqlite3.Connection,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """将数据库中所有 status='approved' 的商品导出为可读报告 + 自动化标准上架包。"""
    items = models.list_items(conn, "approved")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(output_dir) if output_dir else Path("data") / "exports" / f"xianyu_pack_{ts}"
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


def _render_report_html(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    acc_pct = f"{s['human_accuracy_rate'] * 100:.1f}%" if s["human_accuracy_rate"] is not None else "待核对"
    tiers = s["confidence_distribution"]

    cards_html: list[str] = []
    for it in payload["items"]:
        tier = it["confidence"]["tier"]
        pct = int(round(float(it["confidence"]["score"]) * 100))
        notes = html.escape(str(it["confidence"]["notes"] or ""))
        q = it["quad"]
        if it["image_files"]:
            svg_overlay = ""
            cb = it.get("crop_boxes")
            if isinstance(cb, dict) and cb.get("width") and cb.get("height") and cb.get("boxes"):
                bw_tot, bh_tot = int(cb["width"]), int(cb["height"])
                sw = max(6, int(round(min(bw_tot, bh_tot) / 180)))
                fsz = max(40, int(round(min(bw_tot, bh_tot) / 18)))
                rects = []
                for b in cb["boxes"]:
                    bx1, by1, bx2, by2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
                    tag = f"#{int(b['index']):02d}"
                    rects.append(
                        f'<rect x="{bx1}" y="{by1}" width="{max(1, bx2 - bx1)}" height="{max(1, by2 - by1)}" '
                        f'fill="none" stroke="#00e5ff" stroke-width="{sw}"/>'
                        f'<rect x="{bx1}" y="{max(0, by1 - int(fsz * 1.3))}" width="{int(fsz * 2.1)}" height="{int(fsz * 1.3)}" rx="6" fill="#0f172a"/>'
                        f'<text x="{bx1 + int(fsz * 1.05)}" y="{max(int(fsz * 0.95), by1 - int(fsz * 0.3))}" '
                        f'text-anchor="middle" font-size="{fsz}" font-weight="700" fill="#ffe600">{tag}</text>'
                    )
                svg_overlay = (
                    f'<svg class="box-overlay" viewBox="0 0 {bw_tot} {bh_tot}" '
                    f'style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;">{"".join(rects)}</svg>'
                )
            img_tag = f'<img src="{html.escape(it["image_files"][0])}" alt="item"/>{svg_overlay}'
        else:
            img_tag = '<div class="no-img">无图</div>'
        ref_links = ""
        if it["mercari_refs"]:
            li = []
            for r in it["mercari_refs"]:
                t = html.escape(r["title"][:44])
                p = f"¥{int(round(float(r['price_jpy']))):,} JPY" if r.get("price_jpy") else ""
                st_txt = "已售" if r.get("is_sold") else "在售"
                if r.get("url"):
                    li.append(f'<li><a href="{html.escape(r["url"])}" target="_blank">{t}</a> <span>{p} ({st_txt})</span></li>')
                else:
                    li.append(f"<li>{t} <span>{p} ({st_txt})</span></li>")
            ref_links = f'<ul class="refs">{"".join(li)}</ul>'

        cards_html.append(
            f"""
            <div class="card" data-tier="{tier}">
              <div class="thumb">{img_tag}</div>
              <div class="body">
                <div class="row-top">
                  <span class="id">#{it['id']}</span>
                  <span class="badge tier-{tier}">置信度 {pct}%</span>
                  <span class="badge acc-{it['accuracy_check']}">{html.escape(it['accuracy_check'])}</span>
                  <span class="price">¥{it['price_cny'] if it['price_cny'] is not None else '-'} × {it['quantity']}</span>
                </div>
                <h3>{html.escape(it['title'])}</h3>
                <div class="quad">
                  IP: <b>{html.escape(q['ip'] or '-')}</b> ·
                  角色: <b>{html.escape(q['character'] or '-')}</b> ·
                  柄名: <b>{html.escape(q['series'] or '-')}</b> ·
                  品类: <b>{html.escape(q['category'] or '-')}</b>
                </div>
                <div class="notes">置信说明：{notes}</div>
                {ref_links}
              </div>
            </div>
            """
        )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>谷子识别与查价细节报告</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; background:#f6f7fb; color:#1f2937; margin:0; padding:24px; }}
  .wrap {{ max-width:1180px; margin:0 auto; }}
  h1 {{ margin:0 0 8px; font-size:24px; }}
  .sub {{ color:#6b7280; margin-bottom:20px; font-size:13px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(5, 1fr); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:#fff; border-radius:10px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,.06); }}
  .kpi .lbl {{ font-size:12px; color:#6b7280; }}
  .kpi .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .filters {{ display:flex; gap:8px; margin-bottom:16px; }}
  .filters button {{ border:1px solid #d1d5db; background:#fff; padding:6px 14px; border-radius:999px; cursor:pointer; font-size:13px; }}
  .filters button.active {{ background:#111827; color:#fff; border-color:#111827; }}
  .card {{ display:flex; gap:16px; background:#fff; border-radius:12px; padding:14px; margin-bottom:12px; box-shadow:0 1px 3px rgba(0,0,0,.06); }}
  .thumb {{ position:relative; width:128px; height:128px; flex:0 0 128px; border-radius:8px; overflow:hidden; background:#f3f4f6; display:flex; align-items:center; justify-content:center; }}
  .thumb img {{ width:100%; height:100%; object-fit:cover; }}
  .body {{ flex:1; min-width:0; }}
  .row-top {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; }}
  .id {{ font-weight:700; color:#4b5563; }}
  .price {{ margin-left:auto; font-size:18px; font-weight:700; color:#dc2626; }}
  .badge {{ font-size:12px; padding:2px 8px; border-radius:999px; font-weight:600; }}
  .tier-high {{ background:#dcfce7; color:#166534; }}
  .tier-medium {{ background:#fef9c3; color:#854d0e; }}
  .tier-low {{ background:#fee2e2; color:#991b1b; }}
  .acc-correct {{ background:#e0f2fe; color:#075985; }}
  .acc-edited {{ background:#ede9fe; color:#5b21b6; }}
  .acc-wrong {{ background:#fee2e2; color:#991b1b; }}
  .acc-unchecked {{ background:#f3f4f6; color:#6b7280; }}
  h3 {{ margin:2px 0 6px; font-size:16px; }}
  .quad {{ font-size:13px; color:#374151; margin-bottom:4px; }}
  .notes {{ font-size:12px; color:#6b7280; margin-bottom:6px; }}
  .refs {{ margin:4px 0 0; padding-left:18px; font-size:12px; color:#4b5563; }}
  .refs a {{ color:#2563eb; text-decoration:none; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>谷子识别与查价细节报告</h1>
  <div class="sub">生成时间：{html.escape(payload['generated_at'])} · Schema v{html.escape(payload['schema_version'])} · 配套自动化文件：automation_payload.json</div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">上架款数 / 总件数</div><div class="val">{s['total_skus']} 款 / {s['total_pieces']} 件</div></div>
    <div class="kpi"><div class="lbl">总估值 (RMB)</div><div class="val">¥{s['total_estimated_cny']}</div></div>
    <div class="kpi"><div class="lbl">置信分布 (高/中/低)</div><div class="val">🟢{tiers['high']} 🟡{tiers['medium']} 🔴{tiers['low']}</div></div>
    <div class="kpi"><div class="lbl">人工复核准确率</div><div class="val">{acc_pct}</div></div>
    <div class="kpi"><div class="lbl">自动化状态</div><div class="val">Ready</div></div>
  </div>
  <div class="filters">
    <button class="active" onclick="filterTier('all', this)">全部 ({s['total_skus']})</button>
    <button onclick="filterTier('low', this)">🔴 仅低置信 ({tiers['low']})</button>
    <button onclick="filterTier('medium', this)">🟡 仅中置信 ({tiers['medium']})</button>
    <button onclick="filterTier('high', this)">🟢 仅高置信 ({tiers['high']})</button>
    <button id="btn-svg" onclick="toggleBoxes(this)" style="margin-left:auto;">隐藏原图 SVG 框标</button>
  </div>
  <div id="list">{"".join(cards_html)}</div>
</div>
<script>
function filterTier(tier, btn) {{
  document.querySelectorAll('.filters button:not(#btn-svg)').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(c => {{
    c.style.display = (tier === 'all' || c.dataset.tier === tier) ? 'flex' : 'none';
  }});
}}
let showSvg = true;
function toggleBoxes(btn) {{
  showSvg = !showSvg;
  document.querySelectorAll('.box-overlay').forEach(el => {{ el.style.display = showSvg ? 'block' : 'none'; }});
  btn.textContent = showSvg ? '隐藏原图 SVG 框标' : '显示原图 SVG 框标';
}}
</script>
</body>
</html>
"""
