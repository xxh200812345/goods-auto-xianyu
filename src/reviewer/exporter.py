"""已批准（approved）商品一键导出上架包（CSV + JSON + 闲鱼复制文案 + 图片归档）。"""
from __future__ import annotations

import csv
import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from src import models


def export_approved_pack(
    conn: sqlite3.Connection,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """将数据库中所有 status='approved' 的商品导出为可直接上架的文件夹。"""
    items = models.list_items(conn, "approved")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(output_dir) if output_dir else Path("data") / "exports" / f"xianyu_pack_{ts}"
    img_dir = out_root / "images"
    out_root.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    exported_records: list[dict[str, Any]] = []
    md_lines: list[str] = [f"# 闲鱼待上架谷子清单（共 {len(items)} 件）\n"]

    for item in items:
        copied_imgs: list[str] = []
        for idx, raw_p in enumerate(item.get("image_paths") or [], start=1):
            src_p = Path(raw_p)
            if src_p.is_file():
                ext = src_p.suffix.lower() or ".jpg"
                dst_p = img_dir / f"item_{item['id']}_{idx}{ext}"
                shutil.copy2(src_p, dst_p)
                copied_imgs.append(str(dst_p.relative_to(out_root)).replace("\\", "/"))

        final_price = item.get("final_price")
        if final_price is None:
            final_price = item.get("suggested_price")

        rec = {
            "id": item["id"],
            "item_type": item.get("item_type") or "single",
            "sell_mode": item.get("sell_mode") or "single",
            "parent_id": item.get("parent_id"),
            "quantity": max(1, int(item.get("quantity") or 1)),
            "ip_name": item.get("ip_name") or "",
            "series_name": item.get("series_name") or "",
            "character_name": item.get("character_name") or "",
            "category": item.get("category") or "",
            "condition": item.get("condition") or "",
            "suggested_price": item.get("suggested_price"),
            "final_price": final_price,
            "title": item.get("title") or "",
            "description": item.get("description") or "",
            "images": "; ".join(copied_imgs),
        }
        exported_records.append(rec)

        md_lines.extend(
            [
                f"## #{rec['id']} {rec['title']}" + (f" ×{rec['quantity']}" if rec["quantity"] > 1 else ""),
                f"- **单价**：`¥{rec['final_price']}`（参考建议价：¥{rec['suggested_price']}） | **数量**：`×{rec['quantity']}`",
                f"- **四元组**：IP `{rec['ip_name']}` | 柄名 `{rec['series_name']}` | 角色 `{rec['character_name']}` | 品类 `{rec['category']}`",
                f"- **出物方式**：`{rec['sell_mode']}` | **图片**：`{rec['images'] or '无'}`",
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

    md_path = out_root / "copy_paste_guide.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "count": len(exported_records),
        "output_dir": str(out_root),
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "md_path": str(md_path),
    }
