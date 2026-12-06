"""识别整理服务编排：照片导入/切图 -> JAN 扫条码 -> 可选识图 -> LLM/模板生成文案 -> identified。"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterable

from src import models
from src.identifier.barcode import scan_jan_code
from src.identifier.cropper import crop_goods_photo
from src.identifier.lens import GoogleLensAdapter
from src.identifier.llm import LLMCleaner, build_offline_copy
from src.identifier.vision import OllamaVisionIdentifier

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class IdentifierService:
    """负责将原始照片导入数据库并完成信息结构化清洗（raw -> identified）。"""

    def __init__(
        self,
        lens: GoogleLensAdapter | None = None,
        llm: LLMCleaner | None = None,
        vision: OllamaVisionIdentifier | None = None,
        cropped_root: str | Path = Path("data") / "cropped",
    ) -> None:
        self.lens = lens or GoogleLensAdapter()
        self.llm = llm or LLMCleaner()
        self.vision = vision
        self.cropped_root = Path(cropped_root)

    def import_photos(
        self,
        conn: sqlite3.Connection,
        paths: Iterable[str | Path],
        *,
        batch_id: str | None = None,
        auto_crop: bool = False,
    ) -> list[int]:
        """导入单张照片或目录中的图片到 items 表（状态 raw），返回新建 item_id 列表。"""
        batch = batch_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        image_files = _expand_image_paths(paths)
        created_ids: list[int] = []

        for img_path in image_files:
            if auto_crop:
                cropped = crop_goods_photo(img_path, self.cropped_root / batch)
                for c_path in cropped:
                    created_ids.append(models.add_item(conn, [str(c_path)], batch_id=batch))
            else:
                created_ids.append(models.add_item(conn, [str(img_path)], batch_id=batch))
        return created_ids

    def identify_item(
        self,
        conn: sqlite3.Connection,
        item_id: int,
        *,
        hint: str | None = None,
        image_url: str | None = None,
        condition: str = "仅拆检无明显瑕",
    ) -> dict:
        """识别单条 raw 商品并推进到 identified。"""
        item = models.get_item(conn, item_id)
        if item is None:
            raise KeyError(f"item {item_id} not found")

        jan_code = item.get("jan_code")
        if not jan_code:
            for p in item.get("image_paths") or []:
                jan_code = scan_jan_code(p)
                if jan_code:
                    break

        candidates = list(item.get("raw_candidates") or [])
        vision_info: dict | None = None
        if self.vision is not None:
            for p in item.get("image_paths") or []:
                if Path(p).exists():
                    vision_info = self.vision.analyze_image(p)
                    candidates.insert(0, {"source": f"ollama:{self.vision.model}", **vision_info})
                    break

        if not any(c.get("link") for c in candidates) and image_url and self.lens.enabled:
            candidates.extend(self.lens.search_by_url(image_url))

        if vision_info and not self.llm.enabled:
            title_hint = (
                (hint or "").strip()
                or vision_info.get("title_cn")
                or vision_info.get("search_keyword_jp")
            )
            copy_fields = build_offline_copy(
                jan_code=jan_code,
                raw_candidates=candidates,
                hint=title_hint,
                condition=vision_info.get("condition") or condition,
            )
            if vision_info.get("ip_name_cn") or vision_info.get("ip_name_jp"):
                copy_fields["ip_name"] = vision_info.get("ip_name_cn") or vision_info.get("ip_name_jp")
            if vision_info.get("character_name"):
                copy_fields["character_name"] = vision_info["character_name"]
            if vision_info.get("category"):
                copy_fields["category"] = vision_info["category"]
            if vision_info.get("title_cn") and not hint:
                copy_fields["title"] = vision_info["title_cn"][:30]
        else:
            copy_fields = self.llm.generate(
                jan_code=jan_code,
                raw_candidates=candidates,
                hint=hint or item.get("title"),
                condition=(vision_info or {}).get("condition") or condition,
            )
        update_fields = {
            "jan_code": jan_code,
            "raw_candidates": candidates or None,
            **copy_fields,
        }

        if item["status"] == "raw":
            models.transition(conn, item_id, "identified", **update_fields)
        else:
            models.update_item(conn, item_id, **update_fields)
        return models.get_item(conn, item_id)  # type: ignore[return-value]

    def identify_all_raw(
        self,
        conn: sqlite3.Connection,
        *,
        hint: str | None = None,
        condition: str = "仅拆检无明显瑕",
    ) -> list[dict]:
        results: list[dict] = []
        for item in models.list_items(conn, "raw"):
            results.append(
                self.identify_item(conn, item["id"], hint=hint, condition=condition)
            )
        return results


def _expand_image_paths(paths: Iterable[str | Path]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in IMAGE_EXTS:
                    found.append(child)
        elif p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            found.append(p)
        else:
            raise FileNotFoundError(f"未找到有效图片路径: {p}")
    return found
