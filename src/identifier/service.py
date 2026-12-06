"""识别整理服务编排：照片导入 -> 判 Set / 查 Set -> 切单品 -> 继承上下文逐件识别 -> identified。"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from src import models
from src.identifier.barcode import scan_jan_code
from src.identifier.catalog import resolve_ip_scope, score_candidate_for_ip
from src.identifier.cropper import crop_goods_photo
from src.identifier.lens import GoogleLensAdapter
from src.identifier.llm import LLMCleaner, build_offline_copy
from src.identifier.preprocess import compress_image_to_base64
from src.identifier.refiner import OllamaRefiner
from src.identifier.vision import OllamaVisionIdentifier
from src.pricing.mercari import MercariAdapter

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class IdentifierService:
    """负责将原始照片导入数据库并完成 Set-First 两阶段识别与结构化清洗（raw -> identified）。"""

    def __init__(
        self,
        lens: GoogleLensAdapter | None = None,
        llm: LLMCleaner | None = None,
        vision: OllamaVisionIdentifier | None = None,
        refiner: OllamaRefiner | None = None,
        mercari: MercariAdapter | None = None,
        cropped_root: str | Path = Path("data") / "cropped",
        enable_image_search: bool = False,
        crop_backend: str | None = None,
        enable_char_gallery: bool = True,
        char_gallery_root: str | Path = Path("data") / "char_gallery",
        dedup_children: bool = True,
        dedup_backend: str | None = None,
        dedup_threshold: float = 0.79,
    ) -> None:
        self.lens = lens or GoogleLensAdapter()
        self.llm = llm or LLMCleaner()
        self.vision = vision
        self.refiner = refiner
        self.mercari = mercari if mercari is not None else (MercariAdapter() if enable_image_search else None)
        self.cropped_root = Path(cropped_root)
        self.crop_backend = crop_backend
        self.enable_char_gallery = enable_char_gallery
        self.char_gallery_root = Path(char_gallery_root)
        self.dedup_children = dedup_children
        self.dedup_backend = dedup_backend
        self.dedup_threshold = dedup_threshold
        self._gallery_matchers: dict[str, Any] = {}

    def _match_character_gallery(self, image_path: Path | None, ip_scope: str | None) -> list[dict[str, Any]]:
        if not self.enable_char_gallery or image_path is None or not ip_scope:
            return []
        prof = resolve_ip_scope(ip_scope)
        key = prof.key if prof else ip_scope.strip().lower()
        if not key:
            return []
        if key not in self._gallery_matchers:
            try:
                from src.identifier.char_gallery import CharacterGalleryMatcher

                matcher = CharacterGalleryMatcher(key, gallery_root=self.char_gallery_root)
                self._gallery_matchers[key] = matcher if matcher.is_ready else None
            except Exception:
                self._gallery_matchers[key] = None
        matcher = self._gallery_matchers.get(key)
        if matcher is None:
            return []
        try:
            return matcher.match_as_dicts(image_path, top_k=3)
        except Exception:
            return []

    def import_photos(
        self,
        conn: sqlite3.Connection,
        paths: Iterable[str | Path],
        *,
        batch_id: str | None = None,
        auto_crop: bool = False,
        from_crops: bool = False,
        ip_scope: str | None = None,
    ) -> list[int]:
        """导入单张照片或目录中的图片到 items 表（状态 raw），返回新建 item_id 列表。

        当 `from_crops=True` 时，将输入目录视为「外部工具（如 WorkBuddy/手机抠图）已切好的单品图」，
        自动执行去重合并复数并记录 quantity，后续识别阶段不再二次切图。
        """
        batch = batch_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        image_files = _expand_image_paths(paths)
        created_ids: list[int] = []

        resolved_ip = _format_ip_scope(ip_scope)
        extra: dict[str, Any] = {}
        if resolved_ip:
            extra["ip_name"] = resolved_ip

        if from_crops and len(image_files) > 1 and self.dedup_children:
            # 将外部单品切图目录直接做全局去重并按代表图 + quantity 入库
            src_parents = {p.parent for p in image_files}
            if len(src_parents) == 1:
                try:
                    from src.identifier.dedup import deduplicate_crops

                    dedup_out = self.cropped_root / batch / "_external_dedup"
                    manifest = deduplicate_crops(
                        next(iter(src_parents)),
                        dedup_out,
                        scope="global",
                        backend=self.dedup_backend,
                        threshold=self.dedup_threshold,
                        save_gallery=False,
                    )
                    clusters = manifest.get("clusters") or []
                    if clusters:
                        for cl in clusters:
                            rep = cl.get("representative")
                            if not rep:
                                continue
                            qty = max(1, int(cl.get("count", 1)))
                            created_ids.append(
                                models.add_item(
                                    conn,
                                    [str(rep)],
                                    batch_id=batch,
                                    item_type="single",
                                    sell_mode="single",
                                    quantity=qty,
                                    **extra,
                                )
                            )
                        return created_ids
                except Exception:
                    pass

        for img_path in image_files:
            if auto_crop and not from_crops:
                cropped = crop_goods_photo(
                    img_path,
                    self.cropped_root / batch,
                    backend=self.crop_backend,
                )
                for c_path in cropped:
                    created_ids.append(models.add_item(conn, [str(c_path)], batch_id=batch, **extra))
            else:
                item_extra = dict(extra)
                if from_crops:
                    item_extra.setdefault("item_type", "single")
                    item_extra.setdefault("sell_mode", "single")
                created_ids.append(models.add_item(conn, [str(img_path)], batch_id=batch, **item_extra))
        return created_ids

    def identify_item(
        self,
        conn: sqlite3.Connection,
        item_id: int,
        *,
        hint: str | None = None,
        ip_scope: str | None = None,
        image_url: str | None = None,
        condition: str = "仅拆检无明显瑕",
        split_groups: bool = True,
        parent_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """识别单条 raw 商品并推进到 identified；若判定为多件合照且开启 split_groups，自动切图并识别子单品。"""
        item = models.get_item(conn, item_id)
        if item is None:
            raise KeyError(f"item {item_id} not found")

        effective_ip_scope = (
            ip_scope
            or (parent_context or {}).get("ip_name")
            or item.get("ip_name")
            or None
        )

        # 1. JAN 条码扫描
        jan_code = item.get("jan_code")
        image_paths = list(item.get("image_paths") or [])
        if not jan_code:
            for p in image_paths:
                jan_code = scan_jan_code(p)
                if jan_code:
                    break

        candidates = list(item.get("raw_candidates") or [])
        primary_img = next((Path(p) for p in image_paths if Path(p).exists()), None)

        # 2. 本地视觉模型识图（qwen2.5vl:7b）
        vision_info: dict[str, Any] | None = None
        if self.vision is not None and primary_img is not None:
            vision_info = self.vision.analyze_image(primary_img)
            candidates.insert(0, {"source": f"ollama:{self.vision.model}", **vision_info})

        # 3. Mercari JP 原生以图搜图（免图床、零费用）
        image_search_hits: list[dict[str, Any]] = []
        if self.mercari is not None and primary_img is not None:
            try:
                b64 = compress_image_to_base64(primary_img, max_side=384, quality=78)
                raw_hits = self.mercari.search_by_image(b64, limit=10)
                raw_hits.sort(
                    key=lambda h: score_candidate_for_ip(str(h.get("title") or ""), effective_ip_scope),
                    reverse=True,
                )
                image_search_hits = raw_hits
                candidates.extend(raw_hits[:8])
            except Exception:
                pass

        # 4. 可选 Google Lens 兜底
        if not any(c.get("link") for c in candidates) and image_url and self.lens.enabled:
            lens_hits = self.lens.search_by_url(image_url)
            candidates.extend(lens_hits)
            image_search_hits.extend(lens_hits)

        # 4.5 角色参考图特征库匹配（仅对单品或非整桌合影启用，若对应 IP 已建库则零成本提准）
        visual_char_matches: list[dict[str, Any]] = []
        if primary_img is not None and effective_ip_scope and not (vision_info or {}).get("is_group_photo"):
            visual_char_matches = self._match_character_gallery(primary_img, effective_ip_scope)
            if visual_char_matches:
                candidates.insert(0, {"source": "char_gallery", "matches": visual_char_matches})

        # 5. 约束精炼与四元组标准化（优先 OllamaRefiner / 词典确定性纠偏；兼容外部 OpenAI LLMCleaner）
        use_refiner_flow = (
            self.refiner is not None
            or effective_ip_scope is not None
            or parent_context is not None
            or bool(image_search_hits)
        )

        if self.llm.enabled and not use_refiner_flow:
            copy_fields = self.llm.generate(
                jan_code=jan_code,
                raw_candidates=candidates,
                hint=hint or item.get("title"),
                condition=(vision_info or {}).get("condition") or condition,
            )
            group_kind = "single"
        elif use_refiner_flow:
            refiner = self.refiner or OllamaRefiner()
            # 避免在多子项切图循环中反复在 qwen2.5vl(6GB) 与 qwen3:30b(18GB) 间抖动显存：
            # 子单品先用词典+父组继承+以图搜图确定性精炼，仅当未命中角色时再按需补调大模型。
            should_call_llm = self.refiner is not None and (parent_context is None)
            refined = refiner.refine(
                ip_scope=effective_ip_scope,
                parent_context=parent_context,
                vision_info=vision_info,
                image_candidates=image_search_hits,
                visual_char_matches=visual_char_matches,
                jan_code=jan_code,
                hint=hint or item.get("title"),
                condition=(vision_info or {}).get("condition") or condition,
                use_llm=should_call_llm,
            )
            if self.refiner is not None and parent_context is not None and not refined.get("character_name"):
                refined = refiner.refine(
                    ip_scope=effective_ip_scope,
                    parent_context=parent_context,
                    vision_info=vision_info,
                    image_candidates=image_search_hits,
                    visual_char_matches=visual_char_matches,
                    jan_code=jan_code,
                    hint=hint or item.get("title"),
                    condition=(vision_info or {}).get("condition") or condition,
                    use_llm=True,
                )
            group_kind = refined.pop("group_kind", "single")
            kw_jp = refined.pop("search_keyword_jp", "")
            if kw_jp:
                candidates.insert(0, {"source": "refiner", "search_keyword_jp": kw_jp, "group_kind": group_kind})
            copy_fields = refined
        elif vision_info:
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
            group_kind = "set_group" if vision_info.get("is_group_photo") else "single"
        else:
            copy_fields = build_offline_copy(
                jan_code=jan_code,
                raw_candidates=candidates,
                hint=hint or item.get("title"),
                condition=condition,
            )
            group_kind = "single"

        item_type = (
            "set_child"
            if (parent_context is not None or item.get("parent_id") is not None)
            else group_kind
        )
        sell_mode = "single" if item_type == "single" else (item.get("sell_mode") or "undecided")

        update_fields: dict[str, Any] = {
            "jan_code": jan_code,
            "raw_candidates": candidates or None,
            "item_type": item_type,
            "sell_mode": sell_mode,
            **copy_fields,
        }
        from src.identifier.confidence import compute_item_confidence

        conf_score, conf_tier, conf_notes = compute_item_confidence({**item, **update_fields})
        update_fields["confidence"] = conf_score
        update_fields["confidence_tier"] = conf_tier
        update_fields["confidence_notes"] = conf_notes

        if item["status"] == "raw":
            models.transition(conn, item_id, "identified", **update_fields)
        else:
            models.update_item(conn, item_id, **update_fields)

        updated_item = models.get_item(conn, item_id)
        assert updated_item is not None

        # 6. Set-First -> 切单品 -> 单图内同柄去重（合并复数并记录 quantity） -> 子项继承父组上下文逐件识别
        if (
            split_groups
            and parent_context is None
            and item.get("parent_id") is None
            and item_type in ("set_group", "mixed_group")
            and primary_img is not None
            and not models.list_children(conn, item_id)
        ):
            batch = updated_item.get("batch_id") or datetime.now().strftime("%Y%m%d_%H%M%S")
            crop_dir = self.cropped_root / batch / f"item_{item_id}"
            try:
                cropped = crop_goods_photo(
                    primary_img,
                    crop_dir,
                    backend=self.crop_backend,
                    save_debug=False,
                )
            except Exception:
                cropped = [primary_img]

            if len(cropped) > 1:
                unique_entries: list[tuple[Path, int]] = [(Path(p), 1) for p in cropped]
                if self.dedup_children:
                    try:
                        from src.identifier.dedup import deduplicate_crops

                        dedup_out = crop_dir / "_dedup"
                        effective_dedup_backend = self.dedup_backend or (
                            "phash" if self.crop_backend == "opencv" else None
                        )
                        manifest = deduplicate_crops(
                            crop_dir,
                            dedup_out,
                            scope="per_photo",
                            backend=effective_dedup_backend,
                            threshold=self.dedup_threshold,
                            save_gallery=False,
                        )
                        clusters = manifest.get("clusters") or []
                        dedup_entries = [
                            (Path(c["representative"]), max(1, int(c.get("count", 1))))
                            for c in clusters
                            if c.get("representative")
                        ]
                        if dedup_entries:
                            unique_entries = dedup_entries
                    except Exception:
                        pass

                child_ctx: dict[str, Any] = {
                    "parent_id": item_id,
                    "ip_name": updated_item.get("ip_name") or effective_ip_scope or "",
                }
                if item_type == "set_group":
                    child_ctx["series_name"] = updated_item.get("series_name") or ""
                    child_ctx["category"] = updated_item.get("category") or ""

                for c_path, qty in unique_entries:
                    child_id = models.add_item(
                        conn,
                        [str(c_path)],
                        batch_id=batch,
                        parent_id=item_id,
                        item_type="set_child",
                        quantity=qty,
                        ip_name=child_ctx["ip_name"] or None,
                        series_name=child_ctx.get("series_name") or None,
                    )
                    self.identify_item(
                        conn,
                        child_id,
                        ip_scope=effective_ip_scope,
                        condition=updated_item.get("condition") or condition,
                        split_groups=False,
                        parent_context=child_ctx,
                    )

        return updated_item

    def identify_all_raw(
        self,
        conn: sqlite3.Connection,
        *,
        hint: str | None = None,
        ip_scope: str | None = None,
        condition: str = "仅拆检无明显瑕",
        split_groups: bool = True,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        # 先处理顶层 raw 项（可能会自动切出并识别子项）
        for item in models.list_top_level_items(conn, "raw"):
            results.append(
                self.identify_item(
                    conn,
                    item["id"],
                    hint=hint,
                    ip_scope=ip_scope,
                    condition=condition,
                    split_groups=split_groups,
                )
            )
        # 再补处理预先用 --crop 导入的剩余 raw 子项
        for item in models.list_items(conn, "raw"):
            parent = models.get_item(conn, item["parent_id"]) if item.get("parent_id") else None
            p_ctx = (
                {
                    "parent_id": parent["id"],
                    "ip_name": parent.get("ip_name") or "",
                    "series_name": parent.get("series_name") or "",
                    "category": parent.get("category") or "",
                }
                if parent
                else None
            )
            results.append(
                self.identify_item(
                    conn,
                    item["id"],
                    hint=hint,
                    ip_scope=ip_scope,
                    condition=condition,
                    split_groups=False,
                    parent_context=p_ctx,
                )
            )
        return results


def _format_ip_scope(ip_scope: str | None) -> str | None:
    if not ip_scope or not ip_scope.strip():
        return None
    prof = resolve_ip_scope(ip_scope)
    if prof:
        return f"{prof.canonical_cn} {prof.canonical_jp}"
    return ip_scope.strip()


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
