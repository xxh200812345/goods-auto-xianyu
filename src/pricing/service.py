"""查价服务编排：多平台查询 -> 汇率折算 -> 区间估算 -> 入库与状态流转。"""
from __future__ import annotations

import sqlite3
from typing import Callable, Iterable, Mapping

from src import models
from src.pricing.estimator import convert_to_cny, estimate_price_range
from src.pricing.fx import get_jpy_to_cny_rate
from src.pricing.mercari import MercariAdapter
from src.pricing.surugaya import SurugayaAdapter
from src.pricing.types import PriceListing, PriceSummary, PricingAdapter


def default_adapters() -> dict[str, PricingAdapter]:
    return {
        "mercari": MercariAdapter(),
        "surugaya": SurugayaAdapter(),
    }


def build_keyword_from_item(item: dict) -> str:
    """从 items 表记录拼出查价关键词：优先 JAN 码，其次精炼/本地识图日文关键词，再其次 IP/角色/柄名/品类，最后标题。"""
    jan = (item.get("jan_code") or "").strip()
    if jan:
        return jan
    raw_cands = item.get("raw_candidates") or []
    for preferred_prefix in ("refiner", "ollama:"):
        for cand in raw_cands:
            if isinstance(cand, dict) and str(cand.get("source") or "").startswith(preferred_prefix):
                kw_jp = str(cand.get("search_keyword_jp") or "").strip()
                if kw_jp:
                    return kw_jp
    for cand in raw_cands:
        if isinstance(cand, dict):
            kw_jp = str(cand.get("search_keyword_jp") or "").strip()
            if kw_jp:
                return kw_jp
    parts = [
        (item.get("ip_name") or "").strip(),
        (item.get("character_name") or "").strip(),
        (item.get("series_name") or "").strip(),
        (item.get("category") or "").strip(),
    ]
    joined = " ".join(p for p in parts if p)
    if joined:
        return joined
    return (item.get("title") or "").strip()


class PriceService:
    """跨平台查价编排器。"""

    def __init__(
        self,
        adapters: Mapping[str, PricingAdapter] | None = None,
        fx_provider: Callable[[], float] = get_jpy_to_cny_rate,
    ) -> None:
        self.adapters: dict[str, PricingAdapter] = dict(adapters or default_adapters())
        self.fx_provider = fx_provider

    def price_keyword(
        self,
        keyword: str,
        platforms: Iterable[str] | None = None,
        limit_per_platform: int = 15,
        conn: sqlite3.Connection | None = None,
        save_to_db: bool = True,
    ) -> PriceSummary:
        keyword = keyword.strip()
        if not keyword:
            raise ValueError("查价关键词不能为空")

        selected = list(platforms) if platforms is not None else list(self.adapters.keys())
        fx_rate = self.fx_provider()

        listings: list[PriceListing] = []
        errors: dict[str, str] = {}
        for name in selected:
            adapter = self.adapters.get(name)
            if adapter is None:
                errors[name] = f"未知平台适配器: {name}"
                continue
            try:
                rows = adapter.search(keyword, limit=limit_per_platform)
                listings.extend(rows)
            except Exception as exc:
                errors[name] = str(exc)

        convert_to_cny(listings, fx_rate)
        ref_min, ref_max, suggested = estimate_price_range(listings)

        if conn is not None and save_to_db and listings:
            models.add_price_records(conn, (item.to_record() for item in listings))

        sold_count = sum(1 for x in listings if x.is_sold)
        return PriceSummary(
            keyword=keyword,
            fx_rate_jpy_cny=fx_rate,
            total_count=len(listings),
            sold_count=sold_count,
            on_sale_count=len(listings) - sold_count,
            ref_price_min=ref_min,
            ref_price_max=ref_max,
            suggested_price=suggested,
            listings=listings,
            errors=errors,
        )

    def price_item(
        self,
        conn: sqlite3.Connection,
        item_id: int,
        platforms: Iterable[str] | None = None,
        limit_per_platform: int = 15,
        keyword_override: str | None = None,
    ) -> PriceSummary:
        """为单条已识别商品查价、写 price_history，并将状态推进至 pending_review。"""
        item = models.get_item(conn, item_id)
        if item is None:
            raise KeyError(f"item {item_id} not found")

        keyword = (keyword_override or "").strip() or build_keyword_from_item(item)
        if not keyword:
            raise ValueError(f"item {item_id} 缺少可用于查价的关键词或 JAN 码")

        summary = self.price_keyword(
            keyword,
            platforms=platforms,
            limit_per_platform=limit_per_platform,
            conn=conn,
            save_to_db=True,
        )
        # 若关键词检索无结果，回退使用 raw_candidates 中已采集的煤炉以图搜图价格信号
        if summary.total_count == 0:
            img_listings = _extract_image_search_listings(item, keyword)
            if img_listings:
                convert_to_cny(img_listings, summary.fx_rate_jpy_cny)
                ref_min, ref_max, suggested = estimate_price_range(img_listings)
                if conn is not None:
                    models.add_price_records(conn, (r.to_record() for r in img_listings))
                sold_cnt = sum(1 for x in img_listings if x.is_sold)
                summary = PriceSummary(
                    keyword=keyword,
                    fx_rate_jpy_cny=summary.fx_rate_jpy_cny,
                    total_count=len(img_listings),
                    sold_count=sold_cnt,
                    on_sale_count=len(img_listings) - sold_cnt,
                    ref_price_min=ref_min,
                    ref_price_max=ref_max,
                    suggested_price=suggested,
                    listings=img_listings,
                    errors=summary.errors,
                )
        price_fields: dict[str, Any] = {
            "ref_price_min": summary.ref_price_min,
            "ref_price_max": summary.ref_price_max,
            "suggested_price": summary.suggested_price,
        }
        from src.identifier.confidence import compute_item_confidence

        conf_score, conf_tier, conf_notes = compute_item_confidence({**item, **price_fields})
        price_fields["confidence"] = conf_score
        price_fields["confidence_tier"] = conf_tier
        price_fields["confidence_notes"] = conf_notes
        if item["status"] == "identified":
            models.transition(conn, item_id, "pending_review", **price_fields)
        else:
            models.update_item(conn, item_id, **price_fields)
        return summary

    def price_all_identified(
        self,
        conn: sqlite3.Connection,
        platforms: Iterable[str] | None = None,
        limit_per_platform: int = 15,
    ) -> list[tuple[int, PriceSummary]]:
        """批量为所有 identified 状态商品查价并推进到 pending_review。"""
        results: list[tuple[int, PriceSummary]] = []
        for item in models.list_items(conn, "identified"):
            summary = self.price_item(
                conn,
                item["id"],
                platforms=platforms,
                limit_per_platform=limit_per_platform,
            )
            results.append((item["id"], summary))
        return results


def _extract_image_search_listings(item: dict, keyword: str) -> list[PriceListing]:
    out: list[PriceListing] = []
    for cand in item.get("raw_candidates") or []:
        if not isinstance(cand, dict) or cand.get("source") != "mercari_image_search":
            continue
        title = str(cand.get("title") or "").strip()
        if "専用" in title:
            continue
        price = cand.get("price_jpy")
        if price is None:
            continue
        try:
            price_val = float(price)
        except (TypeError, ValueError):
            continue
        if price_val <= 0:
            continue
        out.append(
            PriceListing(
                keyword=keyword,
                platform="mercari",
                listing_title=title,
                price_raw=price_val,
                currency="JPY",
                is_sold=bool(cand.get("is_sold")),
                source_url=str(cand.get("link") or ""),
            )
        )
    return out
