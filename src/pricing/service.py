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
    """从 items 表记录拼出查价关键词：优先 JAN 码，其次本地识图日文关键词，再其次 IP/角色/品类，最后标题。"""
    jan = (item.get("jan_code") or "").strip()
    if jan:
        return jan
    for cand in item.get("raw_candidates") or []:
        if isinstance(cand, dict):
            kw_jp = str(cand.get("search_keyword_jp") or "").strip()
            if kw_jp:
                return kw_jp
    parts = [
        (item.get("ip_name") or "").strip(),
        (item.get("character_name") or "").strip(),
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
        price_fields = {
            "ref_price_min": summary.ref_price_min,
            "ref_price_max": summary.ref_price_max,
            "suggested_price": summary.suggested_price,
        }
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
