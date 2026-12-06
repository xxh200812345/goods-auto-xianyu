"""查价模块数据结构与适配器协议。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Protocol


@dataclass
class PriceListing:
    """单条跨平台商品报价记录。"""

    keyword: str
    platform: str
    listing_title: str
    price_raw: float
    currency: str  # "JPY" | "CNY"
    is_sold: bool
    source_url: str
    price_cny: float | None = None

    def to_record(self) -> dict:
        return asdict(self)


@dataclass
class PriceSummary:
    """单个关键词或商品的汇总查价结果。"""

    keyword: str
    fx_rate_jpy_cny: float
    total_count: int
    sold_count: int
    on_sale_count: int
    ref_price_min: float | None
    ref_price_max: float | None
    suggested_price: float | None
    listings: list[PriceListing] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)


class PricingAdapter(Protocol):
    platform: str

    def search(self, keyword: str, limit: int = 15) -> list[PriceListing]:
        ...
