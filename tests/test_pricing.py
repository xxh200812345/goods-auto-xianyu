"""查价模块单元测试（全离线 mock，不依赖外网）。"""
from __future__ import annotations

import json

import httpx
import pytest

from src import models
from src.pricing.estimator import convert_to_cny, estimate_price_range
from src.pricing.mercari import MercariAdapter
from src.pricing.service import PriceService, build_keyword_from_item
from src.pricing.surugaya import parse_surugaya_html
from src.pricing.types import PriceListing


SURUGAYA_SAMPLE_HTML = """
<html><body>
<div class="item_box">
  <div class="item">
    <div class="title"><a href="/product/detail/1001">ちいかわ 缶バッジ A</a></div>
    <div class="item_price">
      <p>中古：￥610 税込</p>
      <p>定価：￥110</p>
      <p>マケプレ ￥870</p>
    </div>
  </div>
  <div class="item">
    <div class="title"><a href="https://www.suruga-ya.jp/product/detail/1002">ちいかわ 缶バッジ B</a></div>
    <div class="item_price">
      <p>中古通常価格 ¥2,080</p>
      <p>￥1,800 税込</p>
      <p>定価：￥330</p>
    </div>
  </div>
  <div class="item">
    <div class="title"><a href="/product/detail/1003">ちいかわ 缶バッジ 卖完款</a></div>
    <div class="item_price">
      <p>品切れ</p>
      <p>マケプレ ￥1,500</p>
    </div>
  </div>
</div>
</body></html>
"""


def test_parse_surugaya_html_extracts_real_selling_prices():
    rows = parse_surugaya_html(SURUGAYA_SAMPLE_HTML, keyword="ちいかわ 缶バッジ", limit=10)
    assert len(rows) == 3

    assert rows[0].listing_title == "ちいかわ 缶バッジ A"
    assert rows[0].price_raw == 610.0
    assert rows[0].is_sold is False
    assert rows[0].source_url == "https://www.suruga-ya.jp/product/detail/1001"

    # 跳过 中古通常価格 ¥2,080 与 定価 ¥330，取实际含税售价 ¥1,800
    assert rows[1].price_raw == 1800.0
    assert rows[1].is_sold is False

    # 缺货时标记 is_sold=True 并回退到マケプレ价
    assert rows[2].price_raw == 1500.0
    assert rows[2].is_sold is True


def test_mercari_adapter_dpop_and_dedup():
    seen_statuses: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("DPoP")
        assert request.headers.get("X-Platform") == "web"
        payload = json.loads(request.content.decode("utf-8"))
        status = payload["searchCondition"]["status"][0]
        seen_statuses.append(status)
        if status == "STATUS_SOLD_OUT":
            items = [
                {"id": "m1", "name": "商品1", "price": "1000", "status": "ITEM_STATUS_SOLD_OUT"},
                {"id": "m2", "name": "商品2", "price": "1500", "status": "ITEM_STATUS_SOLD_OUT"},
            ]
        else:
            items = [
                {"id": "m2", "name": "重复商品2", "price": "1500", "status": "ITEM_STATUS_ON_SALE"},
                {"id": "m3", "name": "商品3", "price": "2000", "status": "ITEM_STATUS_ON_SALE"},
            ]
        return httpx.Response(200, json={"items": items})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = MercariAdapter(client=client)
    rows = adapter.search("テスト 缶バッジ", limit=6)

    assert seen_statuses == ["STATUS_SOLD_OUT", "STATUS_ON_SALE"]
    assert [r.source_url for r in rows] == [
        "https://jp.mercari.com/item/m1",
        "https://jp.mercari.com/item/m2",
        "https://jp.mercari.com/item/m3",
    ]
    assert [r.is_sold for r in rows] == [True, True, False]
    assert [r.price_raw for r in rows] == [1000.0, 1500.0, 2000.0]


def test_estimator_trims_outliers_and_prioritizes_sold():
    listings = [
        # 引流 1 元价（应过滤）
        PriceListing("k", "mercari", "引流", 1.0, "CNY", False, ""),
        # 正常已售出价格
        PriceListing("k", "mercari", "s1", 40.0, "CNY", True, ""),
        PriceListing("k", "mercari", "s2", 45.0, "CNY", True, ""),
        PriceListing("k", "mercari", "s3", 50.0, "CNY", True, ""),
        # 在售偏高价
        PriceListing("k", "surugaya", "o1", 70.0, "CNY", False, ""),
        # 捆绑打包离群超高价（应被 IQR 剔除）
        PriceListing("k", "mercari", "bundle", 500.0, "CNY", False, ""),
    ]
    convert_to_cny(listings, fx_rate_jpy_cny=0.05)
    ref_min, ref_max, suggested = estimate_price_range(listings)

    # 3 条有效已售样本的中位数 = 45.0，且 500 元打包价不会拉高区间
    assert suggested == 45.0
    assert ref_min is not None and ref_max is not None
    assert 40.0 <= ref_min <= 45.0
    assert 45.0 <= ref_max <= 70.0


def test_price_service_persists_history_and_transitions_item():
    class FakeMercari:
        platform = "mercari"

        def search(self, keyword: str, limit: int = 15) -> list[PriceListing]:
            return [
                PriceListing(keyword, "mercari", "sold1", 1000.0, "JPY", True, "u1"),
                PriceListing(keyword, "mercari", "sold2", 1200.0, "JPY", True, "u2"),
                PriceListing(keyword, "mercari", "sold3", 1400.0, "JPY", True, "u3"),
            ]

    class BrokenAdapter:
        platform = "surugaya"

        def search(self, keyword: str, limit: int = 15) -> list[PriceListing]:
            raise RuntimeError("simulated timeout")

    conn = models.connect(":memory:")
    item_id = models.add_item(
        conn,
        ["img1.jpg"],
        ip_name="ちいかわ",
        character_name="ハチワレ",
        category="缶バッジ",
    )
    models.transition(conn, item_id, "identified")

    service = PriceService(
        adapters={"mercari": FakeMercari(), "surugaya": BrokenAdapter()},
        fx_provider=lambda: 0.05,
    )
    summary = service.price_item(conn, item_id)

    assert summary.keyword == "ちいかわ ハチワレ 缶バッジ"
    assert summary.total_count == 3
    assert summary.sold_count == 3
    assert summary.suggested_price == 60.0  # 1200 JPY * 0.05
    assert "surugaya" in summary.errors

    # 商品已推进至 pending_review 且价格字段已写入
    item = models.get_item(conn, item_id)
    assert item is not None
    assert item["status"] == "pending_review"
    assert item["suggested_price"] == 60.0
    assert item["ref_price_min"] == 50.0
    assert item["ref_price_max"] == 70.0

    # price_history 表已落库
    history = models.list_price_history(conn, keyword=summary.keyword)
    assert len(history) == 3
    assert all(h["is_sold"] is True for h in history)


def test_build_keyword_prefers_jan_code():
    assert build_keyword_from_item({"jan_code": "4549660123456", "title": "ignored"}) == "4549660123456"
    assert build_keyword_from_item({"title": "排球少年 吧唧"}) == "排球少年 吧唧"
