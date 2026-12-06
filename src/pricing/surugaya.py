"""骏河屋（Surugaya JP）查价适配器：支持日文关键词与 JAN 条形码搜索。"""
from __future__ import annotations

import re

import httpx
from lxml import html

from src.pricing.types import PriceListing

SURUGAYA_SEARCH_URL = "https://www.suruga-ya.jp/search"
DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_YEN_RE = re.compile(r"[￥¥]\s*([\d,]+)")


class SurugayaAdapter:
    """骏河屋网页检索适配器，自动过滤“定価”并优先提取实际含税售价。"""

    platform = "surugaya"

    def __init__(
        self,
        client: httpx.Client | None = None,
        timeout: float = 12.0,
    ) -> None:
        self._client = client
        self._timeout = timeout

    def search(self, keyword: str, limit: int = 15) -> list[PriceListing]:
        keyword = keyword.strip()
        if not keyword or limit <= 0:
            return []

        own_client = self._client is None
        http = self._client or httpx.Client(
            timeout=self._timeout,
            follow_redirects=True,
            headers={"User-Agent": DEFAULT_UA},
        )
        try:
            queries = _build_surugaya_fallback_queries(keyword)
            for q in queries:
                resp = http.get(
                    SURUGAYA_SEARCH_URL,
                    params={"category": "", "search_word": q},
                )
                if resp.status_code == 404:
                    continue
                resp.raise_for_status()
                items = parse_surugaya_html(resp.text, keyword=q, limit=limit)
                if items:
                    return items
            return []
        finally:
            if own_client:
                http.close()


def _build_surugaya_fallback_queries(keyword: str) -> list[str]:
    """骏河屋长词（尤其带 セット）容易 404，按原词 -> 去セット -> 精简前2词自动回退。"""
    q0 = " ".join(keyword.split())
    queries = [q0]
    q1 = " ".join(tok for tok in q0.split() if tok not in ("セット", "まとめ", "全套"))
    if q1 and q1 not in queries:
        queries.append(q1)
    parts = q1.split() if q1 else q0.split()
    if len(parts) > 2:
        q2 = " ".join(parts[:2])
        if q2 not in queries:
            queries.append(q2)
    return queries


def parse_surugaya_html(
    html_text: str,
    keyword: str,
    limit: int = 15,
) -> list[PriceListing]:
    """解析骏河屋搜索页 HTML，提取商品标题、链接、实际售价与缺货状态。"""
    if not html_text.strip():
        return []
    doc = html.fromstring(html_text)
    nodes = doc.xpath("//div[contains(@class,'item_box')]/div[contains(@class,'item')]")
    listings: list[PriceListing] = []
    for node in nodes:
        if len(listings) >= limit:
            break
        title = " ".join(
            "".join(node.xpath(".//div[contains(@class,'title')]//a//text()")).split()
        )
        hrefs = node.xpath(".//div[contains(@class,'title')]//a/@href")
        url = hrefs[0].strip() if hrefs else ""
        if url.startswith("/"):
            url = f"https://www.suruga-ya.jp{url}"

        price_texts = [
            " ".join("".join(p.xpath(".//text()")).split())
            for p in node.xpath(".//div[contains(@class,'item_price')]//p")
        ]
        price, is_sold = _extract_surugaya_price(price_texts)
        if not title or price is None or price <= 0:
            continue

        listings.append(
            PriceListing(
                keyword=keyword,
                platform="surugaya",
                listing_title=title,
                price_raw=price,
                currency="JPY",
                is_sold=is_sold,
                source_url=url,
            )
        )
    return listings


def _extract_surugaya_price(texts: list[str]) -> tuple[float | None, bool]:
    """从 item_price 段落列表中提取实际售价（忽略定価、送料说明、タイムセール原价）。"""
    joined = " ".join(texts)
    is_sold = "品切れ" in joined

    main_price: float | None = None
    marketplace_price: float | None = None

    for line in texts:
        if not line:
            continue
        if "定価" in line or "送料" in line or "手数料" in line or "中古通常価格" in line:
            continue
        m = _YEN_RE.search(line)
        if not m:
            continue
        val = float(m.group(1).replace(",", ""))
        if "マケプレ" in line:
            if marketplace_price is None:
                marketplace_price = val
        elif "税込" in line or "中古" in line or "新品" in line:
            main_price = val
            break
        elif main_price is None:
            main_price = val

    return (main_price if main_price is not None else marketplace_price), is_sold
