"""煤炉（Mercari JP）查价适配器：基于 v2/entities:search + ES256 DPoP。"""
from __future__ import annotations

import base64
import json
import time
import uuid
from typing import Any

import httpx
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

from src.pricing.types import PriceListing

MERCARI_SEARCH_URL = "https://api.mercari.jp/v2/entities:search"
MERCARI_IMAGE_SEARCH_URL = "https://api.mercari.jp/v2/entities:imageSearch"
DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def make_dpop_token(url: str, method: str = "POST", device_uuid: str | None = None) -> str:
    """生成 Mercari JP Web API 所需的临时 ES256 DPoP JWT。"""
    key = ec.generate_private_key(ec.SECP256R1())
    nums = key.public_key().public_numbers()
    jwk = {
        "crv": "P-256",
        "kty": "EC",
        "x": _b64u(nums.x.to_bytes(32, "big")),
        "y": _b64u(nums.y.to_bytes(32, "big")),
    }
    header = {"typ": "dpop+jwt", "alg": "ES256", "jwk": jwk}
    payload = {
        "iat": int(time.time()),
        "jti": str(uuid.uuid4()),
        "htu": url,
        "htm": method.upper(),
        "uuid": device_uuid or str(uuid.uuid4()),
    }
    signing_input = (
        f"{_b64u(json.dumps(header, separators=(',', ':')).encode())}."
        f"{_b64u(json.dumps(payload, separators=(',', ':')).encode())}"
    )
    der_sig = key.sign(signing_input.encode("ascii"), ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(der_sig)
    raw_sig = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    return f"{signing_input}.{_b64u(raw_sig)}"


class MercariAdapter:
    """Mercari JP 查价器，分别拉取已售出（SOLD_OUT）与在售（ON_SALE）商品。"""

    platform = "mercari"

    def __init__(
        self,
        client: httpx.Client | None = None,
        timeout: float = 12.0,
        include_sold: bool = True,
        include_on_sale: bool = True,
    ) -> None:
        self._client = client
        self._timeout = timeout
        self.include_sold = include_sold
        self.include_on_sale = include_on_sale

    def search(self, keyword: str, limit: int = 15) -> list[PriceListing]:
        keyword = keyword.strip()
        if not keyword or limit <= 0:
            return []

        own_client = self._client is None
        http = self._client or httpx.Client(timeout=self._timeout)
        try:
            listings: list[PriceListing] = []
            statuses: list[tuple[str, bool, int]] = []
            if self.include_sold and self.include_on_sale:
                sold_limit = max(1, (limit * 2) // 3)
                sale_limit = max(1, limit - sold_limit)
                statuses = [
                    ("STATUS_SOLD_OUT", True, sold_limit),
                    ("STATUS_ON_SALE", False, sale_limit),
                ]
            elif self.include_sold:
                statuses = [("STATUS_SOLD_OUT", True, limit)]
            elif self.include_on_sale:
                statuses = [("STATUS_ON_SALE", False, limit)]

            seen_ids: set[str] = set()
            for status_flag, is_sold, page_size in statuses:
                items = self._query_once(http, keyword, status_flag, page_size)
                for raw in items:
                    item_id = str(raw.get("id", "")).strip()
                    if not item_id or item_id in seen_ids:
                        continue
                    price = _parse_price(raw.get("price"))
                    if price is None or price <= 0:
                        continue
                    seen_ids.add(item_id)
                    status_str = str(raw.get("status", ""))
                    sold = is_sold or ("SOLD_OUT" in status_str)
                    listings.append(
                        PriceListing(
                            keyword=keyword,
                            platform=self.platform,
                            listing_title=str(raw.get("name", "")).strip(),
                            price_raw=price,
                            currency="JPY",
                            is_sold=sold,
                            source_url=f"https://jp.mercari.com/item/{item_id}",
                        )
                    )
            return listings
        finally:
            if own_client:
                http.close()

    def _query_once(
        self,
        http: httpx.Client,
        keyword: str,
        status_flag: str,
        page_size: int,
    ) -> list[dict[str, Any]]:
        headers = {
            "DPoP": make_dpop_token(MERCARI_SEARCH_URL, "POST"),
            "X-Platform": "web",
            "Accept": "application/json, text/plain, */*",
            "Content-Type": "application/json",
            "User-Agent": DEFAULT_UA,
        }
        body = {
            "userId": "",
            "pageSize": min(max(page_size, 1), 60),
            "pageToken": "",
            "searchSessionId": uuid.uuid4().hex,
            "indexRouting": "INDEX_ROUTING_UNSPECIFIED",
            "searchCondition": {
                "keyword": keyword,
                "excludeKeyword": "",
                "sort": "SORT_SCORE",
                "order": "ORDER_DESC",
                "status": [status_flag],
                "sizeId": [],
                "categoryId": [],
                "brandId": [],
                "sellerId": [],
                "priceMin": 0,
                "priceMax": 0,
                "itemConditionId": [],
                "shippingPayerId": [],
                "shippingFromArea": [],
                "shippingMethod": [],
                "colorId": [],
                "hasCoupon": False,
                "attributes": [],
                "itemTypes": [],
                "skuIds": [],
            },
            "defaultDatasets": ["DATASET_TYPE_MERCARI"],
            "serviceFrom": "suruga",
            "withItemBrand": True,
            "withItemSize": False,
            "withItemPromotions": True,
            "withItemSizes": True,
            "withShopname": False,
        }
        resp = http.post(MERCARI_SEARCH_URL, headers=headers, json=body)
        resp.raise_for_status()
        data = resp.json()
        return list(data.get("items") or [])

    def search_by_image(
        self,
        image_b64: str,
        *,
        limit: int = 12,
        keyword: str = "",
        max_retry_sleep: float = 0.5,
    ) -> list[dict[str, Any]]:
        """使用 Mercari JP 原生 v2/entities:imageSearch 以图搜图（免图床、零费用）。

        返回候选列表，每条包含 id / title / price_jpy / is_sold / link / thumbnail。
        先查已售出（SOLD_OUT），再复用返回的 image_id 查在售（ON_SALE），避免重复上传图片。
        """
        if not image_b64 or limit <= 0:
            return []

        own_client = self._client is None
        http = self._client or httpx.Client(timeout=max(self._timeout, 20.0))
        try:
            statuses: list[tuple[str, bool, int]] = []
            if self.include_sold and self.include_on_sale:
                sold_limit = max(1, (limit * 2) // 3)
                sale_limit = max(1, limit - sold_limit)
                statuses = [
                    ("STATUS_SOLD_OUT", True, sold_limit),
                    ("STATUS_ON_SALE", False, sale_limit),
                ]
            elif self.include_sold:
                statuses = [("STATUS_SOLD_OUT", True, limit)]
            elif self.include_on_sale:
                statuses = [("STATUS_ON_SALE", False, limit)]

            results: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            image_id: str | None = None
            session_id = uuid.uuid4().hex
            device_uuid = str(uuid.uuid4())

            for idx, (status_flag, is_sold, page_size) in enumerate(statuses):
                if idx > 0 and max_retry_sleep > 0:
                    time.sleep(max_retry_sleep)
                raw_items, returned_image_id = self._query_image_once(
                    http,
                    photo_b64=None if image_id else image_b64,
                    image_id=image_id,
                    status_flag=status_flag,
                    page_size=page_size,
                    keyword=keyword,
                    session_id=session_id,
                    device_uuid=device_uuid,
                )
                if returned_image_id and not image_id:
                    image_id = returned_image_id
                for raw in raw_items:
                    item_id = str(raw.get("id", "")).strip()
                    if not item_id or item_id in seen_ids:
                        continue
                    price = _parse_price(raw.get("price"))
                    if price is None or price <= 0:
                        continue
                    seen_ids.add(item_id)
                    status_str = str(raw.get("status", ""))
                    sold = is_sold or ("SOLD_OUT" in status_str)
                    thumbs = raw.get("thumbnails") or []
                    results.append(
                        {
                            "source": "mercari_image_search",
                            "id": item_id,
                            "title": str(raw.get("name", "")).strip(),
                            "price_jpy": price,
                            "is_sold": sold,
                            "link": f"https://jp.mercari.com/item/{item_id}",
                            "thumbnail": str(thumbs[0]) if thumbs else "",
                        }
                    )
            return results
        finally:
            if own_client:
                http.close()

    def _query_image_once(
        self,
        http: httpx.Client,
        *,
        photo_b64: str | None,
        image_id: str | None,
        status_flag: str,
        page_size: int,
        keyword: str,
        session_id: str,
        device_uuid: str,
    ) -> tuple[list[dict[str, Any]], str | None]:
        headers = {
            "DPoP": make_dpop_token(MERCARI_IMAGE_SEARCH_URL, "POST", device_uuid=device_uuid),
            "X-Platform": "web",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "ja",
            "Content-Type": "application/json",
            "User-Agent": DEFAULT_UA,
        }
        image_cond: dict[str, Any] = {
            "searchCondition": {
                "keyword": keyword,
                "excludeKeyword": "",
                "sort": "SORT_SIMILARITY",
                "order": "ORDER_DESC",
                "status": [status_flag],
                "sizeId": [],
                "categoryId": [],
                "brandId": [],
                "sellerId": [],
                "priceMin": 0,
                "priceMax": 0,
                "itemConditionId": [],
                "shippingPayerId": [],
                "shippingFromArea": [],
                "shippingMethod": [],
                "colorId": [],
                "hasCoupon": False,
                "attributes": [],
                "itemTypes": [],
                "skuIds": [],
                "shopIds": [],
                "excludeShippingMethodIds": [],
            }
        }
        if image_id:
            image_cond["imageId"] = image_id
        else:
            image_cond["photoBinary"] = photo_b64

        body = {
            "userId": "",
            "searchSessionId": session_id,
            "pageSize": min(max(page_size, 1), 30),
            "config": {"responseToggles": ["WITH_FILTERING", "WITH_CATEGORY_FACETS_SUGGEST"]},
            "imageSearchCondition": image_cond,
            "pageToken": "",
        }
        resp = http.post(MERCARI_IMAGE_SEARCH_URL, headers=headers, json=body)
        resp.raise_for_status()
        data = resp.json()
        ret_image_id = (data.get("image") or {}).get("id")
        return list(data.get("items") or []), (str(ret_image_id) if ret_image_id else None)


def _parse_price(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(str(val).replace(",", "").strip())
    except ValueError:
        return None
