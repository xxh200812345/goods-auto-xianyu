"""外部识图适配器（SerpApi Google Lens）。"""
from __future__ import annotations

import os
from typing import Any

import httpx

SERPAPI_ENDPOINT = "https://serpapi.com/search.json"


class GoogleLensAdapter:
    """通过 SerpApi Google Lens 接口获取图片候选标题与来源链接。

    注意：SerpApi Google Lens 要求传入公网可访问的图片 URL。
    如未配置 SERPAPI_KEY 或未提供公网 URL，则安全返回空列表。
    """

    def __init__(
        self,
        api_key: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.api_key = (api_key or os.getenv("SERPAPI_KEY") or "").strip()
        self._client = client
        self._timeout = timeout

    @property
    def enabled(self) -> bool:
        return bool(self.api_key) and not self.api_key.startswith("your_")

    def search_by_url(self, image_url: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.enabled or not image_url.startswith(("http://", "https://")):
            return []

        own_client = self._client is None
        http = self._client or httpx.Client(timeout=self._timeout)
        try:
            resp = http.get(
                SERPAPI_ENDPOINT,
                params={
                    "engine": "google_lens",
                    "url": image_url,
                    "hl": "ja",
                    "country": "jp",
                    "api_key": self.api_key,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            matches = data.get("visual_matches") or []
            return [
                {
                    "title": str(m.get("title") or "").strip(),
                    "link": str(m.get("link") or "").strip(),
                    "source": str(m.get("source") or "").strip(),
                    "price": (m.get("price") or {}).get("value") if isinstance(m.get("price"), dict) else None,
                }
                for m in matches[:top_k]
                if m.get("title")
            ]
        finally:
            if own_client:
                http.close()
