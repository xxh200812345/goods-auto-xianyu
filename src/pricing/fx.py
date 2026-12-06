"""JPY -> CNY 实时汇率获取（带内存缓存与兜底）。"""
from __future__ import annotations

import os
import time
from typing import Any

import httpx

DEFAULT_FALLBACK_JPY_TO_CNY = 0.046
_CACHE: dict[str, tuple[float, float]] = {}
_CACHE_TTL_SECONDS = 3600


def get_jpy_to_cny_rate(
    client: httpx.Client | None = None,
    fallback: float | None = None,
    use_cache: bool = True,
) -> float:
    """获取 1 JPY 兑换 CNY 的汇率；网络异常时回退到环境变量或默认值。"""
    now = time.monotonic()
    if use_cache and "JPY_CNY" in _CACHE:
        rate, ts = _CACHE["JPY_CNY"]
        if now - ts < _CACHE_TTL_SECONDS:
            return rate

    env_override = os.getenv("FX_JPY_TO_CNY")
    if env_override:
        try:
            rate = float(env_override)
            if rate > 0:
                _CACHE["JPY_CNY"] = (rate, now)
                return rate
        except ValueError:
            pass

    own_client = client is None
    http = client or httpx.Client(timeout=8.0, follow_redirects=True)
    try:
        rate = _fetch_from_providers(http)
        if rate is not None and rate > 0:
            _CACHE["JPY_CNY"] = (rate, now)
            return rate
    finally:
        if own_client:
            http.close()

    return fallback if fallback is not None else DEFAULT_FALLBACK_JPY_TO_CNY


def _fetch_from_providers(client: httpx.Client) -> float | None:
    providers: list[tuple[str, Any]] = [
        (
            "https://api.frankfurter.app/latest?from=JPY&to=CNY",
            lambda d: d.get("rates", {}).get("CNY"),
        ),
        (
            "https://open.er-api.com/v6/latest/JPY",
            lambda d: d.get("rates", {}).get("CNY"),
        ),
    ]
    for url, extract in providers:
        try:
            resp = client.get(url)
            if resp.status_code == 200:
                val = extract(resp.json())
                if val is not None and float(val) > 0:
                    return float(val)
        except Exception:
            continue
    return None
