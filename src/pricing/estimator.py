"""跨平台价格折算、离群值过滤与建议挂价估算。"""
from __future__ import annotations

from statistics import median
from typing import Iterable

from src.pricing.types import PriceListing


def convert_to_cny(listings: Iterable[PriceListing], fx_rate_jpy_cny: float) -> list[PriceListing]:
    """填充每条报价的人民币折算价 price_cny（保留 2 位小数）。"""
    result: list[PriceListing] = []
    for item in listings:
        if item.currency.upper() == "CNY":
            item.price_cny = round(float(item.price_raw), 2)
        elif item.currency.upper() == "JPY":
            item.price_cny = round(float(item.price_raw) * fx_rate_jpy_cny, 2)
        else:
            item.price_cny = None
        result.append(item)
    return result


def estimate_price_range(
    listings: Iterable[PriceListing],
    min_valid_cny: float = 3.0,
) -> tuple[float | None, float | None, float | None]:
    """根据报价列表计算 (ref_price_min, ref_price_max, suggested_price)。

    策略：
    1. 过滤无效价与极低引流价（< min_valid_cny）。
    2. 样本数 >= 4 时使用 IQR 剔除打包高价/异常低价离群值。
    3. 优先使用已售出（is_sold=True）样本计算建议价：
       - 已售出样本 >= 3：取已售出样本中位数；
       - 否则：已售出样本权重 x2 与在售样本混合取中位数。
    4. 参考区间取去离群值后的 P25 ~ P75（样本 < 4 时取 min ~ max）。
    """
    valid = [
        item for item in listings
        if item.price_cny is not None and item.price_cny >= min_valid_cny
    ]
    if not valid:
        return None, None, None

    all_prices = sorted(item.price_cny for item in valid if item.price_cny is not None)
    low_bound, high_bound = _iqr_bounds(all_prices)
    trimmed = [
        item for item in valid
        if item.price_cny is not None and low_bound <= item.price_cny <= high_bound
    ]
    if not trimmed:
        trimmed = valid

    trimmed_prices = sorted(item.price_cny for item in trimmed if item.price_cny is not None)
    sold_prices = sorted(
        item.price_cny for item in trimmed
        if item.is_sold and item.price_cny is not None
    )

    if len(trimmed_prices) >= 4:
        ref_min = _percentile(trimmed_prices, 0.25)
        ref_max = _percentile(trimmed_prices, 0.75)
    else:
        ref_min = trimmed_prices[0]
        ref_max = trimmed_prices[-1]

    if len(sold_prices) >= 3:
        suggested = median(sold_prices)
    else:
        weighted: list[float] = []
        for item in trimmed:
            assert item.price_cny is not None
            weighted.append(item.price_cny)
            if item.is_sold:
                weighted.append(item.price_cny)
        suggested = median(weighted)

    return round(ref_min, 1), round(ref_max, 1), round(suggested, 1)


def _iqr_bounds(sorted_vals: list[float]) -> tuple[float, float]:
    if len(sorted_vals) < 4:
        return sorted_vals[0], sorted_vals[-1]
    q1 = _percentile(sorted_vals, 0.25)
    q3 = _percentile(sorted_vals, 0.75)
    iqr = q3 - q1
    if iqr <= 0:
        return sorted_vals[0], sorted_vals[-1]
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def _percentile(sorted_vals: list[float], p: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac
