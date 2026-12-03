"""终端确认工具：pending_review -> approved / skipped。"""
from __future__ import annotations

import sqlite3
from typing import Callable

from src import models


def review_item(conn: sqlite3.Connection, item: dict,
                ask: Callable[[str], str] = input,
                show: Callable[[str], None] = print) -> str:
    """交互确认单条商品，返回最终状态。
    输入: y/回车=确认, 数字=改价后确认, s=跳过, q=退出(保持待审)。
    """
    price = item["final_price"] or item["suggested_price"]
    show(
        f"\n[#{item['id']}] 图片: {item['image_paths']}\n"
        f"  标题: {item['title']}\n  文案: {item['description']}\n"
        f"  参考价: {item['ref_price_min']} ~ {item['ref_price_max']}  建议价: {item['suggested_price']}"
    )
    while True:
        ans = ask(f"确认价格 {price}？[y/回车=确认, 数字=改价, s=跳过, q=退出] ").strip().lower()
        if ans in ("", "y"):
            break
        if ans == "s":
            models.transition(conn, item["id"], "skipped")
            return "skipped"
        if ans == "q":
            return item["status"]
        try:
            price = float(ans)
            break
        except ValueError:
            show("无效输入")
    if price is None or price <= 0:
        show("价格未设置，无法确认")
        return item["status"]
    models.transition(conn, item["id"], "approved", final_price=price)
    return "approved"


def review_all(conn: sqlite3.Connection, **kw) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in models.list_items(conn, "pending_review"):
        status = review_item(conn, item, **kw)
        counts[status] = counts.get(status, 0) + 1
        if status == "pending_review":
            break
    return counts
