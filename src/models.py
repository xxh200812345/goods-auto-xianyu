"""SQLite 数据层与状态机（见 docs/schema.md）。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

DEFAULT_DB_PATH = Path("data") / "goods.db"

STATUSES = (
    "raw",
    "identified",
    "pending_review",
    "approved",
    "skipped",
    "drafted",
    "published",
    "failed",
)

# 允许的状态流转；failed 可重试回 approved
TRANSITIONS: dict[str, set[str]] = {
    "raw": {"identified"},
    "identified": {"pending_review"},
    "pending_review": {"approved", "skipped"},
    "approved": {"drafted", "published", "failed"},
    "skipped": {"pending_review"},
    "drafted": {"published"},
    "published": set(),
    "failed": {"approved"},
}

JSON_FIELDS = ("image_paths", "raw_candidates")

UPDATABLE_FIELDS = {
    "batch_id", "image_paths", "jan_code", "raw_candidates", "ip_name",
    "character_name", "category", "condition", "title", "description",
    "ref_price_min", "ref_price_max", "suggested_price", "final_price",
    "xianyu_item_url", "error_msg",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT,
    image_paths TEXT NOT NULL DEFAULT '[]',
    jan_code TEXT,
    raw_candidates TEXT,
    ip_name TEXT,
    character_name TEXT,
    category TEXT,
    condition TEXT,
    title TEXT,
    description TEXT,
    ref_price_min REAL,
    ref_price_max REAL,
    suggested_price REAL,
    final_price REAL,
    status TEXT NOT NULL DEFAULT 'raw' CHECK (status IN (
        'raw','identified','pending_review','approved',
        'skipped','drafted','published','failed')),
    xianyu_item_url TEXT,
    error_msg TEXT,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_items_status ON items(status);

CREATE TABLE IF NOT EXISTS price_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    keyword TEXT NOT NULL,
    platform TEXT NOT NULL,
    listing_title TEXT,
    price_raw REAL,
    currency TEXT,
    price_cny REAL,
    is_sold BOOLEAN NOT NULL DEFAULT 0,
    source_url TEXT,
    scraped_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_price_keyword ON price_history(keyword);
"""


class InvalidTransition(ValueError):
    pass


def connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    if str(db_path) != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    for f in JSON_FIELDS:
        if d.get(f):
            d[f] = json.loads(d[f])
    return d


def add_item(conn: sqlite3.Connection, image_paths: Iterable[str],
             batch_id: str | None = None, **fields: Any) -> int:
    """导入一条新商品，状态为 raw。"""
    _check_fields(fields)
    fields["image_paths"] = list(image_paths)
    fields["batch_id"] = batch_id
    cols, vals = zip(*[(k, _encode(k, v)) for k, v in fields.items()])
    cur = conn.execute(
        f"INSERT INTO items ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
        vals,
    )
    conn.commit()
    return cur.lastrowid


def get_item(conn: sqlite3.Connection, item_id: int) -> dict[str, Any] | None:
    return _row_to_dict(
        conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
    )


def list_items(conn: sqlite3.Connection, status: str | None = None) -> list[dict[str, Any]]:
    if status is None:
        rows = conn.execute("SELECT * FROM items ORDER BY id").fetchall()
    else:
        _check_status(status)
        rows = conn.execute(
            "SELECT * FROM items WHERE status = ? ORDER BY id", (status,)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def update_item(conn: sqlite3.Connection, item_id: int, **fields: Any) -> None:
    """更新非状态字段；状态请用 transition。"""
    _check_fields(fields)
    if not fields:
        return
    sets = ", ".join(f"{k} = ?" for k in fields)
    vals = [_encode(k, v) for k, v in fields.items()]
    cur = conn.execute(
        f"UPDATE items SET {sets}, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
        (*vals, item_id),
    )
    if cur.rowcount == 0:
        raise KeyError(f"item {item_id} not found")
    conn.commit()


def transition(conn: sqlite3.Connection, item_id: int, new_status: str,
               **fields: Any) -> None:
    """按状态机变更状态，可同时更新其他字段（如 final_price / error_msg）。"""
    _check_status(new_status)
    _check_fields(fields)
    item = get_item(conn, item_id)
    if item is None:
        raise KeyError(f"item {item_id} not found")
    if new_status not in TRANSITIONS[item["status"]]:
        raise InvalidTransition(f"{item['status']} -> {new_status} 不允许")
    fields["status"] = new_status
    sets = ", ".join(f"{k} = ?" for k in fields)
    vals = [_encode(k, v) for k, v in fields.items()]
    conn.execute(
        f"UPDATE items SET {sets}, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
        (*vals, item_id),
    )
    conn.commit()


def _encode(key: str, value: Any) -> Any:
    if key in JSON_FIELDS and value is not None and not isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return value


def _check_status(status: str) -> None:
    if status not in STATUSES:
        raise ValueError(f"未知状态: {status}")


def _check_fields(fields: dict[str, Any]) -> None:
    bad = set(fields) - UPDATABLE_FIELDS
    if bad:
        raise ValueError(f"不允许的字段: {sorted(bad)}")


def add_price_records(conn: sqlite3.Connection,
                      records: Iterable[dict[str, Any]]) -> int:
    """批量写入跨平台历史价格记录，返回写入条数。"""
    rows = [
        (
            r["keyword"],
            r["platform"],
            r.get("listing_title"),
            r.get("price_raw"),
            r.get("currency"),
            r.get("price_cny"),
            1 if r.get("is_sold") else 0,
            r.get("source_url"),
        )
        for r in records
    ]
    if not rows:
        return 0
    conn.executemany(
        """
        INSERT INTO price_history
            (keyword, platform, listing_title, price_raw, currency, price_cny, is_sold, source_url)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def list_price_history(conn: sqlite3.Connection,
                       keyword: str | None = None,
                       platform: str | None = None,
                       limit: int = 100) -> list[dict[str, Any]]:
    """查询历史价格记录，按采集时间倒序返回。"""
    clauses: list[str] = []
    params: list[Any] = []
    if keyword is not None:
        clauses.append("keyword = ?")
        params.append(keyword)
    if platform is not None:
        clauses.append("platform = ?")
        params.append(platform)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    rows = conn.execute(
        f"SELECT * FROM price_history {where} ORDER BY scraped_at DESC, id DESC LIMIT ?",
        params,
    ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d["is_sold"] = bool(d["is_sold"])
        result.append(d)
    return result
