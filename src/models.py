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

ITEM_TYPES = ("single", "set_group", "mixed_group", "set_child")
SELL_MODES = ("undecided", "single", "as_set", "split")

JSON_FIELDS = ("image_paths", "raw_candidates")

UPDATABLE_FIELDS = {
    "batch_id", "image_paths", "jan_code", "raw_candidates", "ip_name",
    "series_name", "character_name", "category", "parent_id", "item_type",
    "sell_mode", "quantity", "condition", "title", "description",
    "ref_price_min", "ref_price_max", "suggested_price", "final_price",
    "confidence", "confidence_tier", "confidence_notes", "accuracy_check",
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
    series_name TEXT,
    character_name TEXT,
    category TEXT,
    parent_id INTEGER REFERENCES items(id),
    item_type TEXT NOT NULL DEFAULT 'single',
    sell_mode TEXT NOT NULL DEFAULT 'undecided',
    quantity INTEGER NOT NULL DEFAULT 1,
    condition TEXT,
    title TEXT,
    description TEXT,
    ref_price_min REAL,
    ref_price_max REAL,
    suggested_price REAL,
    final_price REAL,
    confidence REAL,
    confidence_tier TEXT,
    confidence_notes TEXT,
    accuracy_check TEXT NOT NULL DEFAULT 'unchecked',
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

_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("series_name", "TEXT"),
    ("parent_id", "INTEGER"),
    ("item_type", "TEXT NOT NULL DEFAULT 'single'"),
    ("sell_mode", "TEXT NOT NULL DEFAULT 'undecided'"),
    ("quantity", "INTEGER NOT NULL DEFAULT 1"),
    ("confidence", "REAL"),
    ("confidence_tier", "TEXT"),
    ("confidence_notes", "TEXT"),
    ("accuracy_check", "TEXT NOT NULL DEFAULT 'unchecked'"),
)


class InvalidTransition(ValueError):
    pass


def connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    if str(db_path) != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    _ensure_columns(conn)
    return conn


def _ensure_columns(conn: sqlite3.Connection) -> None:
    """兼容旧版 SQLite 数据库，自动补齐新增列。"""
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(items)").fetchall()}
    changed = False
    for col, col_def in _MIGRATION_COLUMNS:
        if col not in existing:
            conn.execute(f"ALTER TABLE items ADD COLUMN {col} {col_def}")
            changed = True
    if changed:
        conn.commit()
    conn.execute("CREATE INDEX IF NOT EXISTS idx_items_parent ON items(parent_id)")
    conn.commit()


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


def list_children(conn: sqlite3.Connection, parent_id: int) -> list[dict[str, Any]]:
    """查询指定 Group 父项切出的所有子单品。"""
    rows = conn.execute(
        "SELECT * FROM items WHERE parent_id = ? ORDER BY id", (parent_id,)
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def list_top_level_items(
    conn: sqlite3.Connection,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """查询所有顶层商品（单品或 Set/混装 Group，不含子单品）。"""
    if status is None:
        rows = conn.execute("SELECT * FROM items WHERE parent_id IS NULL ORDER BY id").fetchall()
    else:
        _check_status(status)
        rows = conn.execute(
            "SELECT * FROM items WHERE parent_id IS NULL AND status = ? ORDER BY id",
            (status,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def decide_group_sell_mode(
    conn: sqlite3.Connection,
    group_id: int,
    sell_mode: str,
    *,
    group_final_price: float | None = None,
    selected_child_ids: list[int] | None = None,
    child_final_prices: dict[int, float] | None = None,
) -> dict[str, Any]:
    """在审核阶段对一个 Group 做出决策：整套出（as_set）或拆单出（split）。"""
    if sell_mode not in ("as_set", "split"):
        raise ValueError(f"Group 决策仅支持 as_set / split，收到: {sell_mode}")
    group = get_item(conn, group_id)
    if group is None:
        raise KeyError(f"item {group_id} not found")
    children = list_children(conn, group_id)
    child_prices = child_final_prices or {}

    if sell_mode == "as_set":
        price = group_final_price if group_final_price is not None else group.get("suggested_price")
        if group["status"] == "pending_review":
            transition(conn, group_id, "approved", sell_mode="as_set", final_price=price)
        else:
            update_item(conn, group_id, sell_mode="as_set", final_price=price)
        for ch in children:
            if ch["status"] == "pending_review":
                transition(conn, ch["id"], "skipped", sell_mode="as_set")
            else:
                update_item(conn, ch["id"], sell_mode="as_set")
    else:
        if group["status"] == "pending_review":
            transition(conn, group_id, "skipped", sell_mode="split")
        else:
            update_item(conn, group_id, sell_mode="split")
        selected = set(selected_child_ids) if selected_child_ids is not None else {c["id"] for c in children}
        for ch in children:
            cid = ch["id"]
            if cid in selected:
                price = child_prices.get(cid, ch.get("suggested_price"))
                if ch["status"] == "pending_review":
                    transition(conn, cid, "approved", sell_mode="split", final_price=price)
                else:
                    update_item(conn, cid, sell_mode="split", final_price=price)
            else:
                if ch["status"] == "pending_review":
                    transition(conn, cid, "skipped", sell_mode="split")
                else:
                    update_item(conn, cid, sell_mode="split")

    return {"group": get_item(conn, group_id), "children": list_children(conn, group_id)}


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
