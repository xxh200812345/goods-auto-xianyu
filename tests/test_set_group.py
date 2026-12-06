"""Set-First / Group 父子结构、IP 词典纠偏、Mercari 以图搜图、本地精炼与上架包导出测试。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import cv2
import httpx
import numpy as np

from src import models
from src.identifier.catalog import (
    extract_series_candidates,
    match_characters_in_text,
    normalize_category,
    resolve_ip_scope,
)
from src.identifier.refiner import OllamaRefiner, build_deterministic_refinement
from src.identifier.service import IdentifierService
from src.pricing.mercari import MercariAdapter
from src.reviewer.exporter import export_approved_pack


def _make_group_photo(path: Path) -> Path:
    img = np.full((600, 900, 3), 245, dtype=np.uint8)
    cv2.circle(img, (180, 300), 85, (40, 80, 180), -1)
    cv2.rectangle(img, (370, 180), (530, 420), (60, 150, 90), -1)
    cv2.circle(img, (720, 300), 80, (170, 60, 120), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    buf.tofile(str(path))
    return path


def test_legacy_db_auto_migration(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    raw_conn = sqlite3.connect(str(db_path))
    raw_conn.execute(
        """
        CREATE TABLE items (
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
            status TEXT NOT NULL DEFAULT 'raw',
            xianyu_item_url TEXT,
            error_msg TEXT,
            updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    raw_conn.execute("INSERT INTO items (title) VALUES ('old item')")
    raw_conn.commit()
    raw_conn.close()

    conn = models.connect(db_path)
    item = models.get_item(conn, 1)
    assert item is not None
    assert item["series_name"] is None
    assert item["parent_id"] is None
    assert item["item_type"] == "single"
    assert item["sell_mode"] == "undecided"
    conn.close()


def test_ip_catalog_matching_and_ocr_correction():
    prof = resolve_ip_scope("彩虹社")
    assert prof is not None and prof.canonical_jp == "にじさんじ"

    # 纠偏：OCR 误译「星野翔」在彩虹社范围内纠回「星導ショウ」
    hits = match_characters_in_text("にじさんじ 星野翔 缶バッジ", ip_scope="にじさんじ")
    assert hits and hits[0].canonical_jp == "星導ショウ"

    # 英文名关联学园偶像大师
    hits_gk = match_characters_in_text("KOTONE FUJITA acrylic stand", ip_scope="学マス")
    assert hits_gk and hits_gk[0].canonical_jp == "藤田ことね"

    assert normalize_category("チェキ風カード") == "拍立得"
    assert normalize_category("グリッター缶バッジ") == "吧唧"

    series = extract_series_candidates(
        [
            "にじさんじ にじフェス2025 健屋花那 缶バッジ",
            "健屋花那 にじフェス2025 アクリルスタンド",
        ]
    )
    assert "にじフェス2025" in series


def test_mercari_image_search_reuses_image_id():
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            assert "photoBinary" in body["imageSearchCondition"]
            assert "imageId" not in body["imageSearchCondition"]
            return httpx.Response(
                200,
                json={
                    "image": {"id": "img-uuid-123"},
                    "items": [
                        {
                            "id": "m111",
                            "name": "にじさんじ 四季凪アキラ 4周年 缶バッジ",
                            "price": "1400",
                            "status": "ITEM_STATUS_SOLD_OUT",
                        }
                    ],
                },
            )
        assert body["imageSearchCondition"].get("imageId") == "img-uuid-123"
        assert "photoBinary" not in body["imageSearchCondition"]
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": "m222",
                        "name": "にじさんじ 四季凪アキラ 4周年 缶バッジ 3点",
                        "price": "2200",
                        "status": "ITEM_STATUS_ON_SALE",
                    }
                ]
            },
        )

    adapter = MercariAdapter(client=httpx.Client(transport=httpx.MockTransport(handler)))
    hits = adapter.search_by_image("ZmFrZQ==", limit=6, max_retry_sleep=0)
    assert len(calls) == 2
    assert len(hits) == 2
    assert hits[0]["is_sold"] is True
    assert hits[1]["is_sold"] is False


def test_refiner_mock_and_deterministic_inheritance():
    det = build_deterministic_refinement(
        ip_scope="にじさんじ",
        parent_context={"ip_name": "彩虹社 にじさんじ", "series_name": "にじフェス2025", "category": "吧唧"},
        vision_info={"ocr_text": "健屋花那", "category": "吧唧", "is_group_photo": False, "item_count": 1},
    )
    assert det["series_name"] == "にじフェス2025"
    assert det["character_name"] == "健屋花那"
    assert "にじさんじ" in det["search_keyword_jp"]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "response": "<think>推理过程</think>"
                + json.dumps(
                    {
                        "group_kind": "set_group",
                        "ip_name": "彩虹社 にじさんじ",
                        "series_name": "VOLTACTION 4周年",
                        "character_name": "四季凪圣来",
                        "category": "吧唧",
                        "condition": "全新未拆",
                        "search_keyword_jp": "にじさんじ 四季凪アキラ VOLTACTION 4周年 缶バッジ セット",
                        "title": "彩虹社 四季凪圣来 4周年 吧唧全套",
                        "description": "全新未拆全套出。",
                    },
                    ensure_ascii=False,
                )
            },
        )

    refiner = OllamaRefiner(client=httpx.Client(transport=httpx.MockTransport(handler)))
    res = refiner.refine(ip_scope="にじさんじ", use_llm=True)
    assert res["group_kind"] == "set_group"
    assert res["series_name"] == "VOLTACTION 4周年"


def test_set_first_crop_and_group_decision_and_export(tmp_path: Path):
    photo = _make_group_photo(tmp_path / "set_photo.jpg")
    conn = models.connect(":memory:")

    class FakeVision:
        model = "fake-vl"

        def analyze_image(self, image_path):
            p = Path(image_path)
            if p.name == "set_photo.jpg":
                return {
                    "is_group_photo": True,
                    "item_count": 3,
                    "ip_name_cn": "彩虹社",
                    "ip_name_jp": "にじさんじ",
                    "character_name": "",
                    "category": "吧唧",
                    "condition": "全新未拆",
                    "ocr_text": "VOLTACTION 4周年",
                    "visual_desc": "三枚同柄吧唧",
                    "search_keyword_jp": "にじさんじ VOLTACTION 4周年 缶バッジ",
                    "title_cn": "彩虹社 VOLTACTION 4周年 吧唧一套",
                    "confidence": "high",
                    "notes": "",
                }
            return {
                "is_group_photo": False,
                "item_count": 1,
                "ip_name_cn": "彩虹社",
                "ip_name_jp": "にじさんじ",
                "character_name": "渡会雲雀",
                "category": "吧唧",
                "condition": "全新未拆",
                "ocr_text": "渡会雲雀",
                "visual_desc": "单枚吧唧",
                "search_keyword_jp": "にじさんじ 渡会雲雀 缶バッジ",
                "title_cn": "彩虹社 渡会云雀 吧唧",
                "confidence": "high",
                "notes": "",
            }

    svc = IdentifierService(
        vision=FakeVision(),
        cropped_root=tmp_path / "cropped",
        enable_image_search=False,
        crop_backend="opencv",
        dedup_children=False,
        enable_char_gallery=False,
    )
    ids = svc.import_photos(conn, [photo], batch_id="b_set", ip_scope="にじさんじ")
    assert len(ids) == 1

    parent = svc.identify_item(conn, ids[0], ip_scope="にじさんじ", split_groups=True)
    assert parent["item_type"] == "set_group"
    assert parent["series_name"] == "VOLTACTION 4周年"

    children = models.list_children(conn, parent["id"])
    assert len(children) == 3
    for ch in children:
        assert ch["item_type"] == "set_child"
        assert ch["status"] == "identified"
        # 子单品自动继承父组的柄名与 IP
        assert ch["series_name"] == "VOLTACTION 4周年"
        assert ch["character_name"] == "渡会云雀"

    # 模拟查价进入 pending_review
    models.transition(conn, parent["id"], "pending_review", suggested_price=120.0)
    for ch in children:
        models.transition(conn, ch["id"], "pending_review", suggested_price=45.0)

    # 决策：拆单出，仅批准前 2 件子单品
    decision = models.decide_group_sell_mode(
        conn,
        parent["id"],
        "split",
        selected_child_ids=[children[0]["id"], children[1]["id"]],
        child_final_prices={children[0]["id"]: 48.0, children[1]["id"]: 50.0},
    )
    assert decision["group"]["status"] == "skipped"
    assert decision["children"][0]["status"] == "approved"
    assert decision["children"][0]["final_price"] == 48.0
    assert decision["children"][1]["status"] == "approved"
    assert decision["children"][2]["status"] == "skipped"

    # 导出上架包
    pack = export_approved_pack(conn, output_dir=tmp_path / "pack")
    assert pack["count"] == 2
    assert Path(pack["csv_path"]).exists()
    assert Path(pack["json_path"]).exists()
    assert Path(pack["md_path"]).exists()
    conn.close()
