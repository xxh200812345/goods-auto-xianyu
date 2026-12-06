"""P1 一站式工作台与无独显云端视觉接口单元测试。"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
from PIL import Image

from src import models
from src.identifier.vision import OpenAIVisionIdentifier, create_vision_identifier
from src.reviewer.workbench_ops import (
    load_env_map,
    log_event,
    read_recent_logs,
    save_env_updates,
    split_dedup_member,
)


def _make_dummy_jpg(path: Path, color: tuple[int, int, int] = (120, 180, 220)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path, format="JPEG")
    return path


def test_openai_vision_identifier_mocked(tmp_path: Path) -> None:
    img = _make_dummy_jpg(tmp_path / "sample.jpg")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "gpt-4o-mini"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({
                                "is_group_photo": False,
                                "item_count": 1,
                                "ip_name_cn": "学园偶像大师",
                                "ip_name_jp": "学園アイドルマスター",
                                "character_name": "藤田ことね",
                                "category": "吧唧",
                                "condition": "仅拆检",
                                "ocr_text": "KOTONE",
                                "visual_desc": "金发双马尾",
                                "search_keyword_jp": "学園アイドルマスター 藤田ことね 缶バッジ",
                                "title_cn": "学マス 藤田ことね 吧唧",
                                "confidence": "high",
                                "notes": "ok",
                            })
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    v = OpenAIVisionIdentifier(
        base_url="https://api.example.com/v1",
        api_key="sk-test-123456",
        model="gpt-4o-mini",
        client=client,
    )
    assert v.is_available() is True
    out = v.analyze_image(img)
    assert out["character_name"] == "藤田ことね"
    assert out["category"] == "吧唧"
    assert out["confidence"] == "high"
    client.close()


def test_create_vision_identifier_modes(monkeypatch) -> None:
    assert create_vision_identifier("none") is None
    monkeypatch.setenv("VISION_API_KEY", "sk-live-abc")
    monkeypatch.setenv("VISION_MODEL", "gpt-4o-mini")
    v = create_vision_identifier("openai")
    assert isinstance(v, OpenAIVisionIdentifier)
    assert v.is_available() is True


def test_env_load_and_save_preserves_comments(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("# comment line\nCROP_BACKEND=auto\nKEEP_ME=hello\n", encoding="utf-8")
    monkeypatch.delenv("DEDUP_BACKEND", raising=False)

    save_env_updates({"CROP_BACKEND": "openai", "DEDUP_BACKEND": "phash"}, env_path=env_file)
    parsed = load_env_map(env_file)
    assert parsed["CROP_BACKEND"] == "openai"
    assert parsed["DEDUP_BACKEND"] == "phash"
    assert parsed["KEEP_ME"] == "hello"
    raw = env_file.read_text(encoding="utf-8")
    assert "# comment line" in raw


def test_split_dedup_member_updates_manifest_and_db(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    conn = models.connect(str(db_file))
    try:
        crop_dir = tmp_path / "item_1"
        dedup_dir = crop_dir / "_dedup"
        rep_dir = dedup_dir / "representatives"
        c1 = _make_dummy_jpg(crop_dir / "IMG_crop_01.jpg", (255, 0, 0))
        c2 = _make_dummy_jpg(crop_dir / "IMG_crop_02.jpg", (0, 255, 0))
        rep1 = _make_dummy_jpg(rep_dir / "C0001_x2_IMG_crop_01.jpg", (255, 0, 0))

        manifest_path = dedup_dir / "dedup_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "total_crops": 2,
                    "unique_count": 1,
                    "merged_count": 1,
                    "clusters": [
                        {
                            "cluster_id": "C0001",
                            "count": 2,
                            "representative": str(c1),
                            "representative_filename": c1.name,
                            "min_similarity": 0.81,
                            "members": [
                                {"filename": c1.name, "path": str(c1)},
                                {"filename": c2.name, "path": str(c2)},
                            ],
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        gid = models.add_item(conn, [str(tmp_path / "orig.jpg")], item_type="set_group", batch_id="b1")
        cid = models.add_item(
            conn,
            [str(rep1)],
            parent_id=gid,
            item_type="set_child",
            batch_id="b1",
            quantity=2,
        )
        group = models.get_item(conn, gid)
        children = models.list_children(conn, gid)

        res = split_dedup_member(conn, group, children, manifest_path, 0, c2.name)
        assert res["new_child_id"] != cid

        updated_children = models.list_children(conn, gid)
        assert len(updated_children) == 2
        orig_child = models.get_item(conn, cid)
        new_child = models.get_item(conn, res["new_child_id"])
        assert orig_child["quantity"] == 1
        assert new_child["quantity"] == 1
        assert new_child["status"] == "raw"

        updated_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert updated_manifest["unique_count"] == 2
        assert len(updated_manifest["clusters"]) == 2
        assert updated_manifest["clusters"][0]["count"] == 1
        assert updated_manifest["clusters"][1]["count"] == 1
    finally:
        conn.close()


def test_workbench_log_roundtrip(tmp_path: Path) -> None:
    log_event("test_action", "hello workbench", foo="bar")
    txt = read_recent_logs(20)
    assert "[test_action] hello workbench" in txt
