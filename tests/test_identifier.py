"""识别模块（切图/文案清洗/流水线串联）与 CLI 端到端离线测试。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from src import cli, models
from src.identifier.cropper import crop_goods_photo
from src.identifier.llm import LLMCleaner, build_offline_copy
from src.identifier.service import IdentifierService
from src.pricing.service import PriceService
from src.pricing.types import PriceListing
from src.publisher.xianyu import Publisher
from src.reviewer.cli import review_item


def _make_group_photo(path: Path) -> Path:
    """生成一张白底上带 3 个明显深色圆/方谷子的合成合照，验证切图轮廓检测。"""
    img = np.full((600, 900, 3), 245, dtype=np.uint8)
    cv2.circle(img, (180, 300), 85, (40, 80, 180), -1)
    cv2.rectangle(img, (370, 180), (530, 420), (60, 150, 90), -1)
    cv2.circle(img, (720, 300), 80, (170, 60, 120), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    buf.tofile(str(path))
    return path


def test_crop_goods_photo_splits_multiple_items(tmp_path: Path):
    src = _make_group_photo(tmp_path / "合照测试.jpg")
    cropped = crop_goods_photo(src, tmp_path / "out", backend="opencv", save_debug=True)
    assert len(cropped) == 3
    for p in cropped:
        assert p.exists() and p.stat().st_size > 0
    assert (tmp_path / "out" / "合照测试_debug.jpg").exists()


def test_crop_pluggable_detector_tiling_nms_and_nested_resolution(tmp_path: Path):
    from src.identifier.cropper import crop_goods_photo_detailed
    from src.identifier.detectors import DetectedBox, register_detector

    src = _make_group_photo(tmp_path / "plug_test.jpg")

    class FakeDetector:
        name = "fake_dino"
        supports_tiling = False

        def detect(self, image):
            # 返回：1 个包住 2 个小框的连体大框 + 2 个重复框 + 1 个独立框 + 1 个内部小碎片
            return [
                DetectedBox(50, 120, 560, 450, score=0.95, label="group"),  # 套住下面两个，应被剔除
                DetectedBox(90, 210, 270, 390, score=0.88, label="badge"),
                DetectedBox(94, 214, 268, 388, score=0.72, label="badge"),  # 与上面高 IoU，应被 NMS 去掉
                DetectedBox(365, 175, 535, 425, score=0.91, label="card"),
                DetectedBox(390, 200, 510, 350, score=0.60, label="face"),  # 仅被单个大框包含的内部碎片，应被剔除
                DetectedBox(635, 215, 805, 385, score=0.85, label="badge"),
            ]

    register_detector("fake_unit", lambda **_: FakeDetector())
    res = crop_goods_photo_detailed(
        src,
        tmp_path / "out_fake",
        backend="fake_unit",
        save_debug=True,
    )
    assert res.backend_name == "fake_dino"
    assert len(res.boxes) == 3
    assert [b.x1 for b in res.boxes] == [90, 365, 635]
    assert len(res.crop_paths) == 3
    assert res.debug_path is not None and res.debug_path.exists()


def test_llm_cleaner_offline_fallback_and_mock_response():
    offline = build_offline_copy(jan_code="4549660123456", hint="ちいかわ ハチワレ 缶バッジ")
    assert offline["category"] == "吧唧"
    assert len(offline["title"]) <= 30
    assert "4549660123456" in offline["description"]

    class FakeCompletions:
        def create(self, **kwargs):
            content = json.dumps(
                {
                    "ip_name": "ちいかわ",
                    "character_name": "ハチワレ",
                    "category": "吧唧",
                    "condition": "全新未拆",
                    "title": "ちいかわ 小八 吧唧 现货",
                    "description": "全新未拆，默认微瑕。",
                },
                ensure_ascii=False,
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=f"```json\n{content}\n```"))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    cleaner = LLMCleaner(client=fake_client)
    res = cleaner.generate(hint="ちいかわ 缶バッジ")
    assert res["ip_name"] == "ちいかわ"
    assert res["character_name"] == "ハチワレ"
    assert res["title"] == "ちいかわ 小八 吧唧 现货"


def test_full_end_to_end_pipeline_offline(tmp_path: Path):
    photo = _make_group_photo(tmp_path / "group.jpg")
    conn = models.connect(":memory:")

    # 1. 导入并自动切图 -> raw
    id_svc = IdentifierService(
        llm=LLMCleaner(api_key=""),  # 强制走离线模板
        cropped_root=tmp_path / "cropped",
        crop_backend="opencv",
    )
    ids = id_svc.import_photos(conn, [photo], batch_id="b_e2e", auto_crop=True)
    assert len(ids) == 3
    assert all(models.get_item(conn, i)["status"] == "raw" for i in ids)

    # 2. 识别整理 -> identified
    id_svc.identify_item(conn, ids[0], hint="ちいかわ 缶バッジ")
    assert models.get_item(conn, ids[0])["status"] == "identified"

    # 3. 查价估值 -> pending_review
    class FakeAdapter:
        platform = "mercari"

        def search(self, keyword: str, limit: int = 15) -> list[PriceListing]:
            return [
                PriceListing(keyword, "mercari", "a", 1000.0, "JPY", True, "u1"),
                PriceListing(keyword, "mercari", "b", 1200.0, "JPY", True, "u2"),
                PriceListing(keyword, "mercari", "c", 1400.0, "JPY", True, "u3"),
            ]

    price_svc = PriceService(adapters={"mercari": FakeAdapter()}, fx_provider=lambda: 0.05)
    price_svc.price_all_identified(conn)
    item = models.get_item(conn, ids[0])
    assert item["status"] == "pending_review"
    assert item["suggested_price"] == 60.0

    # 4. 人工确认 -> approved
    status = review_item(conn, item, ask=lambda _: "y", show=lambda _: None)
    assert status == "approved"
    assert models.get_item(conn, ids[0])["final_price"] == 60.0

    # 5. dry_run 发布演练（只处理 approved，不碰其他 raw 商品）
    logs: list[str] = []
    pub = Publisher(conn, mode="dry_run", sleep=lambda _: None, log=logs.append)
    res = pub.run()
    assert res == {"ok": 1, "failed": 0}
    assert any("填写价格: 60.0" in line for line in logs)


def test_cli_import_identify_status(tmp_path: Path):
    db_path = tmp_path / "test.db"
    photo = _make_group_photo(tmp_path / "single.jpg")
    assert cli.main(["--db", str(db_path), "import", str(photo)]) == 0
    assert cli.main(
        [
            "--db",
            str(db_path),
            "identify",
            "--no-vision",
            "--no-refiner",
            "--no-image-search",
            "--hint",
            "排球少年 日向翔阳 吧唧",
        ]
    ) == 0
    assert cli.main(["--db", str(db_path), "status"]) == 0


def test_preprocess_and_ollama_vision_mock(tmp_path: Path):
    import httpx
    from src.identifier.preprocess import compress_image_to_bytes
    from src.identifier.vision import OllamaVisionIdentifier

    # 创建一张 2400x1600 的大图，验证压缩后长边 <= 1024
    big = np.full((1600, 2400, 3), 200, dtype=np.uint8)
    big_path = tmp_path / "big.jpg"
    ok, buf = cv2.imencode(".jpg", big)
    assert ok
    buf.tofile(str(big_path))

    raw_bytes, orig_size, new_size = compress_image_to_bytes(big_path, max_side=1024, quality=80)
    assert orig_size == (2400, 1600)
    assert max(new_size) == 1024
    assert len(raw_bytes) > 0

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "qwen2.5vl:7b"
        assert len(body["images"]) == 1
        return httpx.Response(
            200,
            json={
                "response": json.dumps(
                    {
                        "is_group_photo": False,
                        "item_count": 1,
                        "ip_name_cn": "排球少年",
                        "ip_name_jp": "ハイキュー!!",
                        "character_name": "日向翔阳",
                        "category": "吧唧",
                        "condition": "带原袋全新未拆",
                        "ocr_text": "HAIKYU!!",
                        "search_keyword_jp": "ハイキュー 缶バッジ 日向翔陽",
                        "title_cn": "排球少年 日向翔阳 吧唧 全新",
                        "confidence": "high",
                        "notes": "单品图",
                    },
                    ensure_ascii=False,
                )
            },
        )

    vision = OllamaVisionIdentifier(client=httpx.Client(transport=httpx.MockTransport(handler)))
    res = vision.analyze_image(big_path)
    assert res["ip_name_jp"] == "ハイキュー!!"
    assert res["search_keyword_jp"] == "ハイキュー 缶バッジ 日向翔陽"
    assert res["confidence"] == "high"


def test_deduplicate_crops_per_photo_and_gallery(tmp_path: Path):
    from src.identifier.dedup import deduplicate_crops

    crop_dir = tmp_path / "crops"
    crop_dir.mkdir()

    # 照片 A：2 张相同的蓝色圆吧唧 + 1 张结构/颜色完全不同的条纹卡
    blue = np.full((200, 200, 3), 240, dtype=np.uint8)
    cv2.circle(blue, (100, 100), 70, (200, 80, 40), -1)
    green = np.full((200, 200, 3), 20, dtype=np.uint8)
    green[:, :100] = (40, 220, 60)
    green[100:, :] = (30, 80, 220)

    for name, arr in [
        ("IMG_A_crop_01.jpg", blue),
        ("IMG_A_crop_02.jpg", blue),
        ("IMG_A_crop_03.jpg", green),
        ("IMG_B_crop_01.jpg", blue),  # 不同原图，per_photo 模式下不应与 IMG_A 合并
    ]:
        ok, buf = cv2.imencode(".jpg", arr)
        assert ok
        buf.tofile(str(crop_dir / name))

    manifest = deduplicate_crops(
        crop_dir,
        tmp_path / "dedup_out",
        scope="per_photo",
        backend="phash",
        threshold=0.90,
        save_gallery=True,
    )
    assert manifest["total_photos"] == 2
    assert manifest["total_crops"] == 4
    assert manifest["unique_clusters"] == 3
    assert manifest["duplicate_clusters"] == 1
    assert Path(manifest["manifest_path"]).exists()
    assert Path(manifest["gallery_path"]).exists()


def test_visual_char_gallery_fusion_override_and_fallback():
    from src.identifier.catalog import normalize_category
    from src.identifier.refiner import build_deterministic_refinement

    assert normalize_category("学園アイドルマスター 姫崎莉波 メタリックプラカード ウエハース") == "拍立得"

    # 1. 高置信视觉特征应压过同柄不同角色的煤炉搜图（模拟 M027 花海佑芽 vs 花海咲季）
    mercari_same_series = [
        {"title": "花海咲季 スライドミラーキーホルダー ローソン 学園アイドルマスター"},
        {"title": "学マス ローソン スライドミラーキーホルダー 花海咲季"},
        {"title": "学園アイドルマスター 花海咲季 キーホルダー ローソン"},
    ]
    strong_visual = [
        {"canonical_jp": "花海佑芽", "distance": 0.112, "head_detected": True},
        {"canonical_jp": "花海咲季", "distance": 0.175, "head_detected": True},
    ]
    res = build_deterministic_refinement(
        ip_scope="学マス",
        image_candidates=mercari_same_series,
        visual_char_matches=strong_visual,
    )
    assert res["character_name"] == "花海佑芽"
    assert res["category"] == "挂件"

    # 2. 低置信/微弱间隔的视觉匹配不应覆写高置信煤炉搜图（模拟玩偶/模糊图回退）
    weak_visual = [
        {"canonical_jp": "秦谷美鈴", "distance": 0.235, "head_detected": True},
        {"canonical_jp": "月村手毬", "distance": 0.244, "head_detected": True},
    ]
    res_fallback = build_deterministic_refinement(
        ip_scope="学マス",
        image_candidates=[
            {"title": "学園アイドルマスター ちびぐるみ 月村手毬"},
            {"title": "学マス 月村手毬 ぬいぐるみ"},
        ],
        visual_char_matches=weak_visual,
    )
    assert res_fallback["character_name"] == "月村手毬"


def test_cli_gallery_parser():
    args = cli.build_parser().parse_args(["gallery", "build", "--ip", "学マス", "--per-char", "5"])
    assert args.command == "gallery"
    assert args.action == "build"
    assert args.ip_scope == "学マス"
    assert args.per_char == 5


def test_group_split_dedup_records_quantity_and_exports(tmp_path: Path):
    from src.reviewer.exporter import export_approved_pack

    conn = models.connect(tmp_path / "qty.db")
    # 构造含 2 个相同蓝圆吧唧 + 1 个不同绿红方块的合照
    canvas = np.full((600, 900, 3), 245, dtype=np.uint8)
    cv2.circle(canvas, (150, 300), 95, (200, 80, 40), -1)
    cv2.circle(canvas, (450, 300), 95, (200, 80, 40), -1)
    canvas[200:400, 670:850] = (40, 210, 60)
    canvas[300:400, 670:850] = (30, 60, 220)
    photo = tmp_path / "group_dup.jpg"
    ok, buf = cv2.imencode(".jpg", canvas)
    assert ok
    buf.tofile(str(photo))

    class _FakeVision:
        model = "fake-vl"

        def analyze_image(self, path: Path) -> dict:
            if path == photo:
                return {
                    "is_group_photo": True,
                    "item_count": 3,
                    "ip_name_cn": "学园偶像大师",
                    "ip_name_jp": "学園アイドルマスター",
                    "character_name": "",
                    "category": "吧唧",
                    "condition": "全新未拆",
                    "ocr_text": "",
                    "search_keyword_jp": "学園アイドルマスター 缶バッジ セット",
                    "title_cn": "学マス 吧唧 3件套",
                }
            return {
                "is_group_photo": False,
                "item_count": 1,
                "ip_name_cn": "学园偶像大师",
                "ip_name_jp": "学園アイドルマスター",
                "character_name": "花海咲季",
                "category": "吧唧",
                "condition": "全新未拆",
                "ocr_text": "",
                "search_keyword_jp": "学園アイドルマスター 花海咲季 缶バッジ",
                "title_cn": "学マス 花海咲季 吧唧",
            }

    svc = IdentifierService(
        vision=_FakeVision(),
        cropped_root=tmp_path / "cropped",
        crop_backend="opencv",
        dedup_children=True,
        dedup_backend="phash",
        dedup_threshold=0.90,
        enable_char_gallery=False,
    )
    ids = svc.import_photos(conn, [photo], ip_scope="学マス")
    svc.identify_item(conn, ids[0], ip_scope="学マス", split_groups=True)

    children = models.list_children(conn, ids[0])
    assert len(children) == 2
    qtys = sorted(int(c["quantity"]) for c in children)
    assert qtys == [1, 2]

    # 推进并导出上架包，确认 quantity 正确落盘到 CSV / JSON / MD
    for c in children:
        models.transition(conn, c["id"], "pending_review", suggested_price=35.0)
    models.transition(conn, ids[0], "pending_review", suggested_price=95.0)
    models.decide_group_sell_mode(
        conn,
        ids[0],
        "split",
        selected_child_ids=[c["id"] for c in children],
        child_final_prices={c["id"]: 35.0 for c in children},
    )
    pack = export_approved_pack(conn, tmp_path / "export_pack")
    assert pack["count"] == 2
    md_text = Path(pack["md_path"]).read_text(encoding="utf-8")
    assert "×2" in md_text
    assert Path(pack["report_html_path"]).exists()
    assert Path(pack["automation_json_path"]).exists()
    auto = json.loads(Path(pack["automation_json_path"]).read_text(encoding="utf-8"))
    assert auto["schema_version"] == "1.0"
    assert auto["summary"]["total_skus"] == 2
    assert auto["summary"]["total_pieces"] == 3
    assert all("confidence" in it and "quad" in it for it in auto["items"])


def test_confidence_scoring_tiers():
    from src.identifier.confidence import compute_item_confidence

    high_item = {
        "ip_name": "学园偶像大师 学園アイドルマスター",
        "character_name": "花海佑芽",
        "category": "挂件",
        "series_name": "ローソン",
        "suggested_price": 45.0,
        "ref_price_min": 35.0,
        "ref_price_max": 58.0,
        "raw_candidates": [
            {
                "source": "char_gallery",
                "matches": [
                    {"canonical_jp": "花海佑芽", "canonical_cn": "花海佑芽", "distance": 0.11, "similarity": 0.89},
                    {"canonical_jp": "花海咲季", "canonical_cn": "花海咲季", "distance": 0.18, "similarity": 0.82},
                ],
            },
            {"source": "mercari_image_search", "title": "学マス ローソン 花海佑芽 キーホルダー", "link": "https://jp.mercari.com/item/m1"},
        ],
    }
    s_hi, t_hi, _ = compute_item_confidence(high_item)
    assert t_hi == "high" and s_hi >= 0.90

    low_item = {
        "ip_name": "",
        "character_name": "",
        "category": "周边",
        "series_name": "",
        "suggested_price": None,
        "raw_candidates": [],
    }
    s_lo, t_lo, _ = compute_item_confidence(low_item)
    assert t_lo == "low" and s_lo < 0.30


def test_import_from_external_crops_with_dedup(tmp_path: Path):
    ext_dir = tmp_path / "workbuddy_crops"
    ext_dir.mkdir()
    red = np.full((180, 180, 3), 240, dtype=np.uint8)
    cv2.circle(red, (90, 90), 65, (30, 40, 210), -1)
    green = np.full((180, 180, 3), 240, dtype=np.uint8)
    cv2.circle(green, (90, 90), 65, (40, 200, 50), -1)
    for name, arr in [("a1.jpg", red), ("a2.jpg", red), ("b1.jpg", green)]:
        ok, buf = cv2.imencode(".jpg", arr)
        assert ok
        buf.tofile(str(ext_dir / name))

    conn = models.connect(tmp_path / "ext.db")
    svc = IdentifierService(
        cropped_root=tmp_path / "cropped",
        dedup_backend="phash",
        dedup_threshold=0.90,
        enable_char_gallery=False,
    )
    ids = svc.import_photos(conn, [ext_dir], from_crops=True, ip_scope="学マス")
    assert len(ids) == 2
    qtys = sorted(int(models.get_item(conn, i)["quantity"]) for i in ids)
    assert qtys == [1, 2]
