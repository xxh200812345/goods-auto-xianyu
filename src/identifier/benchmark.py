"""真实网站测试集采集与识别准确率评测模块（默认面向 学マス 50 件多品类基准集）。"""
from __future__ import annotations

import html
import io
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
from lxml import html as lxml_html
from PIL import Image

from src.identifier.catalog import (
    extract_series_candidates,
    match_characters_in_text,
    normalize_category,
    resolve_ip_scope,
    score_candidate_for_ip,
)
from src.identifier.char_gallery import CharacterGalleryMatcher
from src.identifier.preprocess import compress_image_to_base64
from src.identifier.refiner import OllamaRefiner
from src.identifier.vision import OllamaVisionIdentifier
from src.pricing.mercari import DEFAULT_UA, MercariAdapter
from src.pricing.surugaya import SURUGAYA_SEARCH_URL, _extract_surugaya_price

# 过滤多件打包/套装标题，确保测试集每条样本为清晰单品 Ground Truth
_BUNDLE_RE = re.compile(
    r"(まとめ売り|まとめ|セット|コンプ|全\d+種|\d+点|\d+個|\d+枚|引退|バラ売り|BOX|ボックス)",
    re.IGNORECASE,
)

DEFAULT_MERCARI_BUCKETS: list[tuple[str, str, int]] = [
    ("学マス 缶バッジ", "吧唧", 10),
    ("学マス アクリルスタンド", "立牌", 8),
    ("学マス ぱしゃこれ", "拍立得", 5),
    ("学マス トレカ", "拍立得", 3),
    ("学マス ちびぐるみ", "玩偶", 5),
    ("学マス アクリルキーホルダー", "挂件", 5),
    ("学マス 色紙", "色纸", 2),
    ("学マス ポストカード", "明信片", 2),
]

DEFAULT_SURUGAYA_BUCKETS: list[tuple[str, str, int]] = [
    ("学園アイドルマスター 缶バッジ", "吧唧", 3),
    ("学園アイドルマスター アクリルスタンド", "立牌", 3),
    ("学園アイドルマスター アクリルキーホルダー", "挂件", 2),
    ("学園アイドルマスター 色紙", "色纸", 1),
    ("学園アイドルマスター ちびぐるみ", "玩偶", 1),
]


@dataclass
class BenchmarkSample:
    sample_id: str
    platform: str
    query_keyword: str
    raw_title: str
    price_jpy: float
    source_url: str
    image_url: str
    image_rel_path: str
    gt_ip: str
    gt_character: str
    gt_character_jp: str
    gt_category: str
    gt_series: str


def collect_benchmark_dataset(
    output_dir: str | Path,
    *,
    ip_scope: str = "学マス",
    mercari_buckets: list[tuple[str, str, int]] | None = None,
    surugaya_buckets: list[tuple[str, str, int]] | None = None,
    sleep_sec: float = 0.45,
) -> dict[str, Any]:
    """从 Mercari JP（约80%）与 骏河屋（约20%）采集真实多品类单品图与标题，构建评测基准集。"""
    out_dir = Path(output_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ip_prof = resolve_ip_scope(ip_scope)
    gt_ip = f"{ip_prof.canonical_cn} {ip_prof.canonical_jp}" if ip_prof else ip_scope

    m_buckets = mercari_buckets or DEFAULT_MERCARI_BUCKETS
    s_buckets = surugaya_buckets or DEFAULT_SURUGAYA_BUCKETS

    samples: list[BenchmarkSample] = []
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    seq = 0

    mercari = MercariAdapter()
    http = httpx.Client(timeout=15.0, follow_redirects=True, headers={"User-Agent": DEFAULT_UA})
    try:
        # 1. Mercari JP 真实卖家实拍图（约 80%）
        for kw, expected_cat, target_n in m_buckets:
            got = 0
            try:
                raw_items = mercari._query_once(http, kw, "STATUS_ON_SALE", max(40, target_n * 5))
            except Exception:
                raw_items = []
            for raw in raw_items:
                if got >= target_n:
                    break
                item_id = str(raw.get("id") or "").strip()
                title = str(raw.get("name") or "").strip()
                thumbs = raw.get("thumbnails") or []
                img_url = str(thumbs[0]).strip() if thumbs else ""
                url = f"https://jp.mercari.com/item/{item_id}" if item_id else ""
                price = _safe_float(raw.get("price"))
                if not item_id or not title or not img_url or url in seen_urls:
                    continue
                if price <= 0 or _BUNDLE_RE.search(title):
                    continue
                norm_title = re.sub(r"\s+", "", title.lower())
                if norm_title in seen_titles:
                    continue

                chars = match_characters_in_text(title, ip_scope=ip_scope)
                if len(chars) != 1:
                    # 仅保留标题中明确对应唯一 1 位角色的单品，确保 Ground Truth 客观可靠
                    continue
                cat = normalize_category(title)
                if cat == "周边":
                    cat = expected_cat
                if cat != expected_cat:
                    continue
                series_list = extract_series_candidates([title])
                series = series_list[0] if series_list else ""

                seq += 1
                sample_id = f"M{seq:03d}"
                img_rel = f"images/{sample_id}.jpg"
                if not _download_valid_image(http, img_url, out_dir / img_rel):
                    seq -= 1
                    continue

                seen_urls.add(url)
                seen_titles.add(norm_title)
                samples.append(
                    BenchmarkSample(
                        sample_id=sample_id,
                        platform="mercari",
                        query_keyword=kw,
                        raw_title=title,
                        price_jpy=price,
                        source_url=url,
                        image_url=img_url,
                        image_rel_path=img_rel,
                        gt_ip=gt_ip,
                        gt_character=chars[0].display_name,
                        gt_character_jp=chars[0].canonical_jp,
                        gt_category=cat,
                        gt_series=series,
                    )
                )
                got += 1
            time.sleep(sleep_sec)

        # 2. 骏河屋商品图（约 20%）
        for kw, expected_cat, target_n in s_buckets:
            got = 0
            candidates = _query_surugaya_with_images(http, kw, limit=max(30, target_n * 6))
            for cand in candidates:
                if got >= target_n:
                    break
                title = cand["title"]
                url = cand["url"]
                img_url = cand["image_url"]
                price = cand["price"]
                if not title or not img_url or url in seen_urls:
                    continue
                if _BUNDLE_RE.search(title):
                    continue
                norm_title = re.sub(r"\s+", "", title.lower())
                if norm_title in seen_titles:
                    continue

                chars = match_characters_in_text(title, ip_scope=ip_scope)
                if len(chars) != 1:
                    continue
                cat = normalize_category(title)
                if cat == "周边":
                    cat = expected_cat
                series_list = extract_series_candidates([title])
                series = series_list[0] if series_list else ""

                seq += 1
                sample_id = f"S{seq:03d}"
                img_rel = f"images/{sample_id}.jpg"
                if not _download_valid_image(http, img_url, out_dir / img_rel):
                    seq -= 1
                    continue

                seen_urls.add(url)
                seen_titles.add(norm_title)
                samples.append(
                    BenchmarkSample(
                        sample_id=sample_id,
                        platform="surugaya",
                        query_keyword=kw,
                        raw_title=title,
                        price_jpy=price,
                        source_url=url,
                        image_url=img_url,
                        image_rel_path=img_rel,
                        gt_ip=gt_ip,
                        gt_character=chars[0].display_name,
                        gt_character_jp=chars[0].canonical_jp,
                        gt_category=cat,
                        gt_series=series,
                    )
                )
                got += 1
            time.sleep(sleep_sec)
    finally:
        http.close()

    by_platform: dict[str, int] = {}
    by_category: dict[str, int] = {}
    for s in samples:
        by_platform[s.platform] = by_platform.get(s.platform, 0) + 1
        by_category[s.gt_category] = by_category.get(s.gt_category, 0) + 1

    dataset = {
        "ip_scope": ip_scope,
        "gt_ip": gt_ip,
        "total_samples": len(samples),
        "by_platform": by_platform,
        "by_category": by_category,
        "samples": [asdict(s) for s in samples],
    }
    ds_path = out_dir / "dataset.json"
    ds_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    gallery_path = _generate_dataset_gallery(dataset, out_dir)
    dataset["dataset_path"] = str(ds_path.resolve())
    dataset["gallery_path"] = str(gallery_path.resolve())
    return dataset


def evaluate_benchmark(
    dataset_dir: str | Path,
    *,
    ip_prior: str = "学マス",
    use_vision: bool = True,
    use_image_search: bool = True,
    use_refiner_llm: bool = True,
    use_char_gallery: bool = True,
    sleep_sec: float = 0.45,
) -> dict[str, Any]:
    """在同一份真实基准集上对比「指定 IP 先验」与「无先验盲测」两组准确率。"""
    ds_dir = Path(dataset_dir)
    ds_path = ds_dir / "dataset.json"
    if not ds_path.exists():
        raise FileNotFoundError(f"未找到基准数据集: {ds_path}")
    dataset = json.loads(ds_path.read_text(encoding="utf-8"))
    samples: list[dict[str, Any]] = list(dataset.get("samples") or [])

    vision = OllamaVisionIdentifier() if use_vision else None
    if vision is not None and not vision.is_available():
        vision = None
    mercari = MercariAdapter() if use_image_search else None
    refiner = OllamaRefiner()
    refiner_llm_ready = use_refiner_llm and refiner.is_available()
    char_matcher: CharacterGalleryMatcher | None = None
    if use_char_gallery:
        try:
            m = CharacterGalleryMatcher(ip_prior)
            if m.is_ready:
                char_matcher = m
        except Exception:
            char_matcher = None

    # 1. 先对每张图提取一次纯图像信号（本地 VLM 识图 + Mercari 原始以图搜图），
    #    这两步输入完全不依赖 ip_scope，共享缓存既 100% 等价又避免重复占显存/打外部接口。
    cached_signals: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for idx, s in enumerate(samples, start=1):
        img_path = ds_dir / s["image_rel_path"]
        t0 = time.perf_counter()
        v_info = vision.analyze_image(img_path) if vision is not None else None
        raw_hits: list[dict[str, Any]] = []
        if mercari is not None:
            try:
                b64 = compress_image_to_base64(img_path, max_side=384, quality=78)
                raw_hits = mercari.search_by_image(b64, limit=10)
            except Exception:
                raw_hits = []
            if sleep_sec > 0:
                time.sleep(sleep_sec)
        visual_matches = char_matcher.match_as_dicts(img_path, top_k=3) if char_matcher is not None else []
        cached_signals.append(
            {
                "sample": s,
                "vision_info": v_info,
                "raw_hits": raw_hits,
                "visual_char_matches": visual_matches,
                "signal_sec": round(time.perf_counter() - t0, 2),
            }
        )

    # 2. 分别跑「指定 IP 先验」与「不给 IP 盲测」两组
    prior_res = _run_eval_arm(
        cached_signals,
        refiner=refiner,
        ip_scope=ip_prior,
        use_llm=refiner_llm_ready,
        arm_name=f"ip_prior ({ip_prior})",
        gallery_ip_key=char_matcher.ip_key if char_matcher else None,
    )
    blind_res = _run_eval_arm(
        cached_signals,
        refiner=refiner,
        ip_scope=None,
        use_llm=refiner_llm_ready,
        arm_name="blind (no IP prior)",
        gallery_ip_key=char_matcher.ip_key if char_matcher else None,
    )

    report = {
        "dataset_dir": str(ds_dir.resolve()),
        "total_samples": len(samples),
        "vision_model": vision.model if vision else None,
        "refiner_model": refiner.model if refiner_llm_ready else "deterministic-only",
        "image_search_enabled": mercari is not None,
        "char_gallery_enabled": char_matcher is not None,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "arms": {
            "ip_prior": prior_res,
            "blind": blind_res,
        },
    }

    report_json = ds_dir / "eval_report.json"
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report_html = _generate_eval_report_html(report, ds_dir)
    report["report_json"] = str(report_json.resolve())
    report["report_html"] = str(report_html.resolve())
    return report


def _run_eval_arm(
    cached_signals: list[dict[str, Any]],
    *,
    refiner: OllamaRefiner,
    ip_scope: str | None,
    use_llm: bool,
    arm_name: str,
    gallery_ip_key: str | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    ip_ok = 0
    char_ok = 0
    cat_ok = 0
    series_total = 0
    series_ok = 0
    all3_ok = 0

    by_category: dict[str, dict[str, int]] = {}
    by_platform: dict[str, dict[str, int]] = {}

    for entry in cached_signals:
        s = entry["sample"]
        v_info = entry["vision_info"]
        hits = list(entry["raw_hits"])
        hits.sort(
            key=lambda h: score_candidate_for_ip(str(h.get("title") or ""), ip_scope),
            reverse=True,
        )
        t0 = time.perf_counter()
        # 仅当显式指定了匹配 IP，或在盲测模式下先由纯文本线索判定出该 IP 时，才启用该 IP 的角色特征库（防止盲测泄露）
        vis_matches: list[dict[str, Any]] | None = None
        if entry.get("visual_char_matches") and gallery_ip_key:
            if ip_scope:
                vis_matches = entry["visual_char_matches"]
            else:
                prelim = refiner.refine(
                    ip_scope=None,
                    parent_context=None,
                    vision_info=v_info,
                    image_candidates=hits,
                    use_llm=False,
                )
                prelim_prof = resolve_ip_scope(str(prelim.get("ip_name") or ""))
                if prelim_prof and prelim_prof.key == gallery_ip_key:
                    vis_matches = entry["visual_char_matches"]

        pred = refiner.refine(
            ip_scope=ip_scope,
            parent_context=None,
            vision_info=v_info,
            image_candidates=hits,
            visual_char_matches=vis_matches,
            use_llm=use_llm,
        )
        refine_sec = round(time.perf_counter() - t0, 2)

        pred_ip = str(pred.get("ip_name") or "")
        pred_char = str(pred.get("character_name") or "")
        pred_cat = str(pred.get("category") or "")
        pred_series = str(pred.get("series_name") or "")
        pred_title = str(pred.get("title") or "")

        is_ip = _check_ip_match(pred_ip, s["gt_ip"])
        is_char = _check_character_match(pred_char, s["gt_character_jp"], s["gt_character"])
        is_cat = _check_category_match(pred_cat, s["gt_category"])
        is_all3 = is_ip and is_char and is_cat

        has_gt_series = bool(s.get("gt_series"))
        is_series = False
        if has_gt_series:
            series_total += 1
            gt_s = s["gt_series"].lower().replace(" ", "")
            haystack = f"{pred_series} {pred_title}".lower().replace(" ", "")
            is_series = gt_s in haystack
            if is_series:
                series_ok += 1

        ip_ok += int(is_ip)
        char_ok += int(is_char)
        cat_ok += int(is_cat)
        all3_ok += int(is_all3)

        for bucket_map, key in ((by_category, s["gt_category"]), (by_platform, s["platform"])):
            st = bucket_map.setdefault(key, {"total": 0, "ip": 0, "char": 0, "cat": 0, "all3": 0})
            st["total"] += 1
            st["ip"] += int(is_ip)
            st["char"] += int(is_char)
            st["cat"] += int(is_cat)
            st["all3"] += int(is_all3)

        rows.append(
            {
                "sample_id": s["sample_id"],
                "platform": s["platform"],
                "image_rel_path": s["image_rel_path"],
                "raw_title": s["raw_title"],
                "gt_character": s["gt_character"],
                "gt_category": s["gt_category"],
                "gt_series": s["gt_series"],
                "pred_ip": pred_ip,
                "pred_character": pred_char,
                "pred_category": pred_cat,
                "pred_series": pred_series,
                "pred_title": pred_title,
                "ip_ok": is_ip,
                "char_ok": is_char,
                "cat_ok": is_cat,
                "series_ok": is_series if has_gt_series else None,
                "all3_ok": is_all3,
                "top_search_title": str(hits[0].get("title") or "") if hits else "",
                "total_sec": round(entry["signal_sec"] + refine_sec, 2),
            }
        )

    n = max(1, len(rows))
    return {
        "arm_name": arm_name,
        "ip_scope": ip_scope,
        "total": len(rows),
        "metrics": {
            "ip_accuracy": round(ip_ok / n, 4),
            "character_accuracy": round(char_ok / n, 4),
            "category_accuracy": round(cat_ok / n, 4),
            "series_hit_rate": round(series_ok / series_total, 4) if series_total else None,
            "series_eval_count": series_total,
            "all3_exact_accuracy": round(all3_ok / n, 4),
            "avg_sec_per_item": round(sum(r["total_sec"] for r in rows) / n, 2),
        },
        "by_category": by_category,
        "by_platform": by_platform,
        "rows": rows,
    }


def _check_ip_match(pred_ip: str, gt_ip: str) -> bool:
    if not pred_ip:
        return False
    p1 = resolve_ip_scope(pred_ip)
    p2 = resolve_ip_scope(gt_ip)
    if p1 and p2:
        return p1.key == p2.key
    return gt_ip.lower() in pred_ip.lower() or pred_ip.lower() in gt_ip.lower()


def _check_character_match(pred_char: str, gt_char_jp: str, gt_char_display: str) -> bool:
    if not pred_char:
        return False
    if gt_char_jp in pred_char or gt_char_display == pred_char:
        return True
    hits = match_characters_in_text(pred_char)
    return any(h.canonical_jp == gt_char_jp for h in hits)


def _check_category_match(pred_cat: str, gt_cat: str) -> bool:
    if not pred_cat:
        return False
    norm_pred = normalize_category(pred_cat)
    norm_gt = normalize_category(gt_cat)
    return norm_pred == norm_gt


def _safe_float(val: Any) -> float:
    try:
        return float(str(val).replace(",", "").strip())
    except Exception:
        return 0.0


def _download_valid_image(http: httpx.Client, url: str, dest: Path) -> bool:
    try:
        resp = http.get(url)
        resp.raise_for_status()
        with Image.open(io.BytesIO(resp.content)) as im:
            rgb = im.convert("RGB")
            if min(rgb.size) < 120:
                return False
            rgb.save(dest, format="JPEG", quality=90, optimize=True)
            return True
    except Exception:
        return False


def _query_surugaya_with_images(http: httpx.Client, keyword: str, limit: int = 30) -> list[dict[str, Any]]:
    try:
        resp = http.get(SURUGAYA_SEARCH_URL, params={"category": "", "search_word": keyword})
        resp.raise_for_status()
    except Exception:
        return []
    doc = lxml_html.fromstring(resp.text)
    nodes = doc.xpath("//div[contains(@class,'item_box')]/div[contains(@class,'item')]")
    out: list[dict[str, Any]] = []
    for node in nodes:
        if len(out) >= limit:
            break
        title = " ".join("".join(node.xpath(".//div[contains(@class,'title')]//a//text()")).split())
        hrefs = node.xpath(".//div[contains(@class,'title')]//a/@href")
        url = hrefs[0].strip() if hrefs else ""
        if url.startswith("/"):
            url = f"https://www.suruga-ya.jp{url}"
        img_srcs = node.xpath(".//div[contains(@class,'thum')]//img/@src") or node.xpath(".//img/@src")
        img_url = img_srcs[0].strip() if img_srcs else ""
        if img_url.startswith("//"):
            img_url = "https:" + img_url
        elif img_url.startswith("/"):
            img_url = "https://www.suruga-ya.jp" + img_url
        price_texts = [
            " ".join("".join(p.xpath(".//text()")).split())
            for p in node.xpath(".//div[contains(@class,'item_price')]//p")
        ]
        price, _ = _extract_surugaya_price(price_texts)
        if title and img_url and price and price > 0:
            out.append({"title": title, "url": url, "image_url": img_url, "price": price})
    return out


def _generate_dataset_gallery(dataset: dict[str, Any], out_dir: Path) -> Path:
    cards = []
    for s in dataset["samples"]:
        cards.append(
            f'<div class="card">'
            f'<a href="{html.escape(s["image_rel_path"])}" target="_blank">'
            f'<img loading="lazy" src="{html.escape(s["image_rel_path"])}"></a>'
            f'<div class="meta">'
            f'<div class="top"><strong>{html.escape(s["sample_id"])}</strong> '
            f'<span class="tag">{html.escape(s["platform"])}</span> '
            f'<span class="tag cat">{html.escape(s["gt_category"])}</span> '
            f'<span class="tag ch">{html.escape(s["gt_character"])}</span></div>'
            f'<div class="title" title="{html.escape(s["raw_title"])}">{html.escape(s["raw_title"])}</div>'
            f'<div class="sub">¥{int(s["price_jpy"])} · 柄名={html.escape(s["gt_series"] or "-")}</div>'
            f'</div></div>'
        )
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>基准数据集预览 ({dataset['total_samples']} 件)</title>
<style>
  body {{ margin: 0; font-family: system-ui, sans-serif; background: #111418; color: #e6edf3; }}
  header {{ padding: 14px 20px; background: #161b22; border-bottom: 1px solid #30363d; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 14px; padding: 18px; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; overflow: hidden; }}
  .card img {{ width: 100%; height: 220px; object-fit: contain; background: #0d1117; display: block; }}
  .meta {{ padding: 10px; font-size: 12px; }}
  .top {{ display: flex; flex-wrap: wrap; gap: 4px; align-items: center; margin-bottom: 6px; }}
  .tag {{ background: #30363d; padding: 1px 6px; border-radius: 99px; font-size: 11px; }}
  .cat {{ background: #1f6feb33; color: #58a6ff; }}
  .ch {{ background: #23863633; color: #3fb950; }}
  .title {{ color: #c9d1d9; line-height: 1.4; height: 34px; overflow: hidden; }}
  .sub {{ color: #8b949e; margin-top: 6px; }}
</style></head>
<body>
<header>
  <h2 style="margin:0">学マス 真实基准数据集（共 {dataset['total_samples']} 件）</h2>
  <div style="color:#8b949e;font-size:13px;margin-top:4px">来源分布: {html.escape(json.dumps(dataset['by_platform'], ensure_ascii=False))} · 品类分布: {html.escape(json.dumps(dataset['by_category'], ensure_ascii=False))}</div>
</header>
<main class="grid">{"".join(cards)}</main>
</body></html>"""
    p = out_dir / "index.html"
    p.write_text(page, encoding="utf-8")
    return p


def _generate_eval_report_html(report: dict[str, Any], out_dir: Path) -> Path:
    prior = report["arms"]["ip_prior"]
    blind = report["arms"]["blind"]

    def pct(v: float | None) -> str:
        return f"{v * 100:.1f}%" if v is not None else "-"

    def badge(ok: bool, text: str) -> str:
        cls = "ok" if ok else "bad"
        return f'<span class="b {cls}">{"✓" if ok else "✗"} {html.escape(text or "(空)")}</span>'

    cat_rows = []
    for cat in sorted(prior["by_category"].keys()):
        p_st = prior["by_category"][cat]
        b_st = blind["by_category"].get(cat, {"total": p_st["total"], "ip": 0, "char": 0, "cat": 0, "all3": 0})
        t = max(1, p_st["total"])
        cat_rows.append(
            f"<tr><td>{html.escape(cat)}</td><td>{p_st['total']}</td>"
            f"<td>{p_st['char']/t*100:.1f}%</td><td>{p_st['cat']/t*100:.1f}%</td><td>{p_st['all3']/t*100:.1f}%</td>"
            f"<td>{b_st['ip']/t*100:.1f}%</td><td>{b_st['char']/t*100:.1f}%</td><td>{b_st['all3']/t*100:.1f}%</td></tr>"
        )

    sample_rows = []
    for pr, br in zip(prior["rows"], blind["rows"]):
        row_cls = "row-ok" if (pr["all3_ok"] and br["all3_ok"]) else "row-diff"
        sample_rows.append(
            f'<tr class="{row_cls}" data-prior="{int(pr["all3_ok"])}" data-blind="{int(br["all3_ok"])}">'
            f'<td><a href="{html.escape(pr["image_rel_path"])}" target="_blank">'
            f'<img src="{html.escape(pr["image_rel_path"])}" width="72" height="72" style="object-fit:contain;background:#0d1117;border-radius:6px"></a><br>'
            f'<small>{html.escape(pr["sample_id"])} ({html.escape(pr["platform"])})</small></td>'
            f'<td><div><strong>{html.escape(pr["gt_character"])}</strong> · {html.escape(pr["gt_category"])}</div>'
            f'<div class="raw">{html.escape(pr["raw_title"])}</div></td>'
            f'<td>{badge(pr["ip_ok"], pr["pred_ip"])}<br>{badge(pr["char_ok"], pr["pred_character"])}<br>{badge(pr["cat_ok"], pr["pred_category"])}</td>'
            f'<td>{badge(br["ip_ok"], br["pred_ip"])}<br>{badge(br["char_ok"], br["pred_character"])}<br>{badge(br["cat_ok"], br["pred_category"])}</td>'
            f'</tr>'
        )

    pm, bm = prior["metrics"], blind["metrics"]
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>学マス 准确率评测报告</title>
<style>
  body {{ margin: 0; font-family: system-ui, sans-serif; background: #111418; color: #e6edf3; padding: 20px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin: 16px 0 24px; }}
  .kpi {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; }}
  .kpi h3 {{ margin: 0 0 10px; font-size: 15px; color: #58a6ff; }}
  .metric {{ display: flex; justify-content: space-between; padding: 4px 0; border-bottom: 1px solid #21262d; font-size: 14px; }}
  table {{ width: 100%; border-collapse: collapse; background: #161b22; border-radius: 10px; overflow: hidden; margin-bottom: 24px; font-size: 13px; }}
  th, td {{ border: 1px solid #30363d; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #1f242c; }}
  .b {{ display: inline-block; padding: 1px 6px; border-radius: 4px; margin: 2px 0; font-size: 12px; }}
  .ok {{ background: #23863633; color: #3fb950; }}
  .bad {{ background: #f8514933; color: #ff7b72; }}
  .raw {{ color: #8b949e; font-size: 12px; margin-top: 4px; max-width: 340px; }}
  select {{ background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 6px 10px; margin-bottom: 10px; }}
</style></head>
<body>
  <h1 style="margin:0">学マス 真实数据集识别准确率评测报告（N={report['total_samples']}）</h1>
  <p style="color:#8b949e;font-size:13px">视觉模型: {html.escape(str(report['vision_model']))} · 精炼模型: {html.escape(str(report['refiner_model']))} · Mercari 以图搜图: {'开' if report['image_search_enabled'] else '关'} · 总耗时 {report['elapsed_sec']}s</p>

  <div class="kpis">
    <div class="kpi">
      <h3>A 组：指定 --ip 学マス 先验</h3>
      <div class="metric"><span>IP 准确率</span><strong>{pct(pm['ip_accuracy'])}</strong></div>
      <div class="metric"><span>角色名准确率</span><strong>{pct(pm['character_accuracy'])}</strong></div>
      <div class="metric"><span>品类准确率</span><strong>{pct(pm['category_accuracy'])}</strong></div>
      <div class="metric"><span>三项全对率 (IP+角色+品类)</span><strong>{pct(pm['all3_exact_accuracy'])}</strong></div>
      <div class="metric"><span>柄名命中率 ({pm['series_eval_count']}条有真值)</span><strong>{pct(pm['series_hit_rate'])}</strong></div>
    </div>
    <div class="kpi">
      <h3>B 组：不给 IP 盲测</h3>
      <div class="metric"><span>IP 准确率</span><strong>{pct(bm['ip_accuracy'])}</strong></div>
      <div class="metric"><span>角色名准确率</span><strong>{pct(bm['character_accuracy'])}</strong></div>
      <div class="metric"><span>品类准确率</span><strong>{pct(bm['category_accuracy'])}</strong></div>
      <div class="metric"><span>三项全对率 (IP+角色+品类)</span><strong>{pct(bm['all3_exact_accuracy'])}</strong></div>
      <div class="metric"><span>柄名命中率 ({bm['series_eval_count']}条有真值)</span><strong>{pct(bm['series_hit_rate'])}</strong></div>
    </div>
  </div>

  <h2>分品类准确率对比</h2>
  <table>
    <thead><tr><th>品类</th><th>样本数</th><th>先验-角色</th><th>先验-品类</th><th>先验-三项全对</th><th>盲测-IP</th><th>盲测-角色</th><th>盲测-三项全对</th></tr></thead>
    <tbody>{"".join(cat_rows)}</tbody>
  </table>

  <h2>逐样本明细</h2>
  <select id="flt">
    <option value="all">显示全部样本</option>
    <option value="prior_err">仅看「先验组」出错样本</option>
    <option value="blind_err">仅看「盲测组」出错样本</option>
  </select>
  <table>
    <thead><tr><th>图片</th><th>真实标签 (Ground Truth)</th><th>A 组（--ip 学マス）</th><th>B 组（盲测）</th></tr></thead>
    <tbody id="tbody">{"".join(sample_rows)}</tbody>
  </table>
<script>
  const rows = Array.from(document.querySelectorAll('#tbody tr'));
  document.getElementById('flt').addEventListener('change', e => {{
    const v = e.target.value;
    rows.forEach(r => {{
      if (v === 'prior_err') r.style.display = r.dataset.prior === '0' ? '' : 'none';
      else if (v === 'blind_err') r.style.display = r.dataset.blind === '0' ? '' : 'none';
      else r.style.display = '';
    }});
  }});
</script>
</body></html>"""
    p = out_dir / "eval_report.html"
    p.write_text(page, encoding="utf-8")
    return p
