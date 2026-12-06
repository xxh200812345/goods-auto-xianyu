"""角色参考图特征库：关键词自动采集 + AI 头部筛选与自洽去噪 + CCIP 角色特征匹配。"""
from __future__ import annotations

import io
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from lxml import html as lxml_html
from PIL import Image, ImageOps

from src.identifier.catalog import (
    CharacterEntry,
    IPProfile,
    match_characters_in_text,
    resolve_ip_scope,
)
from src.pricing.mercari import DEFAULT_UA, MercariAdapter
from src.pricing.surugaya import SURUGAYA_SEARCH_URL

DEFAULT_GALLERY_ROOT = Path("data/char_gallery")
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
_BUNDLE_RE = re.compile(
    r"(まとめ売り|まとめ|セット|コンプ|全\d+種|\d+点|\d+個|\d+枚|引退|バラ売り|BOX|ボックス|専用)",
    re.IGNORECASE,
)

# 已知 IP 官网直采配置（作为可选高质量锚点，不强依赖）
_GAKUMAS_OFFICIAL_SLUGS: dict[str, str] = {
    "花海咲季": "saki",
    "月村手毬": "temari",
    "藤田ことね": "kotone",
    "有村麻央": "mao",
    "葛城リーリヤ": "lilja",
    "倉本千奈": "china",
    "紫雲清夏": "sumika",
    "篠澤広": "hiro",
    "十王星南": "sena",
    "秦谷美鈴": "misuzu",
    "花海佑芽": "ume",
    "姫崎莉波": "rinami",
}


@dataclass(frozen=True)
class CharacterVisualMatch:
    canonical_jp: str
    canonical_cn: str
    ip_key: str
    distance: float
    similarity: float
    min_distance: float
    head_detected: bool
    ref_count: int


def _open_rgb(image_or_path: str | Path | Image.Image) -> Image.Image:
    if isinstance(image_or_path, Image.Image):
        img = image_or_path
    else:
        with Image.open(image_or_path) as im:
            img = ImageOps.exif_transpose(im).copy()
    if img.mode != "RGB":
        # 透明底 PNG 统一铺白底，避免黑边干扰
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            bg.alpha_composite(rgba)
            img = bg.convert("RGB")
        else:
            img = img.convert("RGB")
    return img


def _crop_primary_head(
    img: Image.Image,
    *,
    conf_threshold: float = 0.45,
    pad_ratio: float = 0.18,
    min_head_px: int = 36,
) -> tuple[Image.Image, bool, int, float]:
    """检测二次元头部并按外扩比例裁切主头部区域。

    Returns:
        (cropped_img, head_detected, total_heads, best_conf)
    """
    from imgutils.detect import detect_heads

    w, h = img.size
    raw_heads = detect_heads(img, conf_threshold=conf_threshold)
    valid: list[tuple[tuple[int, int, int, int], float, float]] = []
    for bbox, _label, score in raw_heads:
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        bw, bh = x2 - x1, y2 - y1
        if bw < min_head_px or bh < min_head_px:
            continue
        area = float(bw * bh)
        valid.append(((x1, y1, x2, y2), float(score), area))

    if not valid:
        return img, False, 0, 0.0

    # 优先选面积与置信度综合最高的主头部
    valid.sort(key=lambda item: item[2] * (0.5 + item[1]), reverse=True)
    (x1, y1, x2, y2), best_conf, _ = valid[0]
    bw, bh = x2 - x1, y2 - y1
    px = int(round(bw * pad_ratio))
    py = int(round(bh * pad_ratio))
    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)
    cx2 = min(w, x2 + px)
    cy2 = min(h, y2 + py)
    return img.crop((cx1, cy1, cx2, cy2)), True, len(valid), best_conf


def _laplacian_sharpness(img: Image.Image) -> float:
    arr = np.asarray(img.convert("L"), dtype=np.uint8)
    return float(cv2.Laplacian(arr, cv2.CV_64F).var())


def _extract_ccip_feature(img: Image.Image) -> np.ndarray:
    from imgutils.metrics import ccip_extract_feature

    feat = ccip_extract_feature(img)
    return np.asarray(feat, dtype=np.float32).reshape(-1)


def _ccip_distance_matrix(feats: list[np.ndarray]) -> np.ndarray:
    from imgutils.metrics import ccip_batch_differences

    mat = ccip_batch_differences(feats)
    return np.asarray(mat, dtype=np.float32)


def _download_image_bytes(http: httpx.Client, url: str) -> Image.Image | None:
    try:
        resp = http.get(url, timeout=15.0)
        if resp.status_code != 200 or len(resp.content) < 2500:
            return None
        with Image.open(io.BytesIO(resp.content)) as im:
            im.load()
            if min(im.size) < 96:
                return None
            return _open_rgb(im)
    except Exception:
        return None


def _query_surugaya_candidates(
    http: httpx.Client,
    keyword: str,
    limit: int = 16,
) -> list[dict[str, str]]:
    try:
        resp = http.get(
            SURUGAYA_SEARCH_URL,
            params={"category": "", "search_word": keyword},
            timeout=15.0,
        )
        if resp.status_code != 200:
            return []
        tree = lxml_html.fromstring(resp.text)
    except Exception:
        return []

    out: list[dict[str, str]] = []
    for box in tree.xpath("//div[contains(@class,'item_box')]"):
        title_nodes = box.xpath(".//p[contains(@class,'title')]//a")
        if not title_nodes:
            continue
        title = title_nodes[0].text_content().strip()
        href = (title_nodes[0].get("href") or "").strip()
        url = f"https://www.suruga-ya.jp{href}" if href.startswith("/") else href
        img_nodes = box.xpath(".//div[contains(@class,'photo_box')]//img")
        img_url = ""
        if img_nodes:
            img_url = (
                img_nodes[0].get("data-original")
                or img_nodes[0].get("data-src")
                or img_nodes[0].get("src")
                or ""
            ).strip()
        if img_url.startswith("//"):
            img_url = f"https:{img_url}"
        elif img_url.startswith("/"):
            img_url = f"https://www.suruga-ya.jp{img_url}"
        if not title or not img_url or "no_photo" in img_url.lower():
            continue
        out.append({"platform": "surugaya", "title": title, "url": url, "image_url": img_url})
        if len(out) >= limit:
            break
    return out


def _collect_character_candidates(
    http: httpx.Client,
    mercari: MercariAdapter,
    ip_prof: IPProfile,
    char: CharacterEntry,
    *,
    exclude_urls: set[str],
    exclude_img_urls: set[str],
    include_official: bool = True,
    max_candidates: int = 18,
    sleep_sec: float = 0.35,
) -> list[dict[str, Any]]:
    """按「官网锚点（可选）+ 骏河屋关键词 + 煤炉关键词」拉取某位角色的候选单人图。"""
    candidates: list[dict[str, Any]] = []
    seen_img: set[str] = set()

    def _add(item: dict[str, Any]) -> None:
        img_url = item.get("image_url", "")
        src_url = item.get("url", "")
        if not img_url or img_url in seen_img or img_url in exclude_img_urls:
            return
        if src_url and src_url in exclude_urls:
            return
        seen_img.add(img_url)
        candidates.append(item)

    # 1. 可选官网锚点（学マス官网高清立绘 + 头像）
    if include_official and ip_prof.key == "gakumas":
        slug = _GAKUMAS_OFFICIAL_SLUGS.get(char.canonical_jp)
        if slug:
            for fname in ("default.png", "thumb.png"):
                _add(
                    {
                        "platform": "official",
                        "title": f"{ip_prof.canonical_jp} {char.canonical_jp} official {fname}",
                        "url": f"https://gakuen.idolmaster-official.jp/idol/{slug}/",
                        "image_url": f"https://gakuen.idolmaster-official.jp/assets/img/idol/{slug}/{fname}",
                        "is_anchor": True,
                    }
                )

    # 2. 骏河屋关键词搜索（白底商品图干净、标题规范）
    s_kw = f"{ip_prof.canonical_jp} {char.canonical_jp}"
    for item in _query_surugaya_candidates(http, s_kw, limit=20):
        title = item["title"]
        if _BUNDLE_RE.search(title):
            continue
        matched = match_characters_in_text(title, ip_scope=ip_prof.key)
        if len(matched) == 1 and matched[0].canonical_jp == char.canonical_jp:
            item["is_anchor"] = False
            _add(item)
            if len(candidates) >= max_candidates // 2 + 2:
                break
    time.sleep(sleep_sec)

    # 3. Mercari JP 关键词搜索（覆盖吧唧/立牌/挂件/Q版等真实周边画风）
    ip_short = "学マス" if ip_prof.key == "gakumas" else ip_prof.canonical_jp
    for suffix in ("缶バッジ", "アクリルスタンド", "アクリルキーホルダー"):
        if len(candidates) >= max_candidates:
            break
        kw = f"{ip_short} {char.canonical_jp} {suffix}"
        try:
            raw_items = mercari._query_once(http, kw, "STATUS_ON_SALE", 24)
        except Exception:
            raw_items = []
        added_this = 0
        for raw in raw_items:
            item_id = str(raw.get("id") or "").strip()
            title = str(raw.get("name") or "").strip()
            thumbs = raw.get("thumbnails") or []
            img_url = str(thumbs[0]).strip() if thumbs else ""
            src_url = f"https://jp.mercari.com/item/{item_id}" if item_id else ""
            if not item_id or not title or not img_url or _BUNDLE_RE.search(title):
                continue
            matched = match_characters_in_text(title, ip_scope=ip_prof.key)
            if len(matched) != 1 or matched[0].canonical_jp != char.canonical_jp:
                continue
            _add(
                {
                    "platform": "mercari",
                    "title": title,
                    "url": src_url,
                    "image_url": img_url,
                    "is_anchor": False,
                }
            )
            added_this += 1
            if added_this >= 4 or len(candidates) >= max_candidates:
                break
        time.sleep(sleep_sec)

    return candidates[:max_candidates]


def build_character_gallery(
    ip_scope: str,
    *,
    gallery_root: str | Path = DEFAULT_GALLERY_ROOT,
    target_per_char: int = 6,
    exclude_dataset_path: str | Path | None = None,
    include_official: bool = True,
    sleep_sec: float = 0.35,
) -> dict[str, Any]:
    """为指定 IP 自动采集、AI 筛选清晰单人图、CCIP 自洽去噪并建立角色特征索引。"""
    ip_prof = resolve_ip_scope(ip_scope)
    if ip_prof is None or not ip_prof.characters:
        raise ValueError(f"未在内置词典中找到 IP 或角色表: {ip_scope}")

    exclude_urls: set[str] = set()
    exclude_img_urls: set[str] = set()
    if exclude_dataset_path:
        ds_file = Path(exclude_dataset_path)
        if ds_file.is_dir():
            ds_file = ds_file / "dataset.json"
        if ds_file.exists():
            ds = json.loads(ds_file.read_text(encoding="utf-8"))
            for s in ds.get("samples") or []:
                if s.get("source_url"):
                    exclude_urls.add(str(s["source_url"]).strip())
                if s.get("image_url"):
                    exclude_img_urls.add(str(s["image_url"]).strip())

    ip_dir = Path(gallery_root) / ip_prof.key
    ip_dir.mkdir(parents=True, exist_ok=True)

    mercari = MercariAdapter()
    http = httpx.Client(timeout=15.0, follow_redirects=True, headers={"User-Agent": DEFAULT_UA})
    summary_chars: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        for char in ip_prof.characters:
            cands = _collect_character_candidates(
                http,
                mercari,
                ip_prof,
                char,
                exclude_urls=exclude_urls,
                exclude_img_urls=exclude_img_urls,
                include_official=include_official,
                max_candidates=max(16, target_per_char * 3),
                sleep_sec=sleep_sec,
            )

            # AI 筛选：单人清晰头部 + CCIP 特征提取
            valid_items: list[dict[str, Any]] = []
            for cand in cands:
                img = _download_image_bytes(http, cand["image_url"])
                if img is None:
                    continue
                head_crop, detected, n_heads, conf = _crop_primary_head(
                    img, conf_threshold=0.45, pad_ratio=0.18, min_head_px=40
                )
                # 只保留清晰单人图（非锚点要求恰好检出 1~2 个头且主头置信度 >= 0.50）
                if not detected:
                    continue
                if not cand.get("is_anchor") and (n_heads > 2 or conf < 0.50):
                    continue
                sharpness = _laplacian_sharpness(head_crop)
                if not cand.get("is_anchor") and sharpness < 25.0:
                    continue
                feat = _extract_ccip_feature(head_crop)
                valid_items.append(
                    {
                        **cand,
                        "img": img,
                        "head_crop": head_crop,
                        "head_conf": round(conf, 4),
                        "sharpness": round(sharpness, 2),
                        "feat": feat,
                    }
                )

            # CCIP 自洽去噪：踢掉离群错标图，并去重保留多样清晰的 Top-K
            selected = _select_clean_prototypes(valid_items, target_k=target_per_char)

            char_dir = ip_dir / char.canonical_jp
            char_dir.mkdir(parents=True, exist_ok=True)
            # 清理旧文件避免残留
            for old in char_dir.iterdir():
                if old.is_file() and old.suffix.lower() in _IMAGE_EXTS:
                    old.unlink()

            saved_meta: list[dict[str, Any]] = []
            for idx, item in enumerate(selected, start=1):
                fname = f"{idx:02d}_{item['platform']}.jpg"
                out_path = char_dir / fname
                item["img"].save(out_path, format="JPEG", quality=92)
                saved_meta.append(
                    {
                        "file": f"{char.canonical_jp}/{fname}",
                        "platform": item["platform"],
                        "title": item["title"],
                        "url": item["url"],
                        "image_url": item["image_url"],
                        "head_conf": item["head_conf"],
                        "sharpness": item["sharpness"],
                        "consistency_dist": round(float(item.get("consistency_dist", 0.0)), 4),
                    }
                )

            summary_chars.append(
                {
                    "canonical_jp": char.canonical_jp,
                    "canonical_cn": char.canonical_cn,
                    "candidates_fetched": len(cands),
                    "head_passed": len(valid_items),
                    "selected_count": len(selected),
                    "items": saved_meta,
                }
            )
    finally:
        http.close()

    meta = {
        "ip_key": ip_prof.key,
        "ip_jp": ip_prof.canonical_jp,
        "ip_cn": ip_prof.canonical_cn,
        "target_per_char": target_per_char,
        "excluded_urls_count": len(exclude_urls),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "characters": summary_chars,
    }
    (ip_dir / "gallery_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 顺带构建特征缓存索引
    index_stats = rebuild_gallery_index(ip_prof.key, gallery_root=gallery_root)
    meta["index"] = index_stats
    return meta


def _select_clean_prototypes(
    items: list[dict[str, Any]],
    *,
    target_k: int,
) -> list[dict[str, Any]]:
    """基于 CCIP 两两距离剔除离群错标图，兼顾清晰度与多样性筛选 Top-K 原型。"""
    if not items:
        return []
    if len(items) == 1:
        items[0]["consistency_dist"] = 0.0
        return items

    feats = [it["feat"] for it in items]
    dmat = _ccip_distance_matrix(feats)
    anchor_indices = [i for i, it in enumerate(items) if it.get("is_anchor")]

    for i, it in enumerate(items):
        if anchor_indices and not it.get("is_anchor"):
            # 若有官网锚点，优先计算到锚点的最小距离与全组中位距离的加权和
            anchor_dist = float(min(dmat[i, a] for a in anchor_indices))
            others = [float(dmat[i, j]) for j in range(len(items)) if j != i]
            med_dist = float(np.median(others)) if others else 0.0
            it["consistency_dist"] = 0.6 * anchor_dist + 0.4 * med_dist
        else:
            others = [float(dmat[i, j]) for j in range(len(items)) if j != i]
            it["consistency_dist"] = float(np.median(others)) if others else 0.0

    # 排序：锚点优先，其次按一致性距离升序（越接近中心越可信），再按置信度与清晰度
    order = sorted(
        range(len(items)),
        key=lambda i: (
            0 if items[i].get("is_anchor") else 1,
            items[i]["consistency_dist"],
            -items[i]["head_conf"],
            -items[i]["sharpness"],
        ),
    )

    # 剔除明显离群的错标图（非锚点且一致性距离 > 0.28）
    selected_idx: list[int] = []
    for i in order:
        if len(selected_idx) >= target_k:
            break
        it = items[i]
        if not it.get("is_anchor") and it["consistency_dist"] > 0.28 and len(selected_idx) >= 2:
            continue
        # 避免把几乎一模一样的重复缩略图塞满配额
        if any(float(dmat[i, prev]) < 0.055 for prev in selected_idx) and not it.get("is_anchor"):
            continue
        selected_idx.append(i)

    return [items[i] for i in selected_idx]


def rebuild_gallery_index(
    ip_key: str,
    *,
    gallery_root: str | Path = DEFAULT_GALLERY_ROOT,
) -> dict[str, Any]:
    """扫描 `data/char_gallery/<ip_key>/<角色名>/` 下的所有图片，提取头部 CCIP 特征并保存为 `.npz`。"""
    ip_prof = resolve_ip_scope(ip_key)
    resolved_key = ip_prof.key if ip_prof else ip_key
    ip_dir = Path(gallery_root) / resolved_key
    if not ip_dir.exists():
        raise FileNotFoundError(f"角色特征库目录不存在: {ip_dir}")

    feats: list[np.ndarray] = []
    labels_jp: list[str] = []
    rel_paths: list[str] = []

    for sub in sorted(ip_dir.iterdir()):
        if not sub.is_dir():
            continue
        char_jp = sub.name
        for img_file in sorted(sub.iterdir()):
            if not img_file.is_file() or img_file.suffix.lower() not in _IMAGE_EXTS:
                continue
            try:
                img = _open_rgb(img_file)
                head_crop, _det, _n, _conf = _crop_primary_head(img, conf_threshold=0.40, pad_ratio=0.18)
                feat = _extract_ccip_feature(head_crop)
                feats.append(feat)
                labels_jp.append(char_jp)
                rel_paths.append(f"{char_jp}/{img_file.name}")
            except Exception:
                continue

    if not feats:
        raise RuntimeError(f"在 {ip_dir} 下未成功提取任何角色特征")

    feat_mat = np.stack(feats, axis=0).astype(np.float32)
    idx_path = ip_dir / "gallery_index.npz"
    np.savez_compressed(
        idx_path,
        features=feat_mat,
        labels_jp=np.array(labels_jp, dtype=object),
        rel_paths=np.array(rel_paths, dtype=object),
    )
    return {
        "index_path": str(idx_path.resolve()),
        "total_prototypes": len(feats),
        "total_characters": len(set(labels_jp)),
    }


class CharacterGalleryMatcher:
    """加载指定 IP 的角色参考图特征库，对单品实拍图做头部裁切 + CCIP 角色匹配。"""

    def __init__(
        self,
        ip_scope: str,
        *,
        gallery_root: str | Path = DEFAULT_GALLERY_ROOT,
    ) -> None:
        ip_prof = resolve_ip_scope(ip_scope)
        self.ip_key = ip_prof.key if ip_prof else ip_scope
        self.ip_prof = ip_prof
        self.ip_dir = Path(gallery_root) / self.ip_key
        self._cn_map: dict[str, str] = {}
        if ip_prof:
            for ch in ip_prof.characters:
                self._cn_map[ch.canonical_jp] = ch.canonical_cn

        self._features: np.ndarray | None = None
        self._labels_jp: list[str] = []
        self._load_index()

    @property
    def is_ready(self) -> bool:
        return self._features is not None and len(self._labels_jp) > 0

    def _load_index(self) -> None:
        idx_path = self.ip_dir / "gallery_index.npz"
        if not idx_path.exists():
            if self.ip_dir.exists() and any(p.is_dir() for p in self.ip_dir.iterdir()):
                rebuild_gallery_index(self.ip_key, gallery_root=self.ip_dir.parent)
            else:
                return
        data = np.load(idx_path, allow_pickle=True)
        self._features = np.asarray(data["features"], dtype=np.float32)
        self._labels_jp = [str(x) for x in data["labels_jp"].tolist()]

    def match_image(
        self,
        image_path: str | Path,
        *,
        top_k: int = 3,
    ) -> list[CharacterVisualMatch]:
        if not self.is_ready or self._features is None:
            return []
        from imgutils.metrics import ccip_batch_differences

        img = _open_rgb(image_path)
        head_crop, detected, _n, _conf = _crop_primary_head(img, conf_threshold=0.35, pad_ratio=0.18)
        query_feat = _extract_ccip_feature(head_crop)

        # 一次性用 CCIP batch 计算 query 到所有原型的距离
        all_feats = [query_feat, *[self._features[i] for i in range(self._features.shape[0])]]
        dmat = np.asarray(ccip_batch_differences(all_feats), dtype=np.float32)
        dists = dmat[0, 1:]

        by_char: dict[str, list[float]] = {}
        for lbl, d in zip(self._labels_jp, dists):
            by_char.setdefault(lbl, []).append(float(d))

        results: list[CharacterVisualMatch] = []
        for char_jp, d_list in by_char.items():
            d_sorted = sorted(d_list)
            # Top-2 最小距离均值（单图抗偶然撞脸，同时保留跨画风/Q版的多原型优势）
            agg_dist = float(np.mean(d_sorted[:2])) if len(d_sorted) >= 2 else d_sorted[0]
            min_dist = d_sorted[0]
            sim = max(0.0, 1.0 - agg_dist)
            results.append(
                CharacterVisualMatch(
                    canonical_jp=char_jp,
                    canonical_cn=self._cn_map.get(char_jp, char_jp),
                    ip_key=self.ip_key,
                    distance=round(agg_dist, 4),
                    similarity=round(sim, 4),
                    min_distance=round(min_dist, 4),
                    head_detected=detected,
                    ref_count=len(d_list),
                )
            )

        results.sort(key=lambda r: (r.distance, r.min_distance))
        return results[:top_k]

    def match_as_dicts(self, image_path: str | Path, *, top_k: int = 3) -> list[dict[str, Any]]:
        return [asdict(m) for m in self.match_image(image_path, top_k=top_k)]
