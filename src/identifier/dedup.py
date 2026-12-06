"""切图去重与同柄聚类模块（默认按单张原图内去重，支持 DINOv2 / pHash 可插拔替换）。"""
from __future__ import annotations

import html
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import cv2
import numpy as np
from PIL import Image, ImageOps

DEFAULT_DINOV2_MODEL = "facebook/dinov2-base"
_CROP_STEM_RE = re.compile(r"^(.+)_crop_\d+$")


@dataclass
class ClusterMember:
    path: str
    filename: str
    similarity: float
    sharpness: float
    width: int
    height: int


@dataclass
class DedupCluster:
    cluster_id: str
    source_photo: str
    count: int
    representative: str
    representative_filename: str
    min_similarity: float
    avg_similarity: float
    members: list[ClusterMember] = field(default_factory=list)


class ImageEmbedder(Protocol):
    """所有去重特征提取后端需实现的最小协议。"""

    name: str

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        """返回 L2 归一化特征矩阵，shape = (N, D)，dtype = float32。"""
        ...


# ---------------------------------------------------------------------------
# 1. DINOv2 特征提取后端（RTX 4090 主力，零新增依赖）
# ---------------------------------------------------------------------------
_DINOV2_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


class DINOv2Embedder:
    """基于 HuggingFace transformers 的视觉向量提取器（默认 facebook/dinov2-base）。"""

    name = "dinov2"

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_id = (model_id or os.getenv("DEDUP_MODEL") or DEFAULT_DINOV2_MODEL).strip()
        self.device = (device or os.getenv("DEDUP_DEVICE") or "").strip()
        self.batch_size = batch_size

    @staticmethod
    def is_available() -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            return True
        except Exception:
            return False

    def _load(self) -> tuple[Any, Any, str]:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if device.startswith("cuda") and torch.cuda.is_available():
            frac = min(0.85, float(os.getenv("AI_MAX_VRAM_FRACTION", "0.85")))
            try:
                torch.cuda.set_per_process_memory_fraction(frac)
            except Exception:
                pass
        key = (self.model_id, device)
        if key not in _DINOV2_CACHE:
            processor = AutoImageProcessor.from_pretrained(self.model_id)
            model = AutoModel.from_pretrained(self.model_id).to(device)
            model.eval()
            _DINOV2_CACHE[key] = (processor, model)
        processor, model = _DINOV2_CACHE[key]
        return processor, model, device

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, 1), dtype=np.float32)
        import torch

        processor, model, device = self._load()
        chunks: list[np.ndarray] = []
        for i in range(0, len(images), self.batch_size):
            batch = [im.convert("RGB") for im in images[i : i + self.batch_size]]
            inputs = processor(images=batch, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
                if hasattr(outputs, "last_hidden_state"):
                    # CLS token 对物体柄图/构图辨识度极佳
                    feats = outputs.last_hidden_state[:, 0, :]
                elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                    feats = outputs.pooler_output
                else:
                    feats = outputs[0][:, 0, :]
                feats = torch.nn.functional.normalize(feats.float(), p=2, dim=-1)
                chunks.append(feats.cpu().numpy().astype(np.float32))
        return np.vstack(chunks)


# ---------------------------------------------------------------------------
# 2. 轻量 pHash + 颜色直方图后端（零模型依赖兜底 / 离线单测）
# ---------------------------------------------------------------------------
class PHashEmbedder:
    """结合低频 DCT 结构特征与 HSV 颜色直方图的轻量向量化器（无需 PyTorch）。"""

    name = "phash"

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, 1), dtype=np.float32)
        vecs: list[np.ndarray] = []
        for im in images:
            rgb = np.array(im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            dct = cv2.dct(cv2.resize(gray, (32, 32)))[:8, :8].flatten()
            dct = dct - dct.mean()
            dct_norm = dct / (np.linalg.norm(dct) + 1e-6)

            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            hist_h = cv2.calcHist([hsv], [0], None, [24], [0, 180]).flatten()
            hist_s = cv2.calcHist([hsv], [1], None, [12], [0, 256]).flatten()
            hist_v = cv2.calcHist([hsv], [2], None, [12], [0, 256]).flatten()
            color = np.concatenate([hist_h, hist_s, hist_v]).astype(np.float32)
            color_norm = color / (np.linalg.norm(color) + 1e-6)

            combined = np.concatenate([dct_norm * 0.65, color_norm * 0.35]).astype(np.float32)
            combined = combined / (np.linalg.norm(combined) + 1e-6)
            vecs.append(combined)
        return np.vstack(vecs)


# ---------------------------------------------------------------------------
# 后端注册表与工厂
# ---------------------------------------------------------------------------
EmbedderFactory = Callable[..., ImageEmbedder]
_EMBEDDER_REGISTRY: dict[str, EmbedderFactory] = {}


def register_embedder(name: str, factory: EmbedderFactory) -> None:
    _EMBEDDER_REGISTRY[name.strip().lower()] = factory


def list_dedup_backends() -> list[str]:
    base = ["auto", "dinov2", "phash"]
    for k in sorted(_EMBEDDER_REGISTRY):
        if k not in base:
            base.append(k)
    return base


def create_embedder(backend: str | None = None, **kwargs: Any) -> ImageEmbedder:
    chosen = (backend or os.getenv("DEDUP_BACKEND") or "auto").strip().lower()
    if chosen in _EMBEDDER_REGISTRY:
        return _EMBEDDER_REGISTRY[chosen](**kwargs)
    if chosen == "auto":
        if DINOv2Embedder.is_available():
            return DINOv2Embedder(**kwargs)
        return PHashEmbedder()
    if chosen == "dinov2":
        if not DINOv2Embedder.is_available():
            raise RuntimeError("未检测到 torch / transformers，无法使用 dinov2 去重后端；请改用 --backend phash")
        return DINOv2Embedder(**kwargs)
    if chosen == "phash":
        return PHashEmbedder()
    raise ValueError(f"未知的去重后端: {chosen!r}，可选: {', '.join(list_dedup_backends())}")


# ---------------------------------------------------------------------------
# 核心聚类与去重流程
# ---------------------------------------------------------------------------
def deduplicate_crops(
    cropped_dir: str | Path,
    output_dir: str | Path,
    *,
    scope: str = "per_photo",
    backend: str | None = None,
    embedder: ImageEmbedder | None = None,
    embedder_kwargs: dict[str, Any] | None = None,
    threshold: float = 0.79,
    min_pair_margin: float = 0.06,
    color_gate_threshold: float = 0.55,
    copy_representatives: bool = True,
    save_gallery: bool = True,
) -> dict[str, Any]:
    """对切图目录中的单品图执行去重聚类，默认按单张原图内去重（per_photo）。"""
    src_dir = Path(cropped_dir)
    if not src_dir.exists():
        raise FileNotFoundError(f"切图目录不存在: {src_dir}")

    crop_files = sorted(
        p
        for p in src_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        and not p.stem.endswith("_debug")
    )

    emb = embedder or create_embedder(backend, **(embedder_kwargs or {}))
    groups = _group_crop_files(crop_files, scope=scope)

    all_clusters: list[DedupCluster] = []
    cluster_seq = 0

    for photo_key, paths in groups.items():
        if not paths:
            continue
        pil_images: list[Image.Image] = []
        sharpness_list: list[float] = []
        sizes: list[tuple[int, int]] = []
        for p in paths:
            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                pil_images.append(rgb)
                sizes.append(rgb.size)
                sharpness_list.append(_estimate_sharpness(rgb))

        features = emb.embed(pil_images)
        sim_matrix = np.clip(features @ features.T, -1.0, 1.0)
        if color_gate_threshold > 0 and len(pil_images) > 1:
            color_sim = _compute_hsv_color_similarity(pil_images)
            # 颜色直方图门控：阻止 DINOv2 把“同规格圆吧唧但发色/底色完全不同的两个角色”误合并
            mismatch = color_sim < color_gate_threshold
            np.fill_diagonal(mismatch, False)
            sim_matrix = np.where(mismatch, np.minimum(sim_matrix, color_sim), sim_matrix)
        index_clusters = _average_linkage_cluster(
            sim_matrix,
            threshold=threshold,
            min_pair_threshold=max(0.0, threshold - min_pair_margin),
        )

        # 按原始切图最小序号排序簇，保持阅读顺序
        index_clusters.sort(key=lambda idxs: min(idxs))

        for idxs in index_clusters:
            cluster_seq += 1
            rep_idx = _pick_representative(idxs, sim_matrix, sharpness_list, sizes)
            pair_sims = [
                float(sim_matrix[a, b])
                for pos_a, a in enumerate(idxs)
                for b in idxs[pos_a + 1 :]
            ]
            min_sim = min(pair_sims) if pair_sims else 1.0
            avg_sim = float(sum(pair_sims) / len(pair_sims)) if pair_sims else 1.0

            members: list[ClusterMember] = []
            for idx in sorted(idxs):
                p = paths[idx]
                w, h = sizes[idx]
                members.append(
                    ClusterMember(
                        path=str(p.resolve()),
                        filename=p.name,
                        similarity=round(float(sim_matrix[idx, rep_idx]), 4),
                        sharpness=round(sharpness_list[idx], 2),
                        width=w,
                        height=h,
                    )
                )

            rep_path = paths[rep_idx]
            all_clusters.append(
                DedupCluster(
                    cluster_id=f"C{cluster_seq:04d}",
                    source_photo=photo_key,
                    count=len(idxs),
                    representative=str(rep_path.resolve()),
                    representative_filename=rep_path.name,
                    min_similarity=round(min_sim, 4),
                    avg_similarity=round(avg_sim, 4),
                    members=members,
                )
            )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = out_dir / "representatives"
    if copy_representatives:
        rep_dir.mkdir(parents=True, exist_ok=True)
        for cl in all_clusters:
            src_p = Path(cl.representative)
            dst_name = f"{cl.cluster_id}_x{cl.count}_{src_p.name}"
            shutil.copy2(src_p, rep_dir / dst_name)

    manifest: dict[str, Any] = {
        "source_dir": str(src_dir.resolve()),
        "output_dir": str(out_dir.resolve()),
        "scope": scope,
        "backend": emb.name,
        "threshold": threshold,
        "total_photos": len(groups),
        "total_crops": len(crop_files),
        "unique_clusters": len(all_clusters),
        "duplicate_clusters": sum(1 for c in all_clusters if c.count > 1),
        "reduction_ratio": round(
            1.0 - (len(all_clusters) / float(len(crop_files))) if crop_files else 0.0,
            4,
        ),
        "clusters": [asdict(c) for c in all_clusters],
    }

    manifest_path = out_dir / "dedup_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    gallery_path: Path | None = None
    if save_gallery:
        gallery_path = generate_dedup_gallery(manifest, out_dir)
        manifest["gallery_path"] = str(gallery_path.resolve())

    manifest["manifest_path"] = str(manifest_path.resolve())
    return manifest


def _group_crop_files(crop_files: list[Path], scope: str) -> dict[str, list[Path]]:
    if scope == "global":
        return {"ALL": list(crop_files)}
    if scope != "per_photo":
        raise ValueError(f"不支持的去重范围 scope={scope!r}，可选: per_photo | global")
    groups: dict[str, list[Path]] = {}
    for p in crop_files:
        m = _CROP_STEM_RE.match(p.stem)
        key = m.group(1) if m else p.stem
        groups.setdefault(key, []).append(p)
    return dict(sorted(groups.items()))


def _average_linkage_cluster(
    sim_matrix: np.ndarray,
    *,
    threshold: float = 0.86,
    min_pair_threshold: float = 0.80,
) -> list[list[int]]:
    """纯 NumPy 平均链接层次聚类 + 最小成对相似度门控（防止链式漂移误合）。"""
    n = sim_matrix.shape[0]
    clusters: list[list[int]] = [[i] for i in range(n)]
    if n <= 1:
        return clusters

    while len(clusters) > 1:
        best_pair: tuple[int, int] | None = None
        best_sim = -1.0
        m = len(clusters)
        for i in range(m):
            ci = clusters[i]
            for j in range(i + 1, m):
                cj = clusters[j]
                sub = sim_matrix[np.ix_(ci, cj)]
                if float(sub.min()) < min_pair_threshold:
                    continue
                avg_s = float(sub.mean())
                if avg_s >= threshold and avg_s > best_sim:
                    best_sim = avg_s
                    best_pair = (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]

    return clusters


def _compute_hsv_color_similarity(images: list[Image.Image]) -> np.ndarray:
    """计算每张切图中心 80% 区域的 HSV（色相×饱和度）直方图余弦相似度矩阵，抗反光且对发色/包装色敏感。"""
    hists: list[np.ndarray] = []
    for img in images:
        rgb = np.asarray(img.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.uint8)
        crop = rgb[12:116, 12:116]
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 8], [0, 180, 0, 256]).reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(hist))
        if norm > 1e-8:
            hist /= norm
        hists.append(hist)
    mat = np.vstack(hists)
    return np.clip(mat @ mat.T, 0.0, 1.0)


def _estimate_sharpness(image: Image.Image) -> float:
    """用灰度拉普拉斯方差评估清晰度。"""
    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _pick_representative(
    idxs: list[int],
    sim_matrix: np.ndarray,
    sharpness_list: list[float],
    sizes: list[tuple[int, int]],
) -> int:
    if len(idxs) == 1:
        return idxs[0]
    max_sharp = max(sharpness_list[i] for i in idxs) or 1.0
    max_area = max(sizes[i][0] * sizes[i][1] for i in idxs) or 1

    best_idx = idxs[0]
    best_score = -1.0
    for i in idxs:
        centrality = float(np.mean([sim_matrix[i, j] for j in idxs]))
        sharp_norm = sharpness_list[i] / max_sharp
        area_norm = (sizes[i][0] * sizes[i][1]) / float(max_area)
        score = 0.50 * centrality + 0.30 * sharp_norm + 0.20 * area_norm
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx


def generate_dedup_gallery(manifest: dict[str, Any], output_dir: str | Path) -> Path:
    """生成去重中间产物交互式质检画廊 index.html（支持按原图、复数簇、最低相似度排序筛选）。"""
    out_dir = Path(output_dir)
    src_dir = Path(manifest["source_dir"])
    # 使用相对路径或复制到预览目录的链接：为了离线 & HTTP 双可用，将原切图目录软链或直接相对于 HTTP 根目录
    # 若通过 http.server 在 out_dir 提供服务，直接从 crops/ 目录访问最稳（构建轻量硬链接/复制）
    crops_mirror = out_dir / "crops"
    crops_mirror.mkdir(parents=True, exist_ok=True)
    for cl in manifest["clusters"]:
        for mem in cl["members"]:
            src_p = Path(mem["path"])
            dst_p = crops_mirror / src_p.name
            if src_p.exists() and not dst_p.exists():
                try:
                    os.link(src_p, dst_p)
                except OSError:
                    shutil.copy2(src_p, dst_p)

    cards: list[str] = []
    for cl in manifest["clusters"]:
        cid = cl["cluster_id"]
        photo = cl["source_photo"]
        cnt = cl["count"]
        min_sim = cl["min_similarity"]
        rep_file = cl["representative_filename"]
        warn = cnt > 1 and min_sim < 0.90
        badge_cls = "badge-dup" if cnt > 1 else "badge-single"
        sim_cls = "sim-warn" if warn else "sim-ok"

        member_html = "".join(
            f'<a class="mem" href="crops/{html.escape(m["filename"])}" target="_blank" '
            f'title="{html.escape(m["filename"])} (相似度 {m["similarity"]:.3f})">'
            f'<img loading="lazy" src="crops/{html.escape(m["filename"])}" alt="{html.escape(m["filename"])}">'
            f'<span>{m["similarity"]:.2f}</span></a>'
            for m in cl["members"]
        )

        cards.append(
            f'<section class="card" data-photo="{html.escape(photo.lower())}" '
            f'data-count="{cnt}" data-minsim="{min_sim:.4f}">'
            f'<header>'
            f'<div class="title"><strong>{html.escape(cid)}</strong> · {html.escape(photo)}</div>'
            f'<div class="badges">'
            f'<span class="badge {badge_cls}">×{cnt} 件</span>'
            f'<span class="badge {sim_cls}">最低相似 {min_sim:.3f}</span>'
            f'</div></header>'
            f'<div class="body">'
            f'<a class="rep" href="crops/{html.escape(rep_file)}" target="_blank" title="代表图: {html.escape(rep_file)}">'
            f'<img loading="lazy" src="crops/{html.escape(rep_file)}" alt="{html.escape(rep_file)}">'
            f'<span>代表图</span></a>'
            f'<div class="members">{member_html}</div>'
            f'</div></section>'
        )

    pct = manifest["reduction_ratio"] * 100.0
    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>去重质检画廊 - {html.escape(out_dir.name)}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: #111418; color: #e6edf3; }}
  .topbar {{ position: sticky; top: 0; z-index: 10; background: #161b22; border-bottom: 1px solid #30363d; padding: 12px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }}
  .topbar h1 {{ margin: 0; font-size: 18px; }}
  .stats {{ color: #8b949e; font-size: 13px; }}
  .topbar input, .topbar select {{ background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 6px 10px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(520px, 1fr)); gap: 16px; padding: 18px; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; overflow: hidden; }}
  .card header {{ padding: 10px 14px; display: flex; justify-content: space-between; align-items: center; gap: 8px; border-bottom: 1px solid #21262d; }}
  .title {{ font-size: 13px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .badges {{ display: flex; gap: 6px; flex-shrink: 0; }}
  .badge {{ font-size: 12px; padding: 2px 8px; border-radius: 99px; font-weight: 600; }}
  .badge-dup {{ background: #23863633; color: #3fb950; border: 1px solid #23863688; }}
  .badge-single {{ background: #30363d; color: #8b949e; }}
  .sim-ok {{ background: #1f6feb22; color: #58a6ff; border: 1px solid #1f6feb55; }}
  .sim-warn {{ background: #d2992233; color: #e3b341; border: 1px solid #d2992288; }}
  .body {{ display: flex; gap: 12px; padding: 12px; align-items: flex-start; }}
  .rep {{ position: relative; flex: 0 0 132px; height: 132px; background: #0d1117; border: 2px solid #58a6ff; border-radius: 8px; overflow: hidden; display: block; }}
  .rep img {{ width: 100%; height: 100%; object-fit: contain; }}
  .rep span {{ position: absolute; left: 4px; top: 4px; background: #1f6feb; color: #fff; font-size: 11px; padding: 1px 6px; border-radius: 4px; }}
  .members {{ flex: 1; display: grid; grid-template-columns: repeat(auto-fill, minmax(76px, 1fr)); gap: 6px; }}
  .mem {{ position: relative; height: 76px; background: #0d1117; border: 1px solid #30363d; border-radius: 6px; overflow: hidden; display: block; }}
  .mem img {{ width: 100%; height: 100%; object-fit: contain; }}
  .mem span {{ position: absolute; right: 3px; bottom: 3px; background: rgba(0,0,0,.75); color: #fff; font-size: 10px; padding: 1px 4px; border-radius: 3px; }}
</style>
</head>
<body>
  <div class="topbar">
    <h1>去重质检画廊 ({html.escape(manifest["scope"])} · {html.escape(manifest["backend"])})</h1>
    <span class="stats">
      原图 {manifest["total_photos"]} 张 · 切图 {manifest["total_crops"]} 件 → 唯一款 <strong>{manifest["unique_clusters"]}</strong> 款（复数簇 {manifest["duplicate_clusters"]} 个 · 压缩 {pct:.1f}% · 阈值 {manifest["threshold"]}）
    </span>
    <input id="q" type="search" placeholder="按原图名搜索...">
    <select id="filter">
      <option value="dup">仅看复数簇 (×2 及以上)</option>
      <option value="all">显示全部簇</option>
      <option value="single">仅看单件 (×1)</option>
    </select>
    <select id="sort">
      <option value="sim_asc">按最低相似度升序（最快查误合）</option>
      <option value="count_desc">按复数件数从多到少</option>
      <option value="photo">按原图名顺序</option>
    </select>
  </div>
  <main class="grid" id="grid">
    {"".join(cards)}
  </main>
<script>
  const grid = document.getElementById('grid');
  const cards = Array.from(grid.children);
  function refresh() {{
    const kw = document.getElementById('q').value.trim().toLowerCase();
    const flt = document.getElementById('filter').value;
    const srt = document.getElementById('sort').value;
    cards.forEach(c => {{
      const cnt = Number(c.dataset.count);
      const okFilter = flt === 'all' || (flt === 'dup' && cnt > 1) || (flt === 'single' && cnt === 1);
      const okKw = !kw || c.dataset.photo.includes(kw);
      c.style.display = (okFilter && okKw) ? '' : 'none';
    }});
    const sorted = [...cards].sort((a, b) => {{
      if (srt === 'sim_asc') return Number(a.dataset.minsim) - Number(b.dataset.minsim);
      if (srt === 'count_desc') return Number(b.dataset.count) - Number(a.dataset.count);
      return a.dataset.photo.localeCompare(b.dataset.photo);
    }});
    sorted.forEach(c => grid.appendChild(c));
  }}
  document.getElementById('q').addEventListener('input', refresh);
  document.getElementById('filter').addEventListener('change', refresh);
  document.getElementById('sort').addEventListener('change', refresh);
  refresh();
</script>
</body>
</html>
"""
    index_path = out_dir / "index.html"
    index_path.write_text(page, encoding="utf-8")
    return index_path
