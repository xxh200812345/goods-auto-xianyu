"""多谷合照高精度切图管线（EXIF 矫正 + 可插拔检测后端 + 重叠切片 + 智能去重 + 质检预览）。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.identifier.detectors import DetectedBox, GoodsDetector, create_detector


@dataclass
class CropResult:
    """单张照片切图结果（包含检测框、输出路径与可选质检图）。"""

    source_path: Path
    backend_name: str
    image_size: tuple[int, int]
    boxes: list[DetectedBox]
    crop_paths: list[Path]
    debug_path: Path | None = None


def load_oriented_rgb(image_path: str | Path) -> Image.Image:
    """读取图片并自动执行 EXIF 方向矫正，返回 RGB PIL Image。"""
    src = Path(image_path)
    if not src.exists():
        raise FileNotFoundError(f"图片不存在: {src}")
    with Image.open(src) as img:
        oriented = ImageOps.exif_transpose(img)
        return oriented.convert("RGB")


def crop_goods_photo_detailed(
    image_path: str | Path,
    output_dir: str | Path,
    *,
    detector: GoodsDetector | None = None,
    backend: str | None = None,
    detector_kwargs: dict[str, Any] | None = None,
    min_area_ratio: float = 0.0025,
    max_area_ratio: float = 0.85,
    padding_ratio: float = 0.04,
    padding_px: int = 12,
    max_items: int = 60,
    enable_tiling: bool = True,
    tile_grid: tuple[int, int] = (2, 2),
    tile_overlap: float = 0.22,
    iou_threshold: float = 0.45,
    save_debug: bool = False,
    debug_dir: str | Path | None = None,
    force_crop_single: bool = False,
) -> CropResult:
    """将多谷合照切分为单品图，并可选输出带编号框的质检预览图。"""
    src = Path(image_path)
    img = load_oriented_rgb(src)
    w, h = img.size

    det = detector or create_detector(backend, **(detector_kwargs or {}))
    boxes = detect_goods_boxes(
        img,
        det,
        min_area_ratio=min_area_ratio,
        max_area_ratio=max_area_ratio,
        enable_tiling=enable_tiling and getattr(det, "supports_tiling", False),
        tile_grid=tile_grid,
        tile_overlap=tile_overlap,
        iou_threshold=iou_threshold,
        max_items=max_items,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 始终输出轻量坐标 JSON（*_boxes.json），供 HTML/SVG 前端无损叠层，不修改原图本身
    _save_boxes_json(img.size, boxes, out_dir / f"{src.stem}_boxes.json", backend_name=det.name)

    debug_path: Path | None = None
    if save_debug or debug_dir is not None:
        dbg_root = Path(debug_dir) if debug_dir is not None else out_dir
        dbg_root.mkdir(parents=True, exist_ok=True)
        debug_path = dbg_root / f"{src.stem}_debug.jpg"
        save_debug_overlay(img, boxes, debug_path, backend_name=det.name)
        if dbg_root != out_dir:
            _save_boxes_json(img.size, boxes, dbg_root / f"{src.stem}_boxes.json", backend_name=det.name)

    if len(boxes) <= 1 and not force_crop_single:
        return CropResult(
            source_path=src,
            backend_name=det.name,
            image_size=(w, h),
            boxes=boxes,
            crop_paths=[src],
            debug_path=debug_path,
        )

    stem = src.stem
    saved: list[Path] = []
    for idx, box in enumerate(boxes[:max_items], start=1):
        pad_x = max(padding_px, int(round(box.width * padding_ratio)))
        pad_y = max(padding_px, int(round(box.height * padding_ratio)))
        x1 = max(0, box.x1 - pad_x)
        y1 = max(0, box.y1 - pad_y)
        x2 = min(w, box.x2 + pad_x)
        y2 = min(h, box.y2 + pad_y)
        crop = img.crop((x1, y1, x2, y2))
        out_path = out_dir / f"{stem}_crop_{idx:02d}.jpg"
        crop.save(out_path, format="JPEG", quality=92, optimize=True)
        saved.append(out_path)

    return CropResult(
        source_path=src,
        backend_name=det.name,
        image_size=(w, h),
        boxes=boxes,
        crop_paths=saved or [src],
        debug_path=debug_path,
    )


def crop_goods_photo(
    image_path: str | Path,
    output_dir: str | Path,
    min_area_ratio: float = 0.0025,
    max_area_ratio: float = 0.85,
    padding_px: int = 12,
    max_items: int = 60,
    *,
    backend: str | None = None,
    detector: GoodsDetector | None = None,
    enable_tiling: bool = True,
    save_debug: bool = False,
    debug_dir: str | Path | None = None,
) -> list[Path]:
    """向后兼容的切图入口：返回切分后的单品图路径列表（单品图则直接返回原图路径）。"""
    result = crop_goods_photo_detailed(
        image_path,
        output_dir,
        detector=detector,
        backend=backend,
        min_area_ratio=min_area_ratio,
        max_area_ratio=max_area_ratio,
        padding_px=padding_px,
        max_items=max_items,
        enable_tiling=enable_tiling,
        save_debug=save_debug,
        debug_dir=debug_dir,
    )
    return result.crop_paths


def detect_goods_boxes(
    image: Image.Image,
    detector: GoodsDetector,
    *,
    min_area_ratio: float = 0.0025,
    max_area_ratio: float = 0.85,
    min_side_px: int = 32,
    max_aspect_ratio: float = 5.5,
    enable_tiling: bool = True,
    tile_grid: tuple[int, int] = (2, 2),
    tile_overlap: float = 0.24,
    iou_threshold: float = 0.45,
    max_items: int = 60,
) -> list[DetectedBox]:
    """执行整图 + 自适应重叠切片检测，并做过滤、NMS、容器框消除与按行排序。"""
    w, h = image.size
    total_area = float(w * h)
    min_area = total_area * min_area_ratio
    max_area = total_area * max_area_ratio

    full_boxes: list[DetectedBox] = list(detector.detect(image))
    raw_boxes: list[DetectedBox] = list(full_boxes)

    # 仅在密集合照（整图已检出 >= 8 件，或整图存在小目标）时追加重叠切片补漏，
    # 避免对 2~6 件大单品图做切片反而引入半截伪框。
    valid_full = [
        b
        for b in full_boxes
        if _is_valid_box(
            b,
            min_area=min_area,
            max_area=max_area,
            min_side_px=min_side_px,
            max_aspect_ratio=max_aspect_ratio,
        )
    ]
    has_small_targets = any(b.area < total_area * 0.04 for b in valid_full)
    if enable_tiling and tile_grid[0] * tile_grid[1] > 1 and (len(valid_full) >= 8 or has_small_targets or len(valid_full) == 0):
        raw_boxes.extend(
            _detect_tiled(
                image,
                detector,
                grid=tile_grid,
                overlap=tile_overlap,
            )
        )

    filtered = [
        b
        for b in raw_boxes
        if _is_valid_box(
            b,
            min_area=min_area,
            max_area=max_area,
            min_side_px=min_side_px,
            max_aspect_ratio=max_aspect_ratio,
        )
    ]

    deduped = _nms_boxes(filtered, iou_threshold=iou_threshold)
    resolved = _resolve_nested_boxes(deduped)
    ordered = _sort_boxes_reading_order(resolved)
    return ordered[:max_items]


def detect_item_boxes(
    img: np.ndarray,
    min_area: float,
    max_area: float,
    *,
    backend: str = "opencv",
) -> list[tuple[int, int, int, int]]:
    """兼容旧版签名的检测入口，返回 (x, y, w, h) 列表。"""
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    h, w = img.shape[:2]
    total_area = float(max(1, h * w))
    det = create_detector(backend)
    boxes = detect_goods_boxes(
        pil_img,
        det,
        min_area_ratio=min_area / total_area,
        max_area_ratio=max_area / total_area,
        enable_tiling=False,
    )
    return [b.to_xywh() for b in boxes]


def _detect_tiled(
    image: Image.Image,
    detector: GoodsDetector,
    *,
    grid: tuple[int, int] = (2, 2),
    overlap: float = 0.22,
) -> list[DetectedBox]:
    """将高分辨率大合照按带重叠的网格切片检测，避免小尺寸吧唧漏检。"""
    w, h = image.size
    cols, rows = grid
    tile_w = int(round(w / (cols - (cols - 1) * overlap)))
    tile_h = int(round(h / (rows - (rows - 1) * overlap)))
    step_x = int(round(tile_w * (1.0 - overlap))) if cols > 1 else w
    step_y = int(round(tile_h * (1.0 - overlap))) if rows > 1 else h

    collected: list[DetectedBox] = []
    margin = 10

    for r in range(rows):
        ty1 = min(r * step_y, max(0, h - tile_h)) if r < rows - 1 else max(0, h - tile_h)
        ty2 = min(h, ty1 + tile_h)
        for c in range(cols):
            tx1 = min(c * step_x, max(0, w - tile_w)) if c < cols - 1 else max(0, w - tile_w)
            tx2 = min(w, tx1 + tile_w)
            tile = image.crop((tx1, ty1, tx2, ty2))
            tile_boxes = detector.detect(tile)
            tw, th = tile.size
            for b in tile_boxes:
                # 紧贴切片内侧裁剪线（而非原图边界）的框大概率是被切片截断的半个物体，
                # 完整目标会由整图推理或相邻重叠切片检出，因此直接丢弃截断残影。
                touches_internal_edge = (
                    (tx1 > 0 and b.x1 <= margin)
                    or (tx2 < w and b.x2 >= tw - margin)
                    or (ty1 > 0 and b.y1 <= margin)
                    or (ty2 < h and b.y2 >= th - margin)
                )
                if touches_internal_edge:
                    continue
                collected.append(
                    DetectedBox(
                        x1=tx1 + b.x1,
                        y1=ty1 + b.y1,
                        x2=tx1 + b.x2,
                        y2=ty1 + b.y2,
                        score=b.score,
                        label=b.label,
                    )
                )
    return collected


def _is_valid_box(
    box: DetectedBox,
    *,
    min_area: float,
    max_area: float,
    min_side_px: int,
    max_aspect_ratio: float,
) -> bool:
    if box.width < min_side_px or box.height < min_side_px:
        return False
    area = float(box.area)
    if not (min_area <= area <= max_area):
        return False
    aspect = max(box.width / float(box.height), box.height / float(box.width))
    if aspect > max_aspect_ratio:
        return False
    return True


def _box_iou(a: DetectedBox, b: DetectedBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return inter / float(union) if union > 0 else 0.0


def _containment_ratio(inner: DetectedBox, outer: DetectedBox) -> float:
    """计算 inner 有多少面积落在 outer 内部（0~1）。"""
    if inner.area <= 0:
        return 0.0
    ix1 = max(inner.x1, outer.x1)
    iy1 = max(inner.y1, outer.y1)
    ix2 = min(inner.x2, outer.x2)
    iy2 = min(inner.y2, outer.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    return inter / float(inner.area)


def _nms_boxes(boxes: list[DetectedBox], iou_threshold: float = 0.45) -> list[DetectedBox]:
    """按置信度降序做标准 IoU NMS（同分时优先保留面积更完整的框）。"""
    ordered = sorted(boxes, key=lambda b: (b.score, b.area), reverse=True)
    kept: list[DetectedBox] = []
    for cand in ordered:
        if any(_box_iou(cand, k) >= iou_threshold for k in kept):
            continue
        kept.append(cand)
    return kept


def _resolve_nested_boxes(
    boxes: list[DetectedBox],
    containment_threshold: float = 0.78,
) -> list[DetectedBox]:
    """智能处理大框包小框：

    - 若大框内部包含 >= 2 个子框（如一整排吧唧被误合并成一个大框，或手绘红框套住多件谷子），
      剔除大框，保留独立子框；
    - 若大框仅包含 1 个子框（如完整立牌/OPP 袋包住内部角色局部），
      保留更完整的大框，剔除内部碎片框。
    """
    if len(boxes) <= 1:
        return list(boxes)

    # 第一步：先按面积从大到小，找出“套住 >= 2 个子框的容器大框”并剔除
    by_area_desc = sorted(boxes, key=lambda b: b.area, reverse=True)
    drop_indices: set[int] = set()
    for i, outer in enumerate(by_area_desc):
        children = [
            j
            for j, inner in enumerate(by_area_desc)
            if j != i
            and j not in drop_indices
            and inner.area < outer.area * 0.85
            and _containment_ratio(inner, outer) >= containment_threshold
        ]
        # 检查这些子框之间是否有至少 2 个是相对独立的（不是重叠的同一个物体）
        independent_children: list[DetectedBox] = []
        for j in children:
            cand = by_area_desc[j]
            if all(_box_iou(cand, c) < 0.35 for c in independent_children):
                independent_children.append(cand)
        if len(independent_children) >= 2:
            drop_indices.add(i)

    remaining = [b for idx, b in enumerate(by_area_desc) if idx not in drop_indices]

    # 第二步：对于剩下的单个包含关系（大框只包住 1 个内部小碎片），保留更完整的大框
    kept: list[DetectedBox] = []
    for cand in remaining:
        is_inner_fragment = any(
            cand.area < k.area * 0.92 and _containment_ratio(cand, k) >= containment_threshold
            for k in kept
        )
        if not is_inner_fragment:
            kept.append(cand)
    return kept


def _sort_boxes_reading_order(boxes: list[DetectedBox]) -> list[DetectedBox]:
    """基于框的中位数高度做自适应行聚类，再按从上到下、从左到右排序。"""
    if len(boxes) <= 1:
        return list(boxes)
    row_tol = max(24.0, median(b.height for b in boxes) * 0.55)
    by_y = sorted(boxes, key=lambda b: (b.y1 + b.y2) * 0.5)
    rows: list[list[DetectedBox]] = []
    row_centers: list[float] = []

    for box in by_y:
        cy = (box.y1 + box.y2) * 0.5
        if not rows or abs(cy - row_centers[-1]) > row_tol:
            rows.append([box])
            row_centers.append(cy)
        else:
            rows[-1].append(box)
            # 更新当前行平均中心 y
            row_centers[-1] = sum((b.y1 + b.y2) * 0.5 for b in rows[-1]) / len(rows[-1])

    ordered: list[DetectedBox] = []
    for row in rows:
        row.sort(key=lambda b: b.x1)
        ordered.extend(row)
    return ordered


def _save_boxes_json(
    image_size: tuple[int, int],
    boxes: list[DetectedBox],
    output_path: str | Path,
    *,
    backend_name: str = "",
) -> Path:
    import json

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "width": int(image_size[0]),
        "height": int(image_size[1]),
        "backend": backend_name,
        "boxes": [
            {
                "index": idx,
                "x1": int(b.x1),
                "y1": int(b.y1),
                "x2": int(b.x2),
                "y2": int(b.y2),
                "score": round(float(b.score), 4),
                "label": b.label,
            }
            for idx, b in enumerate(boxes, start=1)
        ],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def save_debug_overlay(
    image: Image.Image,
    boxes: list[DetectedBox],
    output_path: str | Path,
    *,
    backend_name: str = "",
) -> Path:
    """在原图上方扩展独立标题栏，再绘制高对比检测框与编号，确保任何文字绝不遮挡图片内容。"""
    w, h = image.size
    line_w = max(6, int(round(min(w, h) / 180)))
    font_size = max(44, int(round(min(w, h) / 19)))
    header_font_size = max(28, int(round(font_size * 0.72)))
    header_h = max(68, int(round(header_font_size * 1.9)))

    canvas = Image.new("RGB", (w, h + header_h), (15, 23, 42))
    canvas.paste(image, (0, header_h))
    draw = ImageDraw.Draw(canvas)

    def _load_font(sz: int) -> Any:
        for fname in ("arialbd.ttf", "msyhbd.ttc", "arial.ttf"):
            try:
                return ImageFont.truetype(fname, sz)
            except Exception:
                continue
        return ImageFont.load_default()

    font = _load_font(font_size)
    header_font = _load_font(header_font_size)

    # 独立顶部信息栏（完全位于原图之外，绝不遮挡 #01 等顶部编号）
    header = f"backend={backend_name}  |  items={len(boxes)}"
    hb = draw.textbbox((0, 0), header, font=header_font)
    hh = hb[3] - hb[1]
    draw.text((20, max(6, (header_h - hh) // 2 - hb[1])), header, fill=(226, 232, 240), font=header_font)

    # 统一高对比专业配色：双层描边框（白外框 + 亮青内框）+ 纯黑底亮黄粗体编号
    box_outer = (255, 255, 255)
    box_inner = (0, 229, 255)
    tag_bg = (15, 23, 42)
    tag_fg = (255, 230, 0)

    for idx, box in enumerate(boxes, start=1):
        y1 = box.y1 + header_h
        y2 = box.y2 + header_h
        draw.rectangle(
            [box.x1 - 2, y1 - 2, box.x2 + 2, y2 + 2],
            outline=box_outer,
            width=line_w + 4,
        )
        draw.rectangle([box.x1, y1, box.x2, y2], outline=box_inner, width=line_w)

        tag = f"#{idx:02d}"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad_x, pad_y = 14, 10
        bw, bh = tw + pad_x * 2, th + pad_y * 2
        tx = min(max(4, box.x1), max(4, w - bw - 4))
        ty = y1 - bh - 4 if y1 - bh - 4 >= header_h + 4 else min(y1 + 6, max(header_h + 4, h + header_h - bh - 4))
        draw.rounded_rectangle(
            [tx, ty, tx + bw, ty + bh],
            radius=10,
            fill=tag_bg,
            outline=tag_fg,
            width=max(3, line_w // 2),
        )
        draw.text((tx + pad_x - tb[0], ty + pad_y - tb[1]), tag, fill=tag_fg, font=font)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 质检图长边限制在 1800px，兼顾清晰度和打开速度
    cw, ch = canvas.size
    longest = max(cw, ch)
    if longest > 1800:
        scale = 1800.0 / longest
        canvas = canvas.resize(
            (int(round(cw * scale)), int(round(ch * scale))),
            Image.Resampling.LANCZOS,
        )
    canvas.save(out, format="JPEG", quality=88, optimize=True)
    return out


def generate_debug_gallery(output_dir: str | Path) -> Path:
    """扫描输出目录下的 *_debug.jpg 与 *_crop_*.jpg，生成离线可浏览的 HTML 质检画廊。"""
    import html

    out_dir = Path(output_dir)
    debug_files = sorted(out_dir.glob("*_debug.jpg"))
    cards_html: list[str] = []
    total_crops = 0

    for dbg in debug_files:
        stem = dbg.name[: -len("_debug.jpg")]
        crops = sorted(out_dir.glob(f"{stem}_crop_*.jpg"))
        total_crops += len(crops)
        crop_thumbs = "".join(
            f'<a class="thumb" href="{html.escape(c.name)}" target="_blank" title="{html.escape(c.name)}">'
            f'<img loading="lazy" src="{html.escape(c.name)}" alt="{html.escape(c.name)}">'
            f'<span>#{i:02d}</span></a>'
            for i, c in enumerate(crops, start=1)
        )
        badge_cls = "badge-warn" if len(crops) == 0 else "badge-ok"
        cards_html.append(
            f'<section class="card" data-name="{html.escape(stem.lower())}" data-count="{len(crops)}">'
            f'<header><h2>{html.escape(stem)}</h2>'
            f'<span class="badge {badge_cls}">切出 {len(crops)} 件</span></header>'
            f'<a class="debug-wrap" href="{html.escape(dbg.name)}" target="_blank">'
            f'<img loading="lazy" src="{html.escape(dbg.name)}" alt="{html.escape(dbg.name)}"></a>'
            f'<details><summary>展开查看 {len(crops)} 张单品切图</summary>'
            f'<div class="thumbs">{crop_thumbs or "<p class=empty>单品图（未切分）</p>"}</div>'
            f'</details></section>'
        )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>切图质检画廊 - {html.escape(out_dir.name)}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: #111418; color: #e6edf3; }}
  .topbar {{ position: sticky; top: 0; z-index: 10; background: #161b22; border-bottom: 1px solid #30363d; padding: 12px 20px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }}
  .topbar h1 {{ margin: 0; font-size: 18px; }}
  .stats {{ color: #8b949e; font-size: 14px; }}
  .topbar input, .topbar select {{ background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 6px 10px; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap: 18px; padding: 20px; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }}
  .card header {{ padding: 10px 14px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #21262d; }}
  .card h2 {{ margin: 0; font-size: 15px; font-weight: 600; }}
  .badge {{ font-size: 12px; padding: 3px 8px; border-radius: 99px; font-weight: 600; }}
  .badge-ok {{ background: #1f6feb33; color: #58a6ff; border: 1px solid #1f6feb66; }}
  .badge-warn {{ background: #d2992233; color: #e3b341; border: 1px solid #d2992266; }}
  .debug-wrap {{ display: block; background: #0d1117; text-align: center; }}
  .debug-wrap img {{ width: 100%; max-height: 520px; object-fit: contain; display: block; }}
  details {{ border-top: 1px solid #21262d; padding: 8px 12px; }}
  summary {{ cursor: pointer; color: #8b949e; font-size: 13px; user-select: none; }}
  summary:hover {{ color: #e6edf3; }}
  .thumbs {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(92px, 1fr)); gap: 8px; margin-top: 10px; }}
  .thumb {{ position: relative; display: block; background: #0d1117; border: 1px solid #30363d; border-radius: 6px; overflow: hidden; aspect-ratio: 1; }}
  .thumb img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
  .thumb span {{ position: absolute; left: 4px; top: 4px; background: rgba(0,0,0,.72); color: #fff; font-size: 11px; padding: 1px 5px; border-radius: 4px; }}
  .empty {{ color: #8b949e; font-size: 13px; margin: 6px 0; }}
</style>
</head>
<body>
  <div class="topbar">
    <h1>切图质检画廊 ({html.escape(out_dir.name)})</h1>
    <span class="stats">原图 {len(debug_files)} 张 · 单品切图 {total_crops} 张（点击任意图片可新标签看原尺寸）</span>
    <input id="q" type="search" placeholder="按文件名搜索...">
    <select id="sort">
      <option value="name">按文件名排序</option>
      <option value="desc">按切出件数从多到少</option>
      <option value="asc">按切出件数从少到多</option>
    </select>
  </div>
  <main class="grid" id="grid">
    {"".join(cards_html)}
  </main>
<script>
  const grid = document.getElementById('grid');
  const cards = Array.from(grid.children);
  document.getElementById('q').addEventListener('input', e => {{
    const kw = e.target.value.trim().toLowerCase();
    cards.forEach(c => c.style.display = c.dataset.name.includes(kw) ? '' : 'none');
  }});
  document.getElementById('sort').addEventListener('change', e => {{
    const mode = e.target.value;
    const sorted = [...cards].sort((a, b) => {{
      if (mode === 'desc') return Number(b.dataset.count) - Number(a.dataset.count);
      if (mode === 'asc') return Number(a.dataset.count) - Number(b.dataset.count);
      return a.dataset.name.localeCompare(b.dataset.name);
    }});
    sorted.forEach(c => grid.appendChild(c));
  }});
</script>
</body>
</html>
"""
    index_path = out_dir / "index.html"
    index_path.write_text(page, encoding="utf-8")
    return index_path
