"""多谷合照自动切分为单品图（基于 OpenCV 轮廓检测）。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def crop_goods_photo(
    image_path: str | Path,
    output_dir: str | Path,
    min_area_ratio: float = 0.015,
    max_area_ratio: float = 0.85,
    padding_px: int = 16,
    max_items: int = 20,
) -> list[Path]:
    """将一张包含多个谷子的合照自动切分为多张单品图并保存到 output_dir。

    如果图片中仅检测到 0 或 1 个主体（本身就是单品图），则直接返回原图路径列表。
    """
    src = Path(image_path)
    if not src.exists():
        raise FileNotFoundError(f"图片不存在: {src}")

    # 使用 imdecode 兼容 Windows 中文路径
    data = np.fromfile(str(src), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图片: {src}")

    h, w = img.shape[:2]
    total_area = float(h * w)
    boxes = detect_item_boxes(
        img,
        min_area=total_area * min_area_ratio,
        max_area=total_area * max_area_ratio,
    )

    if len(boxes) <= 1:
        return [src]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = src.stem
    saved: list[Path] = []

    for idx, (x, y, bw, bh) in enumerate(boxes[:max_items], start=1):
        x1 = max(0, x - padding_px)
        y1 = max(0, y - padding_px)
        x2 = min(w, x + bw + padding_px)
        y2 = min(h, y + bh + padding_px)
        crop = img[y1:y2, x1:x2]
        out_path = out_dir / f"{stem}_crop_{idx:02d}.jpg"
        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if ok:
            buf.tofile(str(out_path))
            saved.append(out_path)

    return saved or [src]


def detect_item_boxes(
    img: np.ndarray,
    min_area: float,
    max_area: float,
) -> list[tuple[int, int, int, int]]:
    """检测图片中独立物体的外接矩形 (x, y, w, h)，按从上到下、从左到右排序。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blurred, 30, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if min_area <= area <= max_area:
            raw_boxes.append((x, y, bw, bh))

    merged = _suppress_nested_boxes(raw_boxes)
    # 按行（粗略 y 桶）再按 x 排序，符合人眼浏览顺序
    merged.sort(key=lambda b: (b[1] // 80, b[0]))
    return merged


def _suppress_nested_boxes(
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """去掉被更大框完全包含的小框，避免单个谷子被重复切出内部图案。"""
    ordered = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for x, y, w, h in ordered:
        x2, y2 = x + w, y + h
        nested = False
        for kx, ky, kw, kh in kept:
            if x >= kx - 5 and y >= ky - 5 and x2 <= kx + kw + 5 and y2 <= ky + kh + 5:
                nested = True
                break
        if not nested:
            kept.append((x, y, w, h))
    return kept
