"""商品条形码（JAN / EAN-13）识别模块，针对反光谷子包装做了多预处理重试。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def scan_jan_code(image_path: str | Path) -> str | None:
    """从单张图片中扫描 JAN/EAN-13 条形码，未识别到返回 None。"""
    path = Path(image_path)
    if not path.exists():
        return None

    try:
        from pyzbar.pyzbar import decode as zbar_decode
    except Exception:
        return None

    # 先用原图尝试，再尝试灰度 + CLAHE 增强 + Otsu 二值化（应对谷子塑料袋反光）
    with Image.open(path) as pil_img:
        rgb = pil_img.convert("RGB")
        code = _decode_best(zbar_decode(rgb))
        if code:
            return code

        arr = np.array(rgb)

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    _, thresh = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    for variant in (gray, clahe, thresh):
        code = _decode_best(zbar_decode(variant))
        if code:
            return code
    return None


def _decode_best(decoded_objects) -> str | None:
    """优先返回 13 位或 8 位数字 JAN/EAN 码，否则返回首个非空码。"""
    fallback: str | None = None
    for obj in decoded_objects:
        raw = obj.data.decode("utf-8", errors="ignore").strip()
        if not raw:
            continue
        if raw.isdigit() and len(raw) in (8, 13):
            return raw
        if fallback is None:
            fallback = raw
    return fallback
