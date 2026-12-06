"""图像预处理与压缩模块：EXIF 方向矫正 + 长边缩放 + JPEG 压缩，大幅降低识图显存与 Token 消耗。"""
from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image, ImageOps


def compress_image_to_bytes(
    image_path: str | Path,
    max_side: int = 1024,
    quality: int = 82,
) -> tuple[bytes, tuple[int, int], tuple[int, int]]:
    """读取本地图片，矫正 EXIF 方向并缩放压缩为 JPEG 字节流。

    返回: (jpeg_bytes, orig_size, new_size)
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"图片不存在: {path}")

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        orig_size = img.size
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        elif img.mode == "L":
            img = img.convert("RGB")

        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        else:
            new_size = (w, h)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), orig_size, new_size


def compress_image_to_base64(
    image_path: str | Path,
    max_side: int = 1024,
    quality: int = 82,
) -> str:
    """将图片压缩后转为 base64 字符串（供 Ollama / 视觉模型直接读取）。"""
    raw, _, _ = compress_image_to_bytes(image_path, max_side=max_side, quality=quality)
    return base64.b64encode(raw).decode("ascii")
