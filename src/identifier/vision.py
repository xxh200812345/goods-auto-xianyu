"""本地视觉模型识图模块（默认走本机 RTX 4090 Ollama qwen2.5vl:7b，零云端 Token）。"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

from src.identifier.preprocess import compress_image_to_base64

DEFAULT_OLLAMA_BASE = "http://localhost:11434"
DEFAULT_VISION_MODEL = "qwen2.5vl:7b"

VISION_PROMPT = """你是二次元谷子（动画/游戏/VTuber周边）图像识别助手。请仔细读取图片里的文字、角色外观、包装和商品形态，只输出一个合法 JSON 对象，字段说明如下：
- is_group_photo: 布尔值，图中是否包含多件不同周边
- item_count: 整数，图中可见周边件数
- ip_name_cn: 字符串，作品/企划中文名，不确定填空字符串 ""
- ip_name_jp: 字符串，作品/企划日文名，不确定填空字符串 ""
- character_name: 字符串，角色名，不确定填空字符串 ""
- category: 字符串，单个品类（从 吧唧/立牌/色纸/挂件/手办/玩偶/卡片/文件夹/海报/盲盒/其他 中选一个）
- condition: 字符串，成色与包装（如：带原袋全新未拆 / 仅拆检 / 拆摆无袋 / 有包装盒）
- ocr_text: 字符串，原样抄录图上清晰可见的日文/英文/中文文字、Logo、系列名、编号（不超过100字）
- visual_desc: 字符串，简短描述角色发色/服饰/画风或物品外观（不超过40字）
- search_keyword_jp: 字符串，最适合去日本煤炉/骏河屋搜的简短日文关键词（不含标点）
- title_cn: 字符串，闲鱼中文标题（30字以内）
- confidence: 字符串，仅限 "high" / "medium" / "low"
- notes: 字符串，简短补充（不超过40字）

严格按以下 JSON 键输出，不要复制上面的字段说明文字，未知字段一律填 ""：
{"is_group_photo": false, "item_count": 1, "ip_name_cn": "", "ip_name_jp": "", "character_name": "", "category": "", "condition": "", "ocr_text": "", "visual_desc": "", "search_keyword_jp": "", "title_cn": "", "confidence": "medium", "notes": ""}
"""


class OllamaVisionIdentifier:
    """调用本地 Ollama 视觉模型识图，自动压缩图片以节省显存和耗时。"""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        max_side: int = 1024,
        jpeg_quality: int = 82,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE).rstrip("/")
        self.model = (model or os.getenv("LOCAL_VISION_MODEL") or DEFAULT_VISION_MODEL).strip()
        self.max_side = max_side
        self.jpeg_quality = jpeg_quality
        self._timeout = timeout
        self._client = client

    def is_available(self) -> bool:
        own = self._client is None
        http = self._client or httpx.Client(timeout=3.0)
        try:
            resp = http.get(f"{self.base_url}/api/version")
            return resp.status_code == 200
        except Exception:
            return False
        finally:
            if own:
                http.close()

    def analyze_image(self, image_path: str | Path) -> dict[str, Any]:
        b64 = compress_image_to_base64(
            image_path,
            max_side=self.max_side,
            quality=self.jpeg_quality,
        )
        payload = {
            "model": self.model,
            "prompt": VISION_PROMPT,
            "images": [b64],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1, "num_predict": 384},
        }
        own = self._client is None
        http = self._client or httpx.Client(timeout=self._timeout)
        try:
            resp = http.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            raw_text = str(data.get("response") or "").strip()
            parsed = _parse_json_lenient(raw_text)
            return _normalize_vision_output(parsed)
        finally:
            if own:
                http.close()


def _parse_json_lenient(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {"notes": text[:200], "confidence": "low"}
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return {"notes": text[:200], "confidence": "low"}


def _normalize_vision_output(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "is_group_photo": bool(data.get("is_group_photo", False)),
        "item_count": int(data.get("item_count") or 1),
        "ip_name_cn": str(data.get("ip_name_cn") or "").strip(),
        "ip_name_jp": str(data.get("ip_name_jp") or "").strip(),
        "character_name": str(data.get("character_name") or "").strip(),
        "category": str(data.get("category") or "").strip(),
        "condition": str(data.get("condition") or "仅拆检无明显瑕").strip(),
        "ocr_text": str(data.get("ocr_text") or "").strip(),
        "visual_desc": str(data.get("visual_desc") or "").strip(),
        "search_keyword_jp": str(data.get("search_keyword_jp") or "").strip(),
        "title_cn": str(data.get("title_cn") or "").strip()[:30],
        "confidence": str(data.get("confidence") or "medium").strip().lower(),
        "notes": str(data.get("notes") or "").strip(),
    }
