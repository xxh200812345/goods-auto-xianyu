"""视觉模型识图模块：支持本地 Ollama（RTX 4090 零费用）与云端 OpenAI 兼容多模态 API（无显卡轻装版）。"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import httpx

from src.identifier.preprocess import compress_image_to_base64

logger = logging.getLogger("goods.vision")

DEFAULT_OLLAMA_BASE = "http://localhost:11434"
DEFAULT_VISION_MODEL = "qwen2.5vl:7b"
DEFAULT_OPENAI_VISION_BASE = "https://api.openai.com/v1"
DEFAULT_OPENAI_VISION_MODEL = "gpt-4o-mini"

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


class OpenAIVisionIdentifier:
    """云端 OpenAI 兼容多模态 Vision API 适配器（支持 GPT-4o-mini / Qwen-VL / Gemini / 硅基流动等，无独显可用）。"""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_side: int = 1024,
        jpeg_quality: int = 82,
        timeout: float = 90.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv("VISION_API_BASE")
            or os.getenv("CROP_OPENAI_BASE_URL")
            or os.getenv("LLM_API_BASE")
            or DEFAULT_OPENAI_VISION_BASE
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.getenv("VISION_API_KEY")
            or os.getenv("CROP_OPENAI_API_KEY")
            or os.getenv("LLM_API_KEY")
            or ""
        ).strip()
        self.model = (
            model
            or os.getenv("VISION_MODEL")
            or os.getenv("CROP_OPENAI_MODEL")
            or os.getenv("LLM_MODEL")
            or DEFAULT_OPENAI_VISION_MODEL
        ).strip()
        self.max_side = max_side
        self.jpeg_quality = jpeg_quality
        self._timeout = timeout
        self._client = client

    def is_available(self) -> bool:
        return bool(self.api_key and not self.api_key.startswith("your_"))

    def analyze_image(self, image_path: str | Path) -> dict[str, Any]:
        if not self.is_available():
            raise RuntimeError("云端 Vision API 未配置有效 VISION_API_KEY / LLM_API_KEY")
        b64 = compress_image_to_base64(
            image_path,
            max_side=self.max_side,
            quality=self.jpeg_quality,
        )
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 450,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VISION_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        own = self._client is None
        http = self._client or httpx.Client(timeout=self._timeout)
        try:
            resp = http.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            raw_text = ""
            if choices:
                msg = choices[0].get("message") or {}
                raw_text = str(msg.get("content") or "").strip()
            parsed = _parse_json_lenient(raw_text)
            return _normalize_vision_output(parsed)
        finally:
            if own:
                http.close()


def create_vision_identifier(
    provider: str | None = None,
) -> OllamaVisionIdentifier | OpenAIVisionIdentifier | None:
    """按配置自动选择视觉后端：auto（优先本地 Ollama，不可用回退云端 OpenAI）| ollama | openai | none。"""
    mode = (provider or os.getenv("VISION_PROVIDER") or "auto").strip().lower()
    if mode in ("none", "off", "disabled"):
        return None
    if mode == "openai":
        v = OpenAIVisionIdentifier()
        return v if v.is_available() else None
    if mode == "ollama":
        v = OllamaVisionIdentifier()
        return v if v.is_available() else None

    # auto: 优先本机零费用 Ollama，未启动时自动回退云端 OpenAI 兼容 API
    ollama_v = OllamaVisionIdentifier()
    if ollama_v.is_available():
        logger.info("Vision backend selected: ollama (%s)", ollama_v.model)
        return ollama_v
    cloud_v = OpenAIVisionIdentifier()
    if cloud_v.is_available():
        logger.info("Vision backend fallback: openai (%s @ %s)", cloud_v.model, cloud_v.base_url)
        return cloud_v
    return None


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
