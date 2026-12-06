"""大模型信息清洗与闲鱼谷子文案生成器（兼容 OpenAI / DeepSeek / 本地 Ollama）。"""
from __future__ import annotations

import json
import os
import re
from typing import Any

SYSTEM_PROMPT = """你是一位熟悉二次元谷子（吧唧、立牌、色纸、挂件、特典等）交易行情与闲鱼写法的助手。
根据提供的商品线索（JAN码、识图候选标题、人工备注），输出严格 JSON，不要包含额外解释：
{
  "ip_name": "作品名（如 ちいかわ / 排球少年）",
  "character_name": "角色名（可留空）",
  "category": "品类（吧唧/立牌/色纸/挂件/亚克力/周边）",
  "condition": "成色（默认：仅拆检无明显瑕）",
  "title": "闲鱼商品标题，严格控制在30字以内，含作品+角色+品类",
  "description": "闲鱼详情描述，自然简洁，说明成色、默认微瑕、打包发快递、非偏远包邮或实收邮费等常见说明"
}
"""


class LLMCleaner:
    """调用 OpenAI 兼容接口清洗谷子信息；未配置密钥时自动降级为本地模板。"""

    def __init__(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        client: Any = None,
    ) -> None:
        self.api_base = (api_base or os.getenv("LLM_API_BASE") or "https://api.openai.com/v1").strip()
        self.api_key = (api_key or os.getenv("LLM_API_KEY") or "").strip()
        self.model = (model or os.getenv("LLM_MODEL") or "gpt-4o-mini").strip()
        self._client = client

    @property
    def enabled(self) -> bool:
        if self._client is not None:
            return True
        return bool(self.api_key) and not self.api_key.startswith("your_")

    def generate(
        self,
        *,
        jan_code: str | None = None,
        raw_candidates: list[dict[str, Any]] | None = None,
        hint: str | None = None,
        condition: str = "仅拆检无明显瑕",
    ) -> dict[str, str]:
        if not self.enabled:
            return build_offline_copy(
                jan_code=jan_code,
                raw_candidates=raw_candidates,
                hint=hint,
                condition=condition,
            )

        user_payload = {
            "jan_code": jan_code,
            "raw_candidates": raw_candidates or [],
            "hint": hint or "",
            "condition": condition,
        }
        client = self._client
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key, base_url=self.api_base)

        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            temperature=0.2,
        )
        text = (resp.choices[0].message.content or "").strip()
        parsed = _extract_json_object(text)
        return _normalize_result(parsed, fallback_condition=condition)


def build_offline_copy(
    *,
    jan_code: str | None = None,
    raw_candidates: list[dict[str, Any]] | None = None,
    hint: str | None = None,
    condition: str = "仅拆检无明显瑕",
) -> dict[str, str]:
    """无 LLM API Key 时的本地确定性模板，保证离线也能走通全链路。"""
    candidate_title = ""
    if raw_candidates:
        candidate_title = str(raw_candidates[0].get("title") or "").strip()

    base = (hint or "").strip() or candidate_title or (f"日谷 JAN:{jan_code}" if jan_code else "二次元谷子周边")
    title = base[:30]

    lines = [
        f"出 {base}。",
        f"成色：{condition}，默认微瑕，介意慎拍。",
        "实物拍摄，拍下后妥善加固包装发出，非质量问题不退不换。",
    ]
    if jan_code:
        lines.append(f"条码参考：{jan_code}")

    return {
        "ip_name": _guess_first_token(base),
        "character_name": "",
        "category": _guess_category(base),
        "condition": condition,
        "title": title,
        "description": "\n".join(lines),
    }


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"LLM 返回中未找到合法 JSON: {text[:120]}")
    return json.loads(cleaned[start : end + 1])


def _normalize_result(data: dict[str, Any], fallback_condition: str) -> dict[str, str]:
    title = str(data.get("title") or "").strip()[:30]
    return {
        "ip_name": str(data.get("ip_name") or "").strip(),
        "character_name": str(data.get("character_name") or "").strip(),
        "category": str(data.get("category") or "").strip(),
        "condition": str(data.get("condition") or fallback_condition).strip(),
        "title": title,
        "description": str(data.get("description") or "").strip(),
    }


def _guess_first_token(text: str) -> str:
    parts = re.split(r"[\s/·\-_]+", text.strip())
    return parts[0] if parts else ""


def _guess_category(text: str) -> str:
    for kw, cat in (
        ("吧唧", "吧唧"),
        ("徽章", "吧唧"),
        ("缶バッジ", "吧唧"),
        ("立牌", "立牌"),
        ("アクスタ", "立牌"),
        ("色纸", "色纸"),
        ("挂件", "挂件"),
        ("キーホルダー", "挂件"),
        ("卡片", "拍立得/卡"),
        ("特典", "特典"),
    ):
        if kw in text:
            return cat
    return "周边"
