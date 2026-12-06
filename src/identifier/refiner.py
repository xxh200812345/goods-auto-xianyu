"""本地 Ollama qwen3:30b 约束精炼与四元组纠偏器（支持离线确定性回退）。"""
from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from src.identifier.catalog import (
    category_to_jp,
    extract_series_candidates,
    match_characters_in_text,
    normalize_category,
    resolve_ip_scope,
)

DEFAULT_OLLAMA_BASE = "http://localhost:11434"
DEFAULT_TEXT_MODEL = "qwen3:30b"

REFINER_PROMPT = """你是二次元日谷（动画/游戏/VTuber周边）信息标准化专家。
根据以下线索（批次指定的IP范围、父组Set上下文、本地视觉OCR、煤炉以图搜图候选标题、词典命中结果），输出一个严格合法的 JSON 对象，不要输出任何额外说明：
{
  "group_kind": "single | set_group | mixed_group（仅当图中含多件谷子时区分：同柄/同套选 set_group，不同柄混装选 mixed_group，单件选 single）",
  "ip_name": "标准IP名（如 彩虹社 にじさんじ / 学园偶像大师）",
  "series_name": "柄名或官方企划系列名（如 にじフェス2025 / エデン組2.5周年 / VOLTACTION 4周年 / 淘宝新年，未知填空字符串）",
  "character_name": "标准角色名（尽量使用词典提供的标准日文/中文名；整套多人合影可填 '全员/多人' 或主要角色列表）",
  "category": "标准品类（吧唧/立牌/拍立得/色纸/挂件/玩偶/文件夹/明信片/手办/特典/周边）",
  "condition": "成色描述（如 全新未拆 / 仅拆检无明显瑕）",
  "search_keyword_jp": "最适合去日本煤炉/骏河屋精准查价的日文关键词（格式：IP名 + 角色名 + 柄名 + 品类，空格分隔，不含标点）",
  "title": "闲鱼商品标题（严格30字以内，含 IP + 角色 + 柄名 + 品类，整套注明'全套/set'）",
  "description": "简洁自然的闲鱼详情描述，含成色说明、默认微瑕与打包说明"
}
规则：
1. 若提供了 ip_scope（批次IP范围），ip_name 必须服从该 IP，并优先选用该 IP 词典内的角色标准译名纠正 OCR 错字（例如把误译纠正为词典标准名）。
2. 若提供了 parent_context（父组 Set 上下文），除非图片明显不同，否则优先继承父组的 ip_name 与 series_name（柄名）。
3. 忽略煤炉候选里的「〇〇様専用」「確認用」等无效占位标题。
"""


class OllamaRefiner:
    """使用本地 Ollama 文本模型（默认 qwen3:30b）结合 IP 词典对多源线索做约束纠偏。"""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 90.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE).rstrip("/")
        self.model = (model or os.getenv("LOCAL_TEXT_MODEL") or DEFAULT_TEXT_MODEL).strip()
        self._timeout = timeout
        self._client = client

    def is_available(self) -> bool:
        own = self._client is None
        http = self._client or httpx.Client(timeout=3.0)
        try:
            resp = http.get(f"{self.base_url}/api/tags")
            if resp.status_code != 200:
                return False
            models = [m.get("name", "") for m in (resp.json().get("models") or [])]
            return any(self.model == m or m.startswith(f"{self.model}:") for m in models) or bool(models)
        except Exception:
            return False
        finally:
            if own:
                http.close()

    def refine(
        self,
        *,
        ip_scope: str | None = None,
        parent_context: dict[str, Any] | None = None,
        vision_info: dict[str, Any] | None = None,
        image_candidates: list[dict[str, Any]] | None = None,
        jan_code: str | None = None,
        hint: str | None = None,
        condition: str = "仅拆检无明显瑕",
        use_llm: bool = True,
    ) -> dict[str, str]:
        """融合多源线索并产出标准化四元组 + group_kind + 查价关键词 + 闲鱼文案。"""
        deterministic = build_deterministic_refinement(
            ip_scope=ip_scope,
            parent_context=parent_context,
            vision_info=vision_info,
            image_candidates=image_candidates,
            jan_code=jan_code,
            hint=hint,
            condition=condition,
        )
        if not use_llm:
            return deterministic

        ip_prof = resolve_ip_scope(ip_scope) if ip_scope else None
        payload_data = {
            "ip_scope": (
                {
                    "canonical_jp": ip_prof.canonical_jp,
                    "canonical_cn": ip_prof.canonical_cn,
                    "known_characters_sample": [c.display_name for c in ip_prof.characters[:40]],
                }
                if ip_prof
                else (ip_scope or "")
            ),
            "parent_context": parent_context or {},
            "vision_info": vision_info or {},
            "image_search_titles": [
                {
                    "title": c.get("title", ""),
                    "price_jpy": c.get("price_jpy"),
                    "is_sold": c.get("is_sold"),
                }
                for c in (image_candidates or [])[:10]
                if c.get("title")
            ],
            "dictionary_matches": {
                "ip_name": deterministic["ip_name"],
                "series_name": deterministic["series_name"],
                "character_name": deterministic["character_name"],
                "category": deterministic["category"],
            },
            "jan_code": jan_code or "",
            "hint": hint or "",
            "condition": condition,
        }

        own = self._client is None
        http = self._client or httpx.Client(timeout=self._timeout)
        try:
            body = {
                "model": self.model,
                "prompt": f"{REFINER_PROMPT}\n\n输入线索：\n{json.dumps(payload_data, ensure_ascii=False)}",
                "stream": False,
                "format": "json",
                "think": False,
                "options": {"temperature": 0.1, "num_predict": 512},
            }
            resp = http.post(f"{self.base_url}/api/generate", json=body)
            resp.raise_for_status()
            raw_text = str(resp.json().get("response") or "")
            parsed = _parse_json_response(raw_text)
            return _merge_with_fallback(parsed, deterministic)
        except Exception:
            return deterministic
        finally:
            if own:
                http.close()


def build_deterministic_refinement(
    *,
    ip_scope: str | None = None,
    parent_context: dict[str, Any] | None = None,
    vision_info: dict[str, Any] | None = None,
    image_candidates: list[dict[str, Any]] | None = None,
    jan_code: str | None = None,
    hint: str | None = None,
    condition: str = "仅拆检无明显瑕",
) -> dict[str, str]:
    """零依赖确定性融合：词典纠偏 + 父组继承 + 煤炉以图搜图高频柄名提取。"""
    vision = vision_info or {}
    parent = parent_context or {}
    candidates = image_candidates or []
    cand_titles = [str(c.get("title") or "") for c in candidates if c.get("title") and "専用" not in str(c.get("title") or "")]

    combined_text = " ".join(
        filter(
            None,
            [
                hint or "",
                vision.get("ocr_text", ""),
                vision.get("ip_name_jp", ""),
                vision.get("ip_name_cn", ""),
                vision.get("character_name", ""),
                vision.get("search_keyword_jp", ""),
                " ".join(cand_titles[:6]),
            ],
        )
    )

    # 1. IP 判定（优先级：ip_scope > parent_context > 词典命中 > vision）
    ip_prof = resolve_ip_scope(ip_scope) if ip_scope else None
    if ip_prof is None and parent.get("ip_name"):
        ip_prof = resolve_ip_scope(parent["ip_name"])
    if ip_prof is None:
        ip_prof = resolve_ip_scope(combined_text)

    if ip_prof:
        ip_name = f"{ip_prof.canonical_cn} {ip_prof.canonical_jp}"
        ip_jp = ip_prof.canonical_jp
    else:
        ip_name = (
            parent.get("ip_name")
            or ip_scope
            or vision.get("ip_name_cn")
            or vision.get("ip_name_jp")
            or ""
        ).strip()
        ip_jp = (vision.get("ip_name_jp") or ip_name).strip()

    # 2. 角色纠偏（词典命中优先于视觉裸输出）
    char_hits = match_characters_in_text(combined_text, ip_scope=ip_prof.key if ip_prof else ip_scope)
    if char_hits:
        # 优先取在 vision/hint 中直接出现的角色，否则取最高分命中
        primary_char = char_hits[0]
        character_name = primary_char.canonical_cn
        character_jp = primary_char.canonical_jp
    else:
        character_name = str(vision.get("character_name") or "").strip()
        character_jp = character_name

    # 3. 柄名 / 系列名（优先：以图搜图高频提取 > OCR/hint 提取 > 父组继承）
    series_hits = extract_series_candidates([hint or "", vision.get("ocr_text", ""), *cand_titles])
    series_name = series_hits[0] if series_hits else str(parent.get("series_name") or "").strip()

    # 4. 品类标准化
    raw_cat_text = " ".join(
        filter(None, [vision.get("category", ""), hint or "", " ".join(cand_titles[:4]), parent.get("category", "")])
    )
    category = normalize_category(raw_cat_text)
    category_jp = category_to_jp(category)

    # 5. Group 类型判断
    is_group = bool(vision.get("is_group_photo")) or int(vision.get("item_count") or 1) >= 2
    if parent:
        group_kind = "single"
    elif not is_group:
        group_kind = "single"
    elif series_name or (len(char_hits) <= 2 and category != "周边"):
        group_kind = "set_group"
    else:
        group_kind = "mixed_group"

    # 6. 生成日文精准查价词
    kw_parts: list[str] = []
    for part in (ip_jp, character_jp, series_name, category_jp):
        p = part.strip()
        if p and p not in kw_parts:
            kw_parts.append(p)
    if group_kind == "set_group" and "セット" not in kw_parts:
        kw_parts.append("セット")
    search_keyword_jp = " ".join(kw_parts) or str(vision.get("search_keyword_jp") or hint or "").strip()

    # 7. 生成闲鱼标题与详情
    short_ip = ip_prof.canonical_cn if ip_prof else (ip_name.split()[0] if ip_name else "")
    title_parts = [p for p in (short_ip, character_name, series_name, category) if p]
    if group_kind == "set_group":
        title_parts.append("全套set")
    elif group_kind == "mixed_group":
        title_parts.append("多件合集")
    title = " ".join(title_parts).strip() or (hint or vision.get("title_cn") or "二次元谷子周边")
    title = title[:30]

    cond = str(vision.get("condition") or condition or "仅拆检无明显瑕").strip()
    desc_lines = [
        f"出 {title}。",
        f"IP：{ip_name or '见图'} | 系列/柄名：{series_name or '见图'} | 角色：{character_name or '见图'} | 品类：{category}",
        f"成色：{cond}，默认微瑕，介意慎拍。",
        "实物拍摄，拍下后妥善加固包装发出，非质量问题不退不换。",
    ]
    if jan_code:
        desc_lines.append(f"条码参考：{jan_code}")

    return {
        "group_kind": group_kind,
        "ip_name": ip_name,
        "series_name": series_name,
        "character_name": character_name,
        "category": category,
        "condition": cond,
        "search_keyword_jp": search_keyword_jp,
        "title": title,
        "description": "\n".join(desc_lines),
    }


def _parse_json_response(text: str) -> dict[str, Any]:
    # 兼容 qwen3 可能输出 <think>...</think>
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        obj = json.loads(cleaned[start : end + 1])
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def _merge_with_fallback(parsed: dict[str, Any], fallback: dict[str, str]) -> dict[str, str]:
    out = dict(fallback)
    for k in (
        "group_kind",
        "ip_name",
        "series_name",
        "character_name",
        "category",
        "condition",
        "search_keyword_jp",
        "title",
        "description",
    ):
        val = str(parsed.get(k) or "").strip()
        if val:
            out[k] = val
    if out["group_kind"] not in ("single", "set_group", "mixed_group"):
        out["group_kind"] = fallback["group_kind"]
    out["category"] = normalize_category(out["category"]) if out["category"] else fallback["category"]
    out["title"] = out["title"][:30]
    return out
