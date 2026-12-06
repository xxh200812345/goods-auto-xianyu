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
    load_profiles,
    match_characters_in_text,
    normalize_category,
    resolve_ip_scope,
    score_candidate_for_ip,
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
        visual_char_matches: list[dict[str, Any]] | None = None,
        jan_code: str | None = None,
        hint: str | None = None,
        condition: str = "仅拆检无明显瑕",
        use_llm: bool = True,
    ) -> dict[str, str]:
        """融合多源线索并产出标准化四元组 + group_kind + 查价关键词 + 闲鱼文案。"""
        deterministic, locks = _build_deterministic_with_locks(
            ip_scope=ip_scope,
            parent_context=parent_context,
            vision_info=vision_info,
            image_candidates=image_candidates,
            visual_char_matches=visual_char_matches,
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
            "visual_char_matches": (visual_char_matches or [])[:3],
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
            return _merge_with_fallback(parsed, deterministic, locks=locks)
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
    visual_char_matches: list[dict[str, Any]] | None = None,
    jan_code: str | None = None,
    hint: str | None = None,
    condition: str = "仅拆检无明显瑕",
) -> dict[str, str]:
    """零依赖确定性融合：加权证据投票 + 词典纠偏 + 父组继承 + 煤炉以图搜图高频柄名提取。"""
    result, _ = _build_deterministic_with_locks(
        ip_scope=ip_scope,
        parent_context=parent_context,
        vision_info=vision_info,
        image_candidates=image_candidates,
        visual_char_matches=visual_char_matches,
        jan_code=jan_code,
        hint=hint,
        condition=condition,
    )
    return result


def _rank_weight(rank: int) -> float:
    """以图搜图排名权重：Top-1 最高，随排名平滑衰减。"""
    weights = (3.2, 2.2, 1.6, 1.2, 1.0, 0.85, 0.75, 0.65)
    return weights[rank] if rank < len(weights) else 0.5


def _build_deterministic_with_locks(
    *,
    ip_scope: str | None = None,
    parent_context: dict[str, Any] | None = None,
    vision_info: dict[str, Any] | None = None,
    image_candidates: list[dict[str, Any]] | None = None,
    visual_char_matches: list[dict[str, Any]] | None = None,
    jan_code: str | None = None,
    hint: str | None = None,
    condition: str = "仅拆检无明显瑕",
) -> tuple[dict[str, str], set[str]]:
    """执行加权证据投票，并返回 (结果字典, 高置信锁定字段集合)。"""
    vision = vision_info or {}
    parent = parent_context or {}
    candidates = image_candidates or []
    cand_titles = [
        str(c.get("title") or "").strip()
        for c in candidates
        if c.get("title") and "専用" not in str(c.get("title") or "")
    ]
    locks: set[str] = set()

    # 1. IP 判定（优先级：ip_scope > parent_context > 加权投票（搜图标题 + 角色反推 + 视觉/hint））
    ip_prof = resolve_ip_scope(ip_scope) if ip_scope else None
    if ip_prof is not None:
        locks.add("ip_name")
    if ip_prof is None and parent.get("ip_name"):
        ip_prof = resolve_ip_scope(parent["ip_name"])
        if ip_prof is not None:
            locks.add("ip_name")
    if ip_prof is None:
        ip_prof, ip_locked = _vote_ip_profile(cand_titles[:8], vision, hint or "")
        if ip_locked:
            locks.add("ip_name")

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

    effective_ip_key = ip_prof.key if ip_prof else ip_scope

    # 2. 角色加权投票（彻底替代"长名字优先"的拼接匹配；若提供角色视觉特征匹配，参与联合投票）
    primary_char, char_locked = _vote_character(
        cand_titles[:8],
        vision=vision,
        hint=hint or "",
        ip_scope=effective_ip_key,
        visual_char_matches=visual_char_matches,
    )
    if primary_char is not None:
        character_name = primary_char.canonical_cn
        character_jp = primary_char.canonical_jp
        if char_locked:
            locks.add("character_name")
    else:
        character_name = str(vision.get("character_name") or "").strip()
        character_jp = character_name

    # 3. 柄名 / 系列名（优先：以图搜图高频提取 > OCR/hint 提取 > 父组继承）
    series_hits = extract_series_candidates([hint or "", vision.get("ocr_text", ""), *cand_titles[:8]])
    series_name = series_hits[0] if series_hits else str(parent.get("series_name") or "").strip()

    # 4. 品类加权投票（搜图标题逐条投票 + 视觉品类辅助，避免被单条噪声覆盖）
    category, cat_locked = _vote_category(
        cand_titles[:6],
        vision=vision,
        hint=hint or "",
        parent_category=str(parent.get("category") or ""),
        ip_scope=effective_ip_key,
    )
    if cat_locked:
        locks.add("category")
    category_jp = category_to_jp(category)

    # 5. Group 类型判断
    is_group = bool(vision.get("is_group_photo")) or int(vision.get("item_count") or 1) >= 2
    if parent:
        group_kind = "single"
    elif not is_group:
        group_kind = "single"
    elif series_name or (primary_char is not None and category != "周边"):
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

    return (
        {
            "group_kind": group_kind,
            "ip_name": ip_name,
            "series_name": series_name,
            "character_name": character_name,
            "category": category,
            "condition": cond,
            "search_keyword_jp": search_keyword_jp,
            "title": title,
            "description": "\n".join(desc_lines),
        },
        locks,
    )


def _vote_ip_profile(
    cand_titles: list[str],
    vision: dict[str, Any],
    hint: str,
) -> tuple[Any | None, bool]:
    """基于搜图标题、角色反推与视觉线索对内置 IP 做加权投票。"""
    profiles = load_profiles()
    scores: dict[str, float] = {}

    def _add_text_votes(text: str, weight: float) -> None:
        if not text:
            return
        prof = resolve_ip_scope(text)
        if prof:
            scores[prof.key] = scores.get(prof.key, 0.0) + weight
        # 角色反推 IP
        for ch in match_characters_in_text(text):
            scores[ch.ip_key] = scores.get(ch.ip_key, 0.0) + weight * 0.75

    _add_text_votes(hint, 4.0)
    _add_text_votes(
        " ".join(
            filter(
                None,
                [
                    str(vision.get("ip_name_jp") or ""),
                    str(vision.get("ip_name_cn") or ""),
                    str(vision.get("ocr_text") or ""),
                ],
            )
        ),
        1.8,
    )
    for rank, title in enumerate(cand_titles):
        _add_text_votes(title, _rank_weight(rank))

    if not scores:
        return None, False
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_key, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    locked = top_score >= 2.5 and top_score >= second_score * 1.35
    return profiles.get(top_key), locked


def _vote_character(
    cand_titles: list[str],
    *,
    vision: dict[str, Any],
    hint: str,
    ip_scope: str | None,
    visual_char_matches: list[dict[str, Any]] | None = None,
) -> tuple[Any | None, bool]:
    """逐条对搜图候选、视觉线索与角色特征库匹配结果做排名加权角色投票。"""
    votes: dict[str, float] = {}
    entries: dict[str, Any] = {}

    def _cast(text: str, weight: float) -> None:
        if not text:
            return
        hits = match_characters_in_text(text, ip_scope=ip_scope)
        if not hits:
            return
        # 若一条标题里出现多个角色（例如合集/对比），分摊权重避免多人拼团帖刷票
        per_w = weight / float(len(hits))
        for ch in hits:
            votes[ch.canonical_jp] = votes.get(ch.canonical_jp, 0.0) + per_w
            entries[ch.canonical_jp] = ch

    _cast(hint, 4.5)
    _cast(str(vision.get("ocr_text") or ""), 2.0)
    _cast(str(vision.get("character_name") or ""), 1.2)

    for rank, title in enumerate(cand_titles):
        w = _rank_weight(rank)
        if ip_scope and score_candidate_for_ip(title, ip_scope) >= 5:
            w *= 1.35
        _cast(title, w)

    # 角色官图/参考图特征库视觉投票（CCIP 头部距离越小越相似，按绝对距离与 Top1-Top2 间隔动态赋权）
    if visual_char_matches:
        top1 = visual_char_matches[0]
        d1 = float(top1.get("distance", 1.0))
        d2 = float(visual_char_matches[1].get("distance", 1.0)) if len(visual_char_matches) > 1 else 1.0
        margin = max(0.0, d2 - d1)
        head_det = bool(top1.get("head_detected", True))
        top1_jp = str(top1.get("canonical_jp") or "")

        vis_w = 0.0
        if head_det and d1 <= 0.125 and margin >= 0.055:
            # 极高置信且大间隔头部匹配：足以纠正整排“同柄模板不同角色”的煤炉搜图噪声
            vis_w = 13.5
        elif head_det and d1 <= 0.17 and margin >= 0.045:
            vis_w = 9.0
        elif head_det and d1 <= 0.21 and margin >= 0.025:
            vis_w = 6.2
        elif head_det and d1 <= 0.24 and margin >= 0.015:
            vis_w = 4.0
        elif d1 <= 0.22 and margin >= 0.030:
            vis_w = 4.5
        elif d1 <= 0.26 and margin >= 0.012:
            vis_w = 2.0

        if vis_w > 0 and top1_jp:
            _cast(top1_jp, vis_w)
            if len(visual_char_matches) > 1:
                top2_jp = str(visual_char_matches[1].get("canonical_jp") or "")
                if top2_jp and d2 <= 0.23:
                    _cast(top2_jp, vis_w * 0.25)

    if not votes:
        return None, False
    ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
    top_jp, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    # Top-1 搜图或高票领先时锁定角色，防止纯文本 LLM 幻觉覆盖
    locked = top_score >= 2.5 and (second_score == 0.0 or top_score >= second_score * 1.25)
    return entries[top_jp], locked


def _vote_category(
    cand_titles: list[str],
    *,
    vision: dict[str, Any],
    hint: str,
    parent_category: str,
    ip_scope: str | None,
) -> tuple[str, bool]:
    """逐条对搜图候选与视觉识别做品类加权投票。"""
    votes: dict[str, float] = {}

    def _cast(text: str, weight: float) -> None:
        if not text:
            return
        cat = normalize_category(text)
        if cat and cat != "周边":
            votes[cat] = votes.get(cat, 0.0) + weight

    _cast(hint, 4.5)
    _cast(str(vision.get("category") or ""), 2.2)
    _cast(parent_category, 1.2)

    for rank, title in enumerate(cand_titles):
        w = _rank_weight(rank)
        if ip_scope and score_candidate_for_ip(title, ip_scope) >= 5:
            w *= 1.3
        _cast(title, w)

    if not votes:
        return "周边", False
    ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
    top_cat, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    locked = top_score >= 2.5 and (second_score == 0.0 or top_score >= second_score * 1.2)
    return top_cat, locked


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


def _merge_with_fallback(
    parsed: dict[str, Any],
    fallback: dict[str, str],
    *,
    locks: set[str] | None = None,
) -> dict[str, str]:
    locked = locks or set()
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
        if k in locked and fallback.get(k):
            # 高置信词典+搜图投票锁定的核心字段不允许纯文本大模型推翻
            continue
        val = str(parsed.get(k) or "").strip()
        if val:
            out[k] = val
    if out["group_kind"] not in ("single", "set_group", "mixed_group"):
        out["group_kind"] = fallback["group_kind"]
    out["category"] = normalize_category(out["category"]) if out["category"] else fallback["category"]
    out["title"] = out["title"][:30]
    return out
