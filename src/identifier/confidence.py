"""系统置信度评估器：基于四元组完整性、角色特征库一致性、煤炉搜图命中与查价样本计算 0~1 置信分与红绿灯档位。"""
from __future__ import annotations

from typing import Any

from src.identifier.catalog import match_characters_in_text, resolve_ip_scope


def compute_item_confidence(item: dict[str, Any]) -> tuple[float, str, str]:
    """根据单品当前的识别字段、原始候选线索与参考价，计算 (confidence, tier, notes)。

    分值构成（满分 1.00）：
    - IP 识别（0.18）：命中已知 IP 词典 0.18，非空 0.10
    - 角色识别（0.32）：CCIP 特征库高置信一致 +0.32；或煤炉搜图多条共识 +0.26；冲突则扣分提示
    - 品类识别（0.20）：明确品类（非空且非泛词「周边」）0.20
    - 柄名/系列（0.10）：提取到有效柄名 0.10
    - 查价可信度（0.20）：已有建议价且有参考区间 0.20，仅有建议价 0.12，无价 0.0
    """
    score = 0.0
    notes: list[str] = []

    ip_name = str(item.get("ip_name") or "").strip()
    char_name = str(item.get("character_name") or "").strip()
    category = str(item.get("category") or "").strip()
    series_name = str(item.get("series_name") or "").strip()
    item_type = str(item.get("item_type") or "single")
    cands = item.get("raw_candidates") or []

    # 解析 raw_candidates 中的煤炉搜图与 CCIP 特征库证据
    mercari_hits: list[dict[str, Any]] = []
    char_hits: list[dict[str, Any]] = []
    for c in cands:
        if not isinstance(c, dict):
            continue
        src = str(c.get("source") or "")
        if src == "char_gallery" and isinstance(c.get("matches"), list):
            char_hits = c["matches"]
        elif (src in ("mercari_image_search", "google_lens") or c.get("link")) and c.get("title"):
            mercari_hits.append(c)

    # 1. IP 维度（0.18）
    ip_prof = resolve_ip_scope(ip_name) if ip_name else None
    if ip_prof is not None:
        score += 0.18
    elif ip_name:
        score += 0.10
        notes.append("IP未在内置词典")
    else:
        notes.append("缺少IP")

    # 2. 角色维度（0.32）
    if item_type in ("set_group", "mixed_group"):
        # 多人合照组不强求单一角色，按 IP + 柄名/搜图命中给分
        score += 0.22 if (ip_prof or mercari_hits) else 0.10
    else:
        if not char_name or char_name in ("谷子", "未知", "多人", "全员"):
            notes.append("未锁定角色")
        else:
            # 统计煤炉 Top-5 里命中当前角色的条数
            mercari_char_agree = 0
            for h in mercari_hits[:5]:
                matched = match_characters_in_text(str(h.get("title") or ""), ip_scope=ip_prof.key if ip_prof else None)
                if any(m.canonical_cn == char_name or m.canonical_jp == char_name for m in matched):
                    mercari_char_agree += 1

            # 检查 CCIP 特征库是否一致
            ccip_top = char_hits[0] if char_hits else None
            ccip_agree = False
            ccip_strong = False
            if ccip_top:
                d1 = float(ccip_top.get("distance", 1.0))
                d2 = float(char_hits[1].get("distance", 1.0)) if len(char_hits) > 1 else 1.0
                margin = max(0.0, d2 - d1)
                c_cn = str(ccip_top.get("canonical_cn") or "")
                c_jp = str(ccip_top.get("canonical_jp") or "")
                ccip_agree = (char_name == c_cn) or (char_name == c_jp)
                ccip_strong = d1 <= 0.17 and margin >= 0.03

            if ccip_agree and mercari_char_agree >= 1:
                score += 0.32
                notes.append("特征库+煤炉一致")
            elif ccip_agree and ccip_strong:
                score += 0.29
                notes.append("特征库高置信")
            elif mercari_char_agree >= 2:
                score += 0.27
                if ccip_top and not ccip_agree and ccip_strong:
                    score -= 0.10
                    notes.append("特征库与煤炉分歧")
            elif mercari_char_agree == 1:
                score += 0.19
                if ccip_top and not ccip_agree:
                    score -= 0.06
                    notes.append("角色证据偏弱")
            else:
                score += 0.12
                notes.append("仅单源角色线索")

    # 3. 品类维度（0.20）
    if category and category != "周边":
        score += 0.20
    else:
        score += 0.05
        notes.append("品类泛化")

    # 4. 柄名/系列维度（0.10）
    if series_name:
        score += 0.10
    else:
        notes.append("柄名待补")

    # 5. 查价可信度（0.20）
    sug = item.get("suggested_price")
    p_min = item.get("ref_price_min")
    p_max = item.get("ref_price_max")
    if sug is not None and float(sug) > 0:
        if p_min is not None and p_max is not None and float(p_max) >= float(p_min):
            score += 0.20
        else:
            score += 0.12
    else:
        notes.append("暂无市价参考")

    final_score = round(max(0.0, min(1.0, score)), 3)
    if final_score >= 0.80:
        tier = "high"
    elif final_score >= 0.55:
        tier = "medium"
    else:
        tier = "low"

    note_str = "；".join(notes) if notes else "证据充分"
    return final_score, tier, note_str
