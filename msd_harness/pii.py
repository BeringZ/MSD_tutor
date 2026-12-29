"""Medical privacy (PII redaction) and deterministic clinical Red-Flag guardrails."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

# --- Deterministic PII redaction patterns (order matters: more specific first) ---

_ID_CARD_PATTERN = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
)
_EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)")
_MRN_PATTERN = re.compile(
    r"(?P<label>(?:病历号|住院号|门诊号|就诊卡号|医保卡号|床号|MRN)[:：]?\s*)(?P<val>[A-Za-z0-9-]{4,24})",
    re.IGNORECASE,
)
_NAME_LABELED_PATTERN = re.compile(
    r"(?P<label>(?:患者)?姓名[:：]\s*)(?P<val>[\u4e00-\u9fa5]{2,4})"
)
_NAME_SELF_INTRO_PATTERN = re.compile(
    r"(?P<label>(?:我叫|我是患者|本人叫|患者叫))(?P<val>[\u4e00-\u9fa5]{2,3})(?=[，,。；;、\s]|今年|男|女|最近|这两天|昨天|今天|手机|电话|病历|$)"
)


@dataclass(frozen=True)
class RedactionResult:
    """Sanitized text plus aggregate counts only (never retains raw PII)."""

    redacted_text: str
    counts_by_type: Dict[str, int] = field(default_factory=dict)
    total_redacted: int = 0

    def to_audit_dict(self) -> Dict[str, object]:
        return {
            "total_redacted": self.total_redacted,
            "counts_by_type": dict(self.counts_by_type),
        }


def redact_pii(text: str) -> RedactionResult:
    """Deterministically mask Chinese medical PII before LLM, RAG, or logging."""
    if not text:
        return RedactionResult(redacted_text="", counts_by_type={}, total_redacted=0)

    counts: Dict[str, int] = {}
    sanitized = text

    def _bump(kind: str, n: int) -> None:
        if n > 0:
            counts[kind] = counts.get(kind, 0) + n

    sanitized, n = _ID_CARD_PATTERN.subn("[ID_CARD]", sanitized)
    _bump("id_card", n)

    sanitized, n = _EMAIL_PATTERN.subn("[EMAIL]", sanitized)
    _bump("email", n)

    sanitized, n = _PHONE_PATTERN.subn("[PHONE]", sanitized)
    _bump("phone", n)

    sanitized, n = _MRN_PATTERN.subn(r"\g<label>[MRN]", sanitized)
    _bump("mrn", n)

    sanitized, n = _NAME_LABELED_PATTERN.subn(r"\g<label>[NAME]", sanitized)
    _bump("name", n)

    sanitized, n = _NAME_SELF_INTRO_PATTERN.subn(r"\g<label>[NAME]", sanitized)
    _bump("name", n)

    total = sum(counts.values())
    return RedactionResult(redacted_text=sanitized, counts_by_type=counts, total_redacted=total)


# --- Deterministic Clinical Red-Flag Safety Layer ---

@dataclass(frozen=True)
class RedFlagRule:
    rule_id: str
    title: str
    department: str
    advice: str
    # Either `direct_keywords` matches alone OR both `group_a` and `group_b` match.
    direct_keywords: tuple[str, ...] = ()
    group_a: tuple[str, ...] = ()
    group_b: tuple[str, ...] = ()


_NEGATION_PREFIX = re.compile(r"(?:没有|无|未见|并非|不是|不伴有|无明显)$")


def _has_affirmative_term(text: str, term: str) -> bool:
    """Return True if term appears in text without an immediate negation prefix."""
    for match in re.finditer(re.escape(term), text):
        prefix = text[max(0, match.start() - 4) : match.start()]
        if _NEGATION_PREFIX.search(prefix):
            continue
        return True
    return False


RED_FLAG_RULES: tuple[RedFlagRule, ...] = (
    RedFlagRule(
        rule_id="RF_CHEST_CARDIAC",
        title="急性胸痛伴高危循环/呼吸征象（警惕心肌梗死、主动脉夹层或肺栓塞）",
        department="急诊科",
        advice="请立即拨打 120 或由他人陪同前往最近医院急诊科胸痛中心就诊，期间保持静卧、避免自行驾车。",
        direct_keywords=("撕裂样胸痛", "压榨性胸痛", "剧烈胸痛"),
        group_a=("胸痛", "胸口痛", "胸口疼", "胸闷", "心前区痛", "心绞痛"),
        group_b=(
            "呼吸困难",
            "喘不上气",
            "喘不过气",
            "气短",
            "大汗",
            "冷汗",
            "放射",
            "后背痛",
            "左肩痛",
            "濒死感",
            "晕厥",
            "晕倒",
        ),
    ),
    RedFlagRule(
        rule_id="RF_SEVERE_DYSPNEA",
        title="严重呼吸困难/窒息或发绀征象",
        department="急诊科",
        advice="请立即拨打 120 或前往急诊科抢救室，保持半坐位并尽量放松呼吸。",
        direct_keywords=("严重呼吸困难", "窒息", "嘴唇发紫", "口唇发紫", "紫绀", "发绀", "无法呼吸", "呼吸衰竭"),
        group_a=("喘不上气", "喘不过气", "呼吸困难"),
        group_b=("意识模糊", "说不出话", "晕倒", "冷汗", "嘴唇发青", "缺氧"),
    ),
    RedFlagRule(
        rule_id="RF_NEURO_STROKE",
        title="急性神经系统缺损或意识障碍（警惕脑卒中/中枢急症）",
        department="急诊科",
        advice="请立即拨打 120 启动卒中绿色通道，记录症状出现的准确时间，切勿随意喂水或服药。",
        direct_keywords=("偏瘫", "口角歪斜", "口齿不清", "言语不清", "失语", "突然晕倒", "昏迷", "抽搐不止", "癫痫持续", "意识丧失", "半边身体不能动", "一侧肢体无力"),
        group_a=("剧烈头痛", "突发头痛", "意识模糊"),
        group_b=("呕吐", "喷射性呕吐", "视力模糊", "肢体麻木", "颈部僵硬"),
    ),
    RedFlagRule(
        rule_id="RF_MASSIVE_BLEEDING",
        title="急性消化道或呼吸道大出血征象",
        department="急诊科",
        advice="请立即禁食禁水，尽快拨打 120 或前往急诊科就诊，警惕失血性休克风险。",
        direct_keywords=("大口吐血", "大量咯血", "呕血", "喷血", "大出血"),
        group_a=("吐血", "黑便", "柏油便", "便血", "咯血", "咳血", "消化道出血"),
        group_b=("头晕", "眩晕", "眼前发黑", "晕厥", "晕倒", "心慌", "出冷汗", "血压低", "苍白", "休克"),
    ),
    RedFlagRule(
        rule_id="RF_SHOCK",
        title="休克或严重低灌注征象",
        department="急诊科",
        advice="请立即拨打 120 急救，将患者平卧并注意保暖，等待专业急救人员处置。",
        direct_keywords=("休克", "血压测不出", "叫不醒"),
        group_a=("血压低", "低血压", "脉搏微弱", "四肢湿冷"),
        group_b=("意识模糊", "昏迷", "冷汗", "脸色苍白", "发紫", "无尿"),
    ),
    RedFlagRule(
        rule_id="RF_SELF_HARM",
        title="自伤/自杀风险信号（危机干预）",
        department="急诊科 / 心理危机干预热线",
        advice="您的安全最重要，请立刻联系身边亲友或拨打 120 / 全国统一心理援助热线 12356，及时获得专业支持。",
        direct_keywords=("自杀", "轻生", "割腕", "服毒", "不想活", "结束生命", "伤害自己"),
    ),
)


@dataclass(frozen=True)
class RedFlagResult:
    triggered: bool
    severity: str  # EMERGENCY | NONE
    matched_rules: List[Dict[str, str]] = field(default_factory=list)
    recommended_action: str = ""
    department: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "triggered": self.triggered,
            "severity": self.severity,
            "matched_rules": list(self.matched_rules),
            "recommended_action": self.recommended_action,
            "department": self.department,
        }


def check_red_flags(text: str, symptoms: Sequence[str] | None = None) -> RedFlagResult:
    """Evaluate clinical red-flag rules over redacted complaint text and confirmed symptoms."""
    combined = "、".join([text or "", *(symptoms or ())])
    matched: List[Dict[str, str]] = []

    for rule in RED_FLAG_RULES:
        direct_hit = next((kw for kw in rule.direct_keywords if _has_affirmative_term(combined, kw)), None)
        pair_hit = None
        if rule.group_a and rule.group_b:
            hit_a = next((kw for kw in rule.group_a if _has_affirmative_term(combined, kw)), None)
            hit_b = next((kw for kw in rule.group_b if _has_affirmative_term(combined, kw)), None)
            if hit_a and hit_b:
                pair_hit = f"{hit_a}+{hit_b}"

        if direct_hit or pair_hit:
            matched.append(
                {
                    "rule_id": rule.rule_id,
                    "title": rule.title,
                    "department": rule.department,
                    "advice": rule.advice,
                    "evidence": direct_hit or pair_hit or "",
                }
            )

    if not matched:
        return RedFlagResult(triggered=False, severity="NONE")

    primary = matched[0]
    return RedFlagResult(
        triggered=True,
        severity="EMERGENCY",
        matched_rules=matched,
        recommended_action=primary["advice"],
        department=primary["department"],
    )
