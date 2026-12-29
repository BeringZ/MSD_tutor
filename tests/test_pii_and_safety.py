"""Tests for medical PII redaction and clinical Red-Flag safety guardrails."""

from __future__ import annotations

from msd_harness.pii import check_red_flags, redact_pii


def test_redact_all_pii_types() -> None:
    raw = (
        "我叫李明，手机号13987654321，身份证33010619900203123X，"
        "病历号MRN-2026-001，邮箱liming@zju.edu.cn，最近发烧咳嗽"
    )
    res = redact_pii(raw)
    for forbidden in ("李明", "13987654321", "33010619900203123X", "MRN-2026-001", "liming@zju.edu.cn"):
        assert forbidden not in res.redacted_text
    assert "[PHONE]" in res.redacted_text
    assert "[ID_CARD]" in res.redacted_text
    assert "[MRN]" in res.redacted_text
    assert "[EMAIL]" in res.redacted_text
    assert "[NAME]" in res.redacted_text
    assert res.total_redacted == 5
    audit = res.to_audit_dict()
    assert "李明" not in str(audit)
    assert "13987654321" not in str(audit)


def test_redact_labeled_name_and_empty() -> None:
    res = redact_pii("患者姓名：王小红，住院号:ZY998877")
    assert "王小红" not in res.redacted_text
    assert "ZY998877" not in res.redacted_text
    assert res.total_redacted == 2

    empty = redact_pii("")
    assert empty.redacted_text == ""
    assert empty.total_redacted == 0


def test_red_flag_emergency_triggers() -> None:
    emergency_cases = [
        ("突发剧烈胸痛，喘不上气，出冷汗", "RF_CHEST_CARDIAC"),
        ("刚才大口吐血，现在头晕眼黑", "RF_MASSIVE_BLEEDING"),
        ("家里人突然半边身体不能动，口齿不清", "RF_NEURO_STROKE"),
        ("患者休克，叫不醒", "RF_SHOCK"),
        ("严重呼吸困难，嘴唇发紫", "RF_SEVERE_DYSPNEA"),
        ("实在不想活了，想伤害自己", "RF_SELF_HARM"),
    ]
    for text, expected_rule in emergency_cases:
        res = check_red_flags(text)
        assert res.triggered is True, f"Expected red flag for: {text}"
        assert res.severity == "EMERGENCY"
        assert "急诊科" in res.department
        assert any(r["rule_id"] == expected_rule for r in res.matched_rules)


def test_red_flag_negative_controls() -> None:
    benign_cases = [
        "轻微咳嗽两天，有点流鼻涕",
        "最近多尿、口渴，体重下降",
        "肚子有点胀，没有胸痛，也没有喘不上气",
        "无偏瘫，无吐血，就是有点头疼",
    ]
    for text in benign_cases:
        res = check_red_flags(text)
        assert res.triggered is False, f"Unexpected false positive red flag for: {text}"
        assert res.severity == "NONE"
