"""Tests for MedicalKnowledgeBase, Hybrid RAG, reranking, and next-question selection."""

from __future__ import annotations

from pathlib import Path

import pytest

from msd_harness.config import PROJECT_ROOT
from msd_harness.kb import MedicalKnowledgeBase


@pytest.fixture(scope="module")
def kb() -> MedicalKnowledgeBase:
    return MedicalKnowledgeBase(
        data_dir=PROJECT_ROOT / "data",
        processed_dir=PROJECT_ROOT / "processed_results",
    )


def test_kb_loads_all_412_diseases_including_row_one(kb: MedicalKnowledgeBase) -> None:
    assert len(kb.documents) == 412
    assert kb.kb_version.startswith("kb-")
    names = {d.disease_name for d in kb.documents}
    # Row 1 in 标准化数据集.xlsx has no header — verify it was NOT swallowed
    assert "酸中毒" in names
    assert "碱中毒" in names
    assert "糖尿病" in names
    assert len(kb.symptom_vocab) >= 1000


def test_kb_hybrid_search_and_citations(kb: MedicalKnowledgeBase) -> None:
    results, debug = kb.search(
        confirmed_symptoms=["多尿", "口渴", "体重减轻", "视力模糊"],
        denied_symptoms=[],
        query="多尿 口渴 体重减轻",
        top_k=5,
    )
    assert len(results) == 5
    assert debug["retriever"] == "hybrid_bm25_tfidf_rrf"
    assert debug["reranker"] == "medical_idf_rf_denied_penalty"
    assert results[0].disease_name == "糖尿病"
    assert results[0].department == "内分泌科"
    assert results[0].doc_id.startswith("disease:")
    assert results[0].advice


def test_kb_denied_symptom_penalty_lowers_rank(kb: MedicalKnowledgeBase) -> None:
    base_res, _ = kb.search(confirmed_symptoms=["疲劳", "乏力", "面色苍白"], top_k=5)
    penalized_res, _ = kb.search(
        confirmed_symptoms=["疲劳", "乏力", "面色苍白"],
        denied_symptoms=["易淤青", "易感性增强", "血流"],
        top_k=5,
    )
    base_map = {r.disease_name: r.rerank_score for r in base_res}
    pen_map = {r.disease_name: r.rerank_score for r in penalized_res}
    if "再生障碍性贫血" in base_map and "再生障碍性贫血" in pen_map:
        assert pen_map["再生障碍性贫血"] < base_map["再生障碍性贫血"]


def test_kb_negation_aware_extraction(kb: MedicalKnowledgeBase) -> None:
    ext = kb.lexicon.extract_symptoms("最近特别累，浑身没劲，脸色发白，没有发烧和咳嗽")
    assert "疲劳" in ext.confirmed
    assert "乏力" in ext.confirmed
    assert "面色苍白" in ext.confirmed
    assert "发热" in ext.denied
    assert "咳嗽" in ext.denied
    assert "发热" not in ext.confirmed


def test_discriminative_question_excludes_asked(kb: MedicalKnowledgeBase) -> None:
    candidates, _ = kb.search(confirmed_symptoms=["发热", "腹痛"], top_k=10)
    q1 = kb.select_discriminative_symptom(candidates, ["发热", "腹痛"], [], [])
    assert q1 is not None
    assert q1["symptom"] not in {"发热", "腹痛"}
    q2 = kb.select_discriminative_symptom(candidates, ["发热", "腹痛"], [], [q1["symptom"]])
    assert q2 is not None
    assert q2["symptom"] != q1["symptom"]
