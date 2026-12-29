"""Medical Knowledge Base with Hybrid RAG (BM25 + Dense Vector + RRF) and Feature Reranking."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import httpx
import numpy as np
import openpyxl

from msd_harness.lexicon import SymptomLexicon

DEFAULT_DEPARTMENT = "全科医学科/普通内科"
DEFAULT_ADVICE = (
    "建议前往全科医学科或普通内科就诊，完善基础检查。"
    "就诊前请携带身份证、医保卡及既往检查报告，详细描述症状出现时间、频率与加重缓解因素。"
)

_DISEASE_FILE_REL = Path("标准化结果_20260102_142815") / "标准化数据集.xlsx"
_ADVICE_FILE_REL = Path("科室_就诊建议.xlsx")
_NON_DISCRIMINATIVE = {"(MODS)", "Motion", "Repetitive", "Syndrome", "不明确", "不规则", "不适"}


def _tokenize_zh(text: str) -> List[str]:
    """Deterministic medical text tokenizer: words + Chinese char bigrams + unigrams."""
    if not text:
        return []
    text = text.lower().strip()
    tokens: List[str] = []

    # ASCII / alphanumeric chunks
    tokens.extend(re.findall(r"[a-z0-9]+", text))

    # Chinese contiguous spans -> bigrams + unigrams
    for span in re.findall(r"[\u4e00-\u9fa5]+", text):
        if len(span) == 1:
            tokens.append(span)
        else:
            tokens.extend(span[i : i + 2] for i in range(len(span) - 1))
            tokens.extend(span[i : i + 3] for i in range(len(span) - 2))
            tokens.extend(list(span))
    return tokens


@dataclass(frozen=True)
class KBDocument:
    """Chunked medical disease record with stable citation ID."""

    doc_id: str
    disease_name: str
    symptoms: Tuple[str, ...]
    department: str
    advice: str
    source_file: str
    search_text: str

    def citation_tag(self) -> str:
        return f"[{self.doc_id}] {self.disease_name}（{self.department}）"


@dataclass(frozen=True)
class RetrievalEvidence:
    """Single ranked candidate with transparent hybrid RAG & rerank provenance."""

    doc_id: str
    disease_name: str
    department: str
    advice: str
    source_file: str
    matched_symptoms: List[str] = field(default_factory=list)
    denied_conflicts: List[str] = field(default_factory=list)
    remaining_symptoms: List[str] = field(default_factory=list)
    symptom_count: int = 0
    sparse_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    sparse_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    match_percentage: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "doc_id": self.doc_id,
            "disease_name": self.disease_name,
            "department": self.department,
            "advice": self.advice,
            "source_file": self.source_file,
            "matched_symptoms": list(self.matched_symptoms),
            "denied_conflicts": list(self.denied_conflicts),
            "remaining_symptoms": list(self.remaining_symptoms),
            "symptom_count": self.symptom_count,
            "sparse_rank": self.sparse_rank,
            "dense_rank": self.dense_rank,
            "sparse_score": round(self.sparse_score, 4),
            "dense_score": round(self.dense_score, 4),
            "rrf_score": round(self.rrf_score, 5),
            "rerank_score": round(self.rerank_score, 4),
            "match_percentage": round(self.match_percentage, 1),
            # Backwards-compatible legacy aliases
            "疾病名称": self.disease_name,
            "匹配度": round(self.match_percentage, 1),
            "匹配症状": list(self.matched_symptoms),
            "剩余症状": list(self.remaining_symptoms),
        }


class _BM25Index:
    """Lightweight deterministic BM25 sparse retriever."""

    def __init__(self, corpus_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_count = len(corpus_tokens)
        self.doc_lens = [len(t) for t in corpus_tokens]
        self.avgdl = (sum(self.doc_lens) / self.doc_count) if self.doc_count else 1.0
        self.doc_tfs: List[Counter[str]] = [Counter(t) for t in corpus_tokens]

        df: Counter[str] = Counter()
        for tf in self.doc_tfs:
            for tok in tf:
                df[tok] += 1

        self.idf: Dict[str, float] = {
            tok: math.log(1.0 + (self.doc_count - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def search(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.doc_count, dtype=np.float32)
        if not query_tokens:
            return scores
        q_counts = Counter(query_tokens)
        for idx, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[idx]
            norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            total = 0.0
            for tok, qf in q_counts.items():
                freq = tf.get(tok)
                if not freq:
                    continue
                idf = self.idf.get(tok, 0.0)
                total += idf * ((freq * (self.k1 + 1.0)) / (freq + norm)) * min(qf, 2)
            scores[idx] = total
        return scores


class _LocalDenseIndex:
    """Zero-dependency L2-normalized char n-gram TF-IDF vector index (cosine similarity)."""

    def __init__(self, corpus_tokens: List[List[str]], max_features: int = 8000) -> None:
        self.doc_count = len(corpus_tokens)
        df: Counter[str] = Counter()
        for toks in corpus_tokens:
            for tok in set(toks):
                df[tok] += 1

        most_common = df.most_common(max_features)
        self.vocab: Dict[str, int] = {tok: i for i, (tok, _) in enumerate(most_common)}
        self.idf = np.array(
            [math.log((1.0 + self.doc_count) / (1.0 + freq)) + 1.0 for _, freq in most_common],
            dtype=np.float32,
        )

        mat = np.zeros((self.doc_count, len(self.vocab)), dtype=np.float32)
        for i, toks in enumerate(corpus_tokens):
            counts = Counter(toks)
            for tok, c in counts.items():
                col = self.vocab.get(tok)
                if col is not None:
                    mat[i, col] = (1.0 + math.log(c)) * self.idf[col]

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = mat / norms

    def search(self, query_tokens: List[str]) -> np.ndarray:
        if not query_tokens or self.matrix.shape[1] == 0:
            return np.zeros(self.doc_count, dtype=np.float32)
        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        counts = Counter(query_tokens)
        for tok, c in counts.items():
            col = self.vocab.get(tok)
            if col is not None:
                q_vec[col] = (1.0 + math.log(c)) * self.idf[col]
        norm = float(np.linalg.norm(q_vec))
        if norm == 0.0:
            return np.zeros(self.doc_count, dtype=np.float32)
        q_vec /= norm
        return self.matrix @ q_vec


class MedicalKnowledgeBase:
    """Loads Excel sources with openpyxl, builds Hybrid RAG indices, and reranks candidates."""

    def __init__(
        self,
        data_dir: Path,
        processed_dir: Path,
        *,
        embedding_api_key: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.processed_dir = Path(processed_dir)
        self.embedding_api_key = embedding_api_key
        self.embedding_base_url = embedding_base_url
        self.embedding_model = embedding_model

        self.disease_path = self.data_dir / _DISEASE_FILE_REL
        self.advice_path = self.data_dir / _ADVICE_FILE_REL

        if not self.disease_path.exists():
            raise FileNotFoundError(f"Missing disease dataset: {self.disease_path}")

        self.kb_version = self._compute_kb_version()
        raw_diseases, actual_vocab = self._load_diseases()
        advice_map = self._load_advice()

        self.lexicon = SymptomLexicon(
            self.data_dir, self.processed_dir, standard_vocab=actual_vocab
        )
        self.symptom_vocab: Set[str] = actual_vocab
        self.symptom_df: Counter[str] = Counter()
        for _, syms in raw_diseases:
            for s in syms:
                self.symptom_df[s] += 1

        self.documents: List[KBDocument] = []
        corpus_tokens: List[List[str]] = []

        for idx, (disease_name, syms) in enumerate(raw_diseases, start=1):
            dept, advice = advice_map.get(disease_name, (DEFAULT_DEPARTMENT, DEFAULT_ADVICE))
            syn_terms: List[str] = []
            for s in syms:
                syn_terms.extend(self.lexicon.expand_synonyms(s)[:6])
            search_text = " ".join(
                [disease_name, disease_name, dept, "、".join(syms), " ".join(syn_terms)]
            )
            doc = KBDocument(
                doc_id=f"disease:{idx:03d}",
                disease_name=disease_name,
                symptoms=tuple(syms),
                department=dept,
                advice=advice,
                source_file=str(_DISEASE_FILE_REL),
                search_text=search_text,
            )
            self.documents.append(doc)
            corpus_tokens.append(_tokenize_zh(search_text))

        self.doc_by_id: Dict[str, KBDocument] = {d.doc_id: d for d in self.documents}
        self._bm25 = _BM25Index(corpus_tokens)
        self._dense = _LocalDenseIndex(corpus_tokens)
        self._remote_embeddings: Optional[np.ndarray] = None

    def _compute_kb_version(self) -> str:
        hasher = hashlib.sha256()
        hasher.update(b"msd-kb-v2")
        for p in (self.disease_path, self.advice_path):
            if p.exists():
                hasher.update(p.read_bytes())
        return f"kb-{hasher.hexdigest()[:10]}"

    def _load_diseases(self) -> Tuple[List[Tuple[str, List[str]]], Set[str]]:
        """Read 标准化数据集.xlsx with NO header row so row 1 (酸中毒) is never swallowed."""
        wb = openpyxl.load_workbook(self.disease_path, read_only=True, data_only=True)
        ws = wb.active
        records: List[Tuple[str, List[str]]] = []
        vocab: Set[str] = set()
        for row in ws.iter_rows(values_only=True):
            if not row or not row[0]:
                continue
            name = str(row[0]).strip()
            raw_sym = str(row[1] or "").strip()
            seen: Set[str] = set()
            syms: List[str] = []
            for part in re.split(r"[、,，;；]", raw_sym):
                s = part.strip()
                if s and not s.isdigit() and s not in seen:
                    seen.add(s)
                    syms.append(s)
                    vocab.add(s)
            records.append((name, syms))
        wb.close()
        return records, vocab

    def _load_advice(self) -> Dict[str, Tuple[str, str]]:
        """Read 科室_就诊建议.xlsx with header row (deduplicating disease names)."""
        advice_map: Dict[str, Tuple[str, str]] = {}
        if not self.advice_path.exists():
            return advice_map
        wb = openpyxl.load_workbook(self.advice_path, read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        wb.close()
        if not rows:
            return advice_map
        for row in rows[1:]:
            if not row or not row[0]:
                continue
            dname = str(row[0]).strip()
            dept = str(row[1] or DEFAULT_DEPARTMENT).strip() or DEFAULT_DEPARTMENT
            adv = str(row[2] or DEFAULT_ADVICE).strip() or DEFAULT_ADVICE
            if dname not in advice_map:
                advice_map[dname] = (dept, adv)
        return advice_map

    def _symptom_idf(self, symptom: str) -> float:
        df = self.symptom_df.get(symptom, 0)
        return math.log(1.0 + (len(self.documents) + 1.0) / (df + 1.0))

    def _fetch_remote_embedding(self, text: str) -> Optional[np.ndarray]:
        if not (self.embedding_api_key and self.embedding_base_url and self.embedding_model):
            return None
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(
                    f"{self.embedding_base_url}/embeddings",
                    headers={"Authorization": f"Bearer {self.embedding_api_key}"},
                    json={"model": self.embedding_model, "input": text},
                )
                resp.raise_for_status()
                vec = np.array(resp.json()["data"][0]["embedding"], dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                return vec / norm if norm > 0 else None
        except Exception:
            return None

    def search(
        self,
        confirmed_symptoms: Sequence[str] = (),
        denied_symptoms: Sequence[str] = (),
        query: str = "",
        top_k: int = 5,
        candidate_pool: int = 30,
        rrf_k: int = 60,
    ) -> Tuple[List[RetrievalEvidence], Dict[str, object]]:
        """Hybrid RAG search (BM25 + Dense Vector + RRF) followed by medical feature reranking."""
        confirmed_list = list(dict.fromkeys(s for s in confirmed_symptoms if s))
        denied_set = {s for s in denied_symptoms if s}

        query_parts = [query.strip()] if query.strip() else []
        query_parts.extend(confirmed_list)
        # Mild synonym expansion for better sparse/dense recall
        for sym in confirmed_list:
            query_parts.extend(self.lexicon.expand_synonyms(sym)[:2])
        query_text = " ".join(query_parts).strip()

        if not query_text:
            return [], {"retriever": "hybrid_bm25_tfidf_rrf", "pool_size": 0, "kb_version": self.kb_version}

        query_tokens = _tokenize_zh(query_text)
        sparse_scores = self._bm25.search(query_tokens)
        dense_scores = self._dense.search(query_tokens)

        n_docs = len(self.documents)
        sparse_order = np.argsort(-sparse_scores)
        dense_order = np.argsort(-dense_scores)

        sparse_ranks: Dict[int, int] = {}
        for rank, doc_idx in enumerate(sparse_order[:candidate_pool], start=1):
            if sparse_scores[doc_idx] > 0:
                sparse_ranks[int(doc_idx)] = rank

        dense_ranks: Dict[int, int] = {}
        for rank, doc_idx in enumerate(dense_order[:candidate_pool], start=1):
            if dense_scores[doc_idx] > 0:
                dense_ranks[int(doc_idx)] = rank

        # Always include any doc with an exact confirmed symptom hit so reranker never misses it
        candidate_indices: Set[int] = set(sparse_ranks.keys()) | set(dense_ranks.keys())
        if confirmed_list:
            confirmed_set = set(confirmed_list)
            for idx, doc in enumerate(self.documents):
                if confirmed_set.intersection(doc.symptoms):
                    candidate_indices.add(idx)

        if not candidate_indices:
            return [], {"retriever": "hybrid_bm25_tfidf_rrf", "pool_size": 0, "kb_version": self.kb_version}

        # Compute max query importance/IDF denominator for calibrated match percentage
        total_conf_idf = sum(self._symptom_idf(s) for s in confirmed_list) or 1.0
        total_conf_rf = sum(self.lexicon.get_weight(s) for s in confirmed_list) or 1.0

        rrf_scores: Dict[int, float] = {}
        for idx in candidate_indices:
            s_part = (1.0 / (rrf_k + sparse_ranks[idx])) if idx in sparse_ranks else 0.0
            d_part = (1.0 / (rrf_k + dense_ranks[idx])) if idx in dense_ranks else 0.0
            rrf_scores[idx] = s_part + d_part

        max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0
        if max_rrf <= 0:
            max_rrf = 1.0

        pre_rerank_top = [
            self.documents[idx].disease_name
            for idx in sorted(candidate_indices, key=lambda i: -rrf_scores[i])[:5]
        ]

        results: List[RetrievalEvidence] = []
        confirmed_set = set(confirmed_list)

        for idx in candidate_indices:
            doc = self.documents[idx]
            doc_sym_set = set(doc.symptoms)
            matched = [s for s in confirmed_list if s in doc_sym_set]
            denied_hits = [s for s in denied_set if s in doc_sym_set]
            remaining = [
                s for s in doc.symptoms if s not in confirmed_set and s not in denied_set
            ]

            rrf_norm = rrf_scores[idx] / max_rrf
            if confirmed_list:
                # IDF-weighted recall of user's confirmed symptoms
                idf_recall = sum(self._symptom_idf(s) for s in matched) / total_conf_idf
                # RF importance-weighted coverage of confirmed symptoms
                rf_recall = sum(self.lexicon.get_weight(s) for s in matched) / total_conf_rf
                # Disease precision (penalize overly generic diseases listing 20 unrelated symptoms)
                precision = len(matched) / max(len(doc.symptoms), 1)
                # Denied symptom penalty
                denied_penalty = 0.22 * sum(self._symptom_idf(s) for s in denied_hits) / total_conf_idf
                # Direct disease name mention bonus
                name_bonus = 0.35 if doc.disease_name in query else 0.0

                rerank = (
                    0.42 * idf_recall
                    + 0.22 * rf_recall
                    + 0.18 * rrf_norm
                    + 0.18 * math.sqrt(precision)
                    + name_bonus
                    - denied_penalty
                )
                match_pct = max(
                    0.0,
                    min(99.0, (0.60 * idf_recall + 0.25 * math.sqrt(precision) + 0.15 * rrf_norm - 0.15 * len(denied_hits)) * 100.0),
                )
            else:
                name_bonus = 0.40 if doc.disease_name in query else 0.0
                rerank = rrf_norm + name_bonus
                match_pct = max(0.0, min(95.0, rrf_norm * 75.0))

            results.append(
                RetrievalEvidence(
                    doc_id=doc.doc_id,
                    disease_name=doc.disease_name,
                    department=doc.department,
                    advice=doc.advice,
                    source_file=doc.source_file,
                    matched_symptoms=matched,
                    denied_conflicts=denied_hits,
                    remaining_symptoms=remaining,
                    symptom_count=len(doc.symptoms),
                    sparse_rank=sparse_ranks.get(idx),
                    dense_rank=dense_ranks.get(idx),
                    sparse_score=float(sparse_scores[idx]),
                    dense_score=float(dense_scores[idx]),
                    rrf_score=float(rrf_scores[idx]),
                    rerank_score=float(rerank),
                    match_percentage=float(match_pct),
                )
            )

        results.sort(key=lambda r: (-r.rerank_score, -len(r.matched_symptoms), r.symptom_count, r.doc_id))
        top_results = results[:top_k]

        debug_info: Dict[str, object] = {
            "kb_version": self.kb_version,
            "retriever": "hybrid_bm25_tfidf_rrf",
            "reranker": "medical_idf_rf_denied_penalty",
            "pool_size": len(candidate_indices),
            "pre_rerank_top5": pre_rerank_top,
            "post_rerank_top5": [r.disease_name for r in top_results[:5]],
        }
        return top_results, debug_info

    def select_discriminative_symptom(
        self,
        candidates: Sequence[RetrievalEvidence],
        confirmed_symptoms: Sequence[str],
        denied_symptoms: Sequence[str],
        asked_symptoms: Sequence[str] = (),
    ) -> Optional[Dict[str, object]]:
        """Choose the follow-up symptom with best split balance & clinical importance."""
        pool = list(candidates[:10])
        if len(pool) <= 1:
            return None

        excluded = set(confirmed_symptoms) | set(denied_symptoms) | set(asked_symptoms) | _NON_DISCRIMINATIVE
        n = len(pool)
        doc_freq: Counter[str] = Counter()
        for cand in pool:
            doc = self.doc_by_id.get(cand.doc_id)
            if not doc:
                continue
            for s in set(doc.symptoms):
                if s not in excluded:
                    doc_freq[s] += 1

        if not doc_freq:
            return None

        best_sym = None
        best_score = -1.0
        best_count = 0

        for sym, count in doc_freq.items():
            # Skip symptoms present in all top candidates (zero discriminative gain)
            if count >= n or count <= 0:
                continue
            p = count / n
            # Entropy / split balance peak at p = 0.5
            entropy = -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
            rf_boost = 1.0 + min(self.lexicon.get_weight(sym) * 80.0, 0.8)
            idf_boost = 1.0 + min(self._symptom_idf(sym) / 6.0, 0.5)
            # Slight preference for symptoms present in top-2 candidates to confirm fast
            top_bonus = 0.0
            for rank_idx, cand in enumerate(pool[:3]):
                doc = self.doc_by_id.get(cand.doc_id)
                if doc and sym in doc.symptoms:
                    top_bonus += 0.25 if rank_idx == 0 else 0.12
            score = entropy * rf_boost * idf_boost + top_bonus
            if score > best_score:
                best_score = score
                best_sym = sym
                best_count = count

        if not best_sym:
            return None

        explanation = self.lexicon.explain(best_sym)
        return {
            "symptom": best_sym,
            "explanation": explanation,
            "question": f"请问您最近是否有「{best_sym}」？（{explanation}）",
            "candidate_coverage": f"{best_count}/{n}",
            "info_gain_score": round(best_score, 4),
        }
