"""Symptom lexicon loading, negation-aware extraction, and normalization."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

_CLAUSE_SPLIT_RE = re.compile(r"[，,。；;！？!?\n]+")
_NEGATION_RE = re.compile(r"(?:没有|并没有|并未|从未|无明显|不伴有|没出现|未出现|不是|没有出现|无|没|不)\s*$")
_IGNORE_STANDARD_TOKENS = {"(MODS)", "Motion", "Repetitive", "Syndrome", "不明确", "不规则", "不适"}


@dataclass(frozen=True)
class SymptomMatch:
    raw: str
    normalized: str
    match_type: str  # exact | alias
    negated: bool
    confidence: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "raw": self.raw,
            "normalized": self.normalized,
            "match_type": self.match_type,
            "negated": self.negated,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class ExtractionResult:
    confirmed: List[str] = field(default_factory=list)
    denied: List[str] = field(default_factory=list)
    matches: List[SymptomMatch] = field(default_factory=list)
    unmapped_tokens: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "confirmed": list(self.confirmed),
            "denied": list(self.denied),
            "matches": [m.to_dict() for m in self.matches],
            "unmapped_tokens": list(self.unmapped_tokens),
        }


class SymptomLexicon:
    """Loads medical symptom vocabulary, synonyms, colloquial explanations, and RF weights."""

    def __init__(
        self,
        data_dir: Path,
        processed_dir: Path,
        standard_vocab: Optional[Iterable[str]] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.processed_dir = Path(processed_dir)

        lexicon_path = self.data_dir / "symptom_lexicon.json"
        if not lexicon_path.exists():
            raise FileNotFoundError(f"Missing lexicon file: {lexicon_path}")

        raw_lex = json.loads(lexicon_path.read_text(encoding="utf-8"))
        self.explanations: Dict[str, str] = dict(raw_lex.get("explanations", {}))
        self.synonyms: Dict[str, List[str]] = {
            k: list(v) for k, v in raw_lex.get("synonyms", {}).items()
        }
        self.alias_to_standard: Dict[str, str] = dict(raw_lex.get("alias_to_standard", {}))

        # Standard vocabulary comes from actual KB rows when provided
        if standard_vocab is not None:
            self.standard_vocab: Set[str] = {s.strip() for s in standard_vocab if s.strip()}
        else:
            self.standard_vocab = set(self.synonyms.keys()) | set(self.explanations.keys())

        # Remove aliases targeting non-existent terms when we know the real KB vocab
        self.alias_to_standard = {
            alias: std
            for alias, std in self.alias_to_standard.items()
            if alias.strip() and std in self.standard_vocab
        }

        self.weights: Dict[str, float] = self._load_importance_weights()
        self._lookup_terms: List[Tuple[str, str, str]] = self._build_lookup_terms()

    def _load_importance_weights(self) -> Dict[str, float]:
        weights: Dict[str, float] = {}
        csv_path = self.processed_dir / "symptom_importance_scores.csv"
        if not csv_path.exists():
            return weights
        with csv_path.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                sym = (row.get("symptom") or "").strip()
                if not sym or sym in _IGNORE_STANDARD_TOKENS:
                    continue
                if sym not in self.standard_vocab:
                    continue
                try:
                    weights[sym] = float(row.get("importance") or 0.0)
                except ValueError:
                    continue
        return weights

    def _build_lookup_terms(self) -> List[Tuple[str, str, str]]:
        """Build longest-first (surface_form, normalized_symptom, match_type) lookup list."""
        entries: Dict[str, Tuple[str, str]] = {}

        for std in self.standard_vocab:
            if std in _IGNORE_STANDARD_TOKENS or len(std) < 2:
                continue
            entries[std] = (std, "exact")

        # Explicit alias_to_standard mappings override only non-standard forms
        # except intentional remaps like 头晕 -> 眩晕 if already placed in alias_to_standard
        for alias, std in self.alias_to_standard.items():
            if len(alias) < 2 or std not in self.standard_vocab:
                continue
            if alias in entries and alias in self.standard_vocab:
                # Prefer canonical exact match unless alias is a well-known colloquial remap
                if alias not in {"头晕", "喉咙痛"}:
                    continue
            entries[alias] = (std, "alias")

        return sorted(
            ((surface, norm, kind) for surface, (norm, kind) in entries.items()),
            key=lambda item: (-len(item[0]), 0 if item[2] == "exact" else 1, item[0]),
        )

    def get_weight(self, symptom: str) -> float:
        return self.weights.get(symptom, 0.0005)

    def explain(self, symptom: str) -> str:
        if symptom in self.explanations:
            return self.explanations[symptom]
        for std, syns in self.synonyms.items():
            if symptom in syns and std in self.explanations:
                return self.explanations[std]
        return f"{symptom}：是否出现与该表现相关的身体不适或异常？"

    def expand_synonyms(self, symptom: str) -> List[str]:
        return self.synonyms.get(symptom, [])

    def extract_symptoms(self, text: str) -> ExtractionResult:
        """Extract standard symptoms with longest-match span tracking and negation detection."""
        if not text or not text.strip():
            return ExtractionResult()

        confirmed: List[str] = []
        denied: List[str] = []
        matches: List[SymptomMatch] = []
        unmapped_tokens: List[str] = []

        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
        for clause in clauses:
            occupied: List[bool] = [False] * len(clause)
            clause_matched = False

            for surface, normalized, match_type in self._lookup_terms:
                start = 0
                while True:
                    idx = clause.find(surface, start)
                    if idx == -1:
                        break
                    end = idx + len(surface)
                    start = idx + 1
                    if any(occupied[idx:end]):
                        continue

                    # Mark span as consumed so shorter substrings (e.g. 疼痛 inside 上腹痛) don't double-match
                    for pos in range(idx, end):
                        occupied[pos] = True

                    # Detect local negation immediately preceding the symptom mention
                    lookback = clause[max(0, idx - 6) : idx]
                    negated = bool(_NEGATION_RE.search(lookback))

                    # Also handle list-level negation like "没有发热和咳嗽" / "无发热、咳嗽"
                    if not negated:
                        prefix_before_conj = re.search(
                            r"(?:没有|无|不伴有|未见|并未)[^，,。；;]{1,12}(?:和|与|或|、|以及)\s*$",
                            clause[:idx],
                        )
                        if prefix_before_conj:
                            negated = True

                    confidence = 1.0 if match_type == "exact" else 0.88
                    matches.append(
                        SymptomMatch(
                            raw=surface,
                            normalized=normalized,
                            match_type=match_type,
                            negated=negated,
                            confidence=confidence,
                        )
                    )
                    clause_matched = True

                    if negated:
                        if normalized not in denied:
                            denied.append(normalized)
                        if normalized in confirmed:
                            confirmed.remove(normalized)
                    else:
                        if normalized not in confirmed and normalized not in denied:
                            confirmed.append(normalized)

            if not clause_matched:
                cleaned = re.sub(r"[\s0-9A-Za-z\[\]_]+", "", clause)
                if len(cleaned) >= 2:
                    unmapped_tokens.append(clause)

        return ExtractionResult(
            confirmed=confirmed,
            denied=denied,
            matches=matches,
            unmapped_tokens=unmapped_tokens,
        )
