"""Deterministic, transparent resume-to-JD matching and scoring.

The LLM is never asked for a score. All numbers here come from Python:
rapidfuzz string matching for skills/tools and TF-IDF cosine similarity
for responsibilities. Scores are local estimates, not official ATS scores.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, Optional

from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import DEFAULT_WEIGHTS, SCORE_DISCLAIMER, WEIGHT_LABELS
from src.latex_text import normalize_plain_text
from src.schemas import JDAnalysis, Profile, RequirementMatch, ScoreBreakdown

_EXACT_THRESHOLD = 88.0
_EQUIVALENT_THRESHOLD = 72.0
_RELATED_THRESHOLD = 50.0

_SYNONYMS = {
    "postgres": "postgresql", "postgresql": "postgres",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn",
    "tf": "tensorflow", "pytorch": "pytorch",
    "js": "javascript", "ml": "machine learning", "ai": "artificial intelligence",
    "llm": "large language model", "gen ai": "generative ai", "genai": "generative ai",
    "rest": "rest api", "api": "rest api",
    "nosql": "mongodb", "vector db": "chromadb",
    "ci cd": "ci/cd", "devops": "docker",
    "pandas": "pandas", "np": "numpy",
    "xgboost": "xgboost", "xgb": "xgboost",
    "deeplearning": "deep learning", "mlops": "model deployment",
    "nlp": "natural language processing",
    "react": "javascript", "node": "javascript",
    "spark": "pyspark",
}

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "with", "on", "at",
    "is", "are", "be", "as", "by", "that", "this", "it", "its", "you", "your",
    "we", "our", "will", "should", "must", "can", "have", "has", "from", "into",
    "strong", "good", "experience", "ability", "skills", "knowledge", "proficiency",
    "working", "related", "field", "years", "year", "plus", "etc", "such",
}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9+#./-]+", normalize_plain_text(text).lower()) if t not in _STOPWORDS and len(t) > 1}


def _expand_synonyms(term: str) -> list[str]:
    base = term.strip().lower()
    out = [base]
    for src, dst in _SYNONYMS.items():
        if base == src or base == dst:
            out.extend([src, dst])
    # word-level synonym pass
    for word in base.split():
        if word in _SYNONYMS:
            out.append(_SYNONYMS[word])
    return list(dict.fromkeys(out))


def _best_score(needle: str, haystack_terms: Iterable[str]) -> tuple[float, str]:
    """Best fuzzy score of `needle` against any candidate term."""
    best, best_term = 0.0, ""
    needle_norm = normalize_plain_text(needle).strip().lower()
    variants = _expand_synonyms(needle)
    for term in haystack_terms:
        term_norm = normalize_plain_text(term).strip().lower()
        if not term_norm:
            continue
        for variant in variants:
            if variant and variant in term_norm:
                score = 100.0
            else:
                score = fuzz.token_set_ratio(variant, term_norm)
            if score > best:
                best, best_term = score, term
    return best, best_term


def _classify(score: float, exact_only: bool = False) -> str:
    if score >= _EXACT_THRESHOLD:
        return "exact"
    if score >= _EQUIVALENT_THRESHOLD:
        return "equivalent"
    if score >= _RELATED_THRESHOLD:
        return "related"
    return "missing"


def _match_value(status: str) -> float:
    return {"exact": 1.0, "equivalent": 0.85, "related": 0.4, "missing": 0.0}[status]


class Matcher:
    """Scores a structured Profile against a JDAnalysis."""

    def __init__(self, profile: Profile, jd: JDAnalysis, weights: Optional[dict] = None):
        self.profile = profile
        self.jd = jd
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self._skill_names = self._collect_skill_names()
        self._corpus = self._collect_corpus()
        self._resume_bullets = [b for job in profile.experience for b in job.bullets]
        self._skill_text = " ".join(self._skill_names).lower()
        self._all_text = "\n".join([self._corpus, self._skill_text]).lower()
        self._jd_keyword_hits = self._keyword_hits()

    # ---------- corpus helpers ----------

    def _collect_skill_names(self) -> list[str]:
        names: list[str] = []
        for cat in self.profile.skills:
            for group in cat.groups:
                names.extend(group)
        for skill in self.profile.user_skills:
            names.append(skill.name)
        return names

    def _collect_corpus(self) -> str:
        parts = [self.profile.name]
        for job in self.profile.experience:
            parts.extend([job.company, job.title, job.dates, job.location, *job.bullets])
        for edu in self.profile.education:
            parts.extend([edu.school, edu.degree])
        return "\n".join(parts)

    def _keyword_hits(self) -> dict[str, bool]:
        hits: dict[str, bool] = {}
        for kw in self.jd.ats_keywords:
            kw_norm = normalize_plain_text(kw).strip().lower()
            if not kw_norm:
                continue
            hits[kw_norm] = kw_norm in self._all_text or any(
                fuzz.partial_ratio(kw_norm, tok) >= 90 for tok in _tokens(self._all_text)
            )
        return hits

    # ---------- component scoring ----------

    def _match_terms(self, terms: list[str]) -> list[RequirementMatch]:
        results: list[RequirementMatch] = []
        for term in terms:
            term = (term or "").strip()
            if not term:
                continue
            score, evidence = _best_score(term, self._skill_names + [b for b in self._resume_bullets])
            # also check whole-corpus substring for multi-word phrases
            low = normalize_plain_text(term).lower()
            if low and low in self._all_text:
                score = max(score, 95.0)
                evidence = f"Found verbatim in resume: '{term}'"
            status = _classify(score)
            results.append(
                RequirementMatch(
                    requirement=term,
                    status=status,  # type: ignore[arg-type]
                    score=round(score, 1),
                    evidence=evidence or "No supporting evidence found in the master profile.",
                    counts_as_met=status in {"exact", "equivalent"},
                )
            )
        return results

    def _responsibility_matches(self) -> list[RequirementMatch]:
        if not self.jd.responsibilities:
            return []
        docs = [normalize_plain_text(r) for r in self.jd.responsibilities]
        bullets = [normalize_plain_text(b) for b in self._resume_bullets]
        if not bullets:
            return [
                RequirementMatch(requirement=r, status="missing", score=0.0,
                                 evidence="No experience bullets available.", counts_as_met=False)
                for r in self.jd.responsibilities
            ]
        try:
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            matrix = vectorizer.fit_transform(docs + bullets)
            jd_vecs = matrix[: len(docs)]
            bullet_vecs = matrix[len(docs) :]
            import numpy as np

            sims = (jd_vecs @ bullet_vecs.T).toarray()
        except ValueError:
            sims = np.zeros((len(docs), len(bullets)))
        # token-overlap coverage: fraction of each responsibility's content
        # tokens that appear in its closest bullet (catches keyword reuse that
        # raw cosine similarity undervalues for short bullets).
        resp_tokens = [_tokens(r) for r in self.jd.responsibilities]
        bullet_token_sets = [_tokens(b) for b in self._resume_bullets]
        out: list[RequirementMatch] = []
        for i, resp in enumerate(self.jd.responsibilities):
            best_idx = int(sims[i].argmax()) if sims.size else 0
            sim = float(sims[i, best_idx]) if sims.size else 0.0
            cosine_pct = min(100.0, sim * 100.0)
            toks = resp_tokens[i]
            overlap_pct = 0.0
            if toks:
                overlap_pct = 100.0 * max(
                    len(toks & bt) / len(toks) for bt in bullet_token_sets
                ) if bullet_token_sets else 0.0
            pct = max(cosine_pct, overlap_pct)
            status = "exact" if pct >= 55 else "equivalent" if pct >= 40 else "related" if pct >= 22 else "missing"
            out.append(
                RequirementMatch(
                    requirement=resp[:200],
                    status=status,  # type: ignore[arg-type]
                    score=round(pct, 1),
                    evidence=f"Closest bullet (similarity {pct:.0f}%): {self._resume_bullets[best_idx][:160]}" if bullets else "",
                    counts_as_met=status in {"exact", "equivalent"},
                )
            )
        return out

    def _experience_component(self) -> float:
        """Relevant experience: JD keyword coverage inside experience bullets + years sanity."""
        exp_text = "\n".join(
            b for job in self.profile.experience for b in [job.title, *job.bullets]
        ).lower()
        jd_terms = [t for t in (self.jd.required_skills + self.jd.tools_and_technologies) if t]
        if not jd_terms:
            return 0.5
        hits = 0
        for term in jd_terms:
            low = normalize_plain_text(term).lower()
            if low and low in exp_text:
                hits += 1
                continue
            toks = _tokens(low)
            if toks and sum(1 for t in toks if t in exp_text) / len(toks) >= 0.6:
                hits += 1
        coverage = hits / len(jd_terms)
        # years check: if JD wants N years and profile shows >=1 job with dates, mild bonus already in coverage
        return coverage

    def _education_component(self) -> float:
        if not self.jd.education_requirements:
            return 1.0 if self.profile.education else 0.5
        edu_text = " ".join(e.degree + " " + e.school for e in self.profile.education).lower()
        req_text = " ".join(self.jd.education_requirements).lower()
        req_toks = _tokens(req_text) - {"bachelor", "master", "degree", "engineering", "b.tech", "b.e", "m.tech", "phd", "bachelor's", "master's", "related", "field"}
        if not req_toks:
            return 1.0 if self.profile.education else 0.0
        hits = sum(1 for t in req_toks if t in edu_text)
        if hits:
            return hits / len(req_toks)
        # partial credit: candidate holds a bachelor-level degree and the JD
        # asks for a bachelor-level degree in a related field
        has_bachelor = any("bachelor" in e.degree.lower() or "b.tech" in e.degree.lower() or "b.e" in e.degree.lower() for e in self.profile.education)
        wants_bachelor = "bachelor" in req_text or "b.tech" in req_text or "undergraduate" in req_text
        return 0.5 if has_bachelor and wants_bachelor else 0.0

    # ---------- public API ----------

    def score(self) -> ScoreBreakdown:
        required = self._match_terms(self.jd.required_skills)
        preferred = self._match_terms(self.jd.preferred_skills)
        tools = self._match_terms(self.jd.tools_and_technologies)
        responsibilities = self._responsibility_matches()

        def component(matches: list[RequirementMatch]) -> float:
            if not matches:
                return 0.5  # neutral when JD is silent
            return sum(_match_value(m.status) for m in matches) / len(matches)

        components = {
            "required_skills": component(required),
            "responsibilities": component(responsibilities),
            "relevant_experience": self._experience_component(),
            "tools": component(tools),
            "education": self._education_component(),
        }
        total = sum(self.weights.get(k, 0.0) * v for k, v in components.items())
        total = max(0.0, min(100.0, total * 100.0))

        keyword_hits = self._jd_keyword_hits
        covered = sum(1 for v in keyword_hits.values() if v)
        total_kw = len(keyword_hits)
        keyword_coverage = {
            "total": total_kw,
            "covered": covered,
            "ratio": round(covered / total_kw, 3) if total_kw else None,
            "missing": [k for k, v in keyword_hits.items() if not v],
        }

        missing_mandatory = [m.requirement for m in required if m.status == "missing"]
        missing_mandatory += [m.requirement for m in responsibilities if m.status == "missing"]

        return ScoreBreakdown(
            score=round(total, 1),
            weights_used=self.weights,
            components={k: round(v * 100.0, 1) for k, v in components.items()},
            required_skills=required,
            preferred_skills=preferred,
            tools=tools,
            responsibilities=responsibilities,
            mandatory=[RequirementMatch(requirement=m, status="missing", score=0.0,
                                        evidence="", counts_as_met=False) for m in []],
            missing_mandatory=sorted(set(missing_mandatory)),
            keyword_coverage=keyword_coverage,
            methodology=(
                "Deterministic local scoring. Required skills/tools: fuzzy match (rapidfuzz) of each JD "
                "term against resume skills and bullets (exact>=88, equivalent>=72, related>=50). "
                "Responsibilities: TF-IDF cosine similarity against experience bullets. "
                "Weights: " + ", ".join(f"{WEIGHT_LABELS.get(k, k)} {self.weights.get(k, 0):.0%}" for k in self.weights) + ". "
                + SCORE_DISCLAIMER
            ),
        )


def unsupported_claims(tailored_bullets: list[str], master_profile: Profile) -> list[str]:
    """Flag rewritten bullets that introduce terms absent from the master profile."""
    master_tokens = _tokens("\n".join([b for j in master_profile.experience for b in j.bullets] + master_profile_corpus_skills(master_profile)))
    flagged: list[str] = []
    for bullet in tailored_bullets:
        new_tokens = _tokens(bullet) - master_tokens - _STOPWORDS
        # ignore common english words already filtered; flag suspicious tech-like tokens
        suspicious = [t for t in new_tokens if len(t) > 3 and not t.isdigit()]
        # heuristic: only flag if the bullet introduces a token that looks like a named tool
        if suspicious:
            # check token isn't just a re-inflection; require it not appear anywhere in master corpus
            master_corpus = " ".join(master_tokens)
            unknown = [t for t in suspicious if t not in master_corpus]
            # whitelist common resume verbs/adjectives
            benign = {"developed", "developing", "improved", "improve", "designed", "designing",
                      "implemented", "implementing", "built", "building", "created", "creating",
                      "deployed", "deploying", "supported", "supporting", "automated", "automating",
                      "leveraged", "leveraging", "utilized", "utilizing", "optimized", "optimizing",
                      "enhanced", "enhancing", "ensured", "ensuring", "collaborated", "collaborating",
                      "translated", "translating", "conducted", "conducting", "performed", "performing",
                      "assisted", "assisting", "delivered", "delivering", "maintained", "maintaining",
                      "scaled", "scaling", "streamlined", "streamlining", "reduced", "reducing",
                      "increased", "increasing", "achieved", "achieving", "resulting", "enabling",
                      "driven", "driving", "across", "within", "using", "based", "through", "towards"}
            unknown = [t for t in unknown if t not in benign]
            if unknown:
                flagged.append(f"{bullet[:120]}... [unverified terms: {', '.join(sorted(unknown)[:8])}]")
    return flagged


def master_profile_corpus_skills(profile: Profile) -> list[str]:
    names: list[str] = []
    for cat in profile.skills:
        names.append(cat.category)
        for group in cat.groups:
            names.extend(group)
    return names
