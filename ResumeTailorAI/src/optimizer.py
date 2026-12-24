"""Tailor resume content against a JD using the local LLM — with verification.

The LLM only rewrites bullet wording and ranks skills. Every suggestion is
checked against the master profile before it is accepted; unsupported
rewrites are rejected and the original bullet is kept.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from src.config import PROMPT_DIR
from src.latex_text import normalize_plain_text, sanitize_model_text
from src.matcher import master_profile_corpus_skills, unsupported_claims
from src.ollama_client import OllamaClient, extract_json_object
from src.resume_parser import profile_corpus
from src.schemas import ChangeEntry, JDAnalysis, Profile


def _load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


@dataclass
class OptimizedResume:
    profile: Profile                      # copy with rewritten bullets / reordered skills
    changes: list[ChangeEntry] = field(default_factory=list)
    rejected_rewrites: list[str] = field(default_factory=list)
    skill_order_notes: list[str] = field(default_factory=list)


def _jd_relevance(term: str, jd: JDAnalysis) -> float:
    """0..1 relevance of a resume skill term to the JD."""
    low = normalize_plain_text(term).strip().lower()
    if not low:
        return 0.0
    jd_terms = [normalize_plain_text(t).lower() for t in (
        jd.required_skills + jd.preferred_skills + jd.tools_and_technologies + jd.ats_keywords
    ) if t]
    best = 0.0
    low_tokens = set(low.split())
    for jt in jd_terms:
        jt_tokens = set(jt.split())
        if len(low) >= 2 and low in jt:
            best = max(best, 1.0)
        elif jt and jt in low:
            best = max(best, 0.9)
        elif low_tokens & jt_tokens:
            shared = low_tokens & jt_tokens
            best = max(best, len(shared) / max(len(low_tokens), 1))
    return best


def reorder_skills(profile: Profile, jd: JDAnalysis) -> tuple[Profile, list[str]]:
    """Sort skills inside each category by JD relevance. Returns new profile + notes."""
    notes: list[str] = []
    new_categories = []
    for cat in profile.skills:
        scored: list[tuple[float, str]] = []
        for group in cat.groups:
            for item in group:
                scored.append((_jd_relevance(item, jd), item))
        if not scored:
            new_categories.append(cat)
            continue
        # stable sort: highest relevance first, keep original order on ties
        order = {name: i for i, (_, name) in enumerate(scored)}
        ranked = sorted(scored, key=lambda p: (-p[0], order[p[1]]))
        # regroup into original group sizes to preserve '|' grouping
        new_groups: list[list[str]] = []
        idx = 0
        for group in cat.groups:
            new_groups.append([name for _, name in ranked[idx : idx + len(group)]])
            idx += len(group)
        moved = [name for (rel, name) in ranked if rel > 0][:6]
        if moved:
            notes.append(f"{cat.category.rstrip(':')}: prioritized {', '.join(moved)} for this JD.")
        from src.schemas import SkillCategory

        new_categories.append(SkillCategory(category=cat.category, groups=new_groups))
    new_profile = profile.model_copy(update={"skills": new_categories})
    return new_profile, notes


def _bullet_pairs(profile: Profile) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for job in profile.experience:
        for bullet in job.bullets:
            pairs.append((job.company, bullet))
    return pairs


def _build_rewrite_payload(profile: Profile, jd: JDAnalysis) -> dict:
    bullets = [
        {"company": company, "original": bullet}
        for company, bullet in _bullet_pairs(profile)
    ]
    return {
        "job_description_summary": {
            "title": jd.job_title,
            "company": jd.company_name,
            "required_skills": jd.required_skills,
            "responsibilities": jd.responsibilities[:8],
            "tools": jd.tools_and_technologies,
            "keywords": jd.ats_keywords[:20],
        },
        "candidate_bullets": bullets,
        "candidate_skill_names": master_profile_corpus_skills(profile),
    }


_BATCH_SIZE = 4


def _rewrite_bullets_llm(profile: Profile, jd: JDAnalysis, client: OllamaClient) -> list[dict]:
    """Rewrite bullets in small batches so a 4B local model finishes in time."""
    prompt = _load_prompt("resume_optimization.txt")
    pairs = _bullet_pairs(profile)
    jd_context = _build_rewrite_payload(profile, jd)["job_description_summary"]
    all_items: list[dict] = []
    for start in range(0, len(pairs), _BATCH_SIZE):
        chunk = pairs[start : start + _BATCH_SIZE]
        bullets = [{"company": c, "original": b} for c, b in chunk]
        payload = json.dumps({
            "job_description_summary": jd_context,
            "candidate_bullets": bullets,
            "candidate_skill_names": master_profile_corpus_skills(profile),
        })
        try:
            raw = client.chat(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": payload},
                ],
                json_mode=True,
                temperature=0.2,
                num_predict=1800,
            )
            data = extract_json_object(raw)
        except Exception:
            continue  # failed batch: those bullets keep their original text
        items = data.get("bullets") if isinstance(data, dict) else None
        if isinstance(items, list):
            all_items.extend(i for i in items if isinstance(i, dict))
    if not all_items:
        raise ValueError("LLM did not return any bullet rewrites.")
    return all_items


def _rewrite_bullets_heuristic(profile: Profile, jd: JDAnalysis) -> list[dict]:
    """No-LLM fallback: reorder keywords within bullets is too risky; keep originals."""
    return [
        {"company": c, "original": b, "rewritten": b, "reason": "", "jd_requirement": "", "keywords_added": [], "keywords_removed": []}
        for c, b in _bullet_pairs(profile)
    ]


def _verify_rewrite(original: str, rewritten: str, profile: Profile, jd: JDAnalysis) -> tuple[bool, str]:
    """Accept a rewrite only if it stays faithful to the master profile.

    Rejects when the rewrite smuggles in a JD technology/keyword that has no
    evidence anywhere in the master profile. Ordinary rewording is allowed.
    """
    clean = sanitize_model_text(rewritten).strip()
    if not clean:
        return False, "empty rewrite"
    if len(clean) > len(original) * 2.5 + 120:
        return False, "rewrite is disproportionately longer than the original"

    master_corpus = profile_corpus(profile).lower()
    jd_terms = [
        normalize_plain_text(t).strip().lower()
        for t in (jd.required_skills + jd.preferred_skills + jd.tools_and_technologies + jd.ats_keywords)
        if t and len(t.strip()) > 1
    ]
    for term in jd_terms:
        if term in master_corpus:
            continue  # supported by the master profile already
        # does the rewrite assert this unsupported term?
        if term in clean.lower():
            return False, f"introduces unsupported JD term '{term}'"
        # single-token tech names (e.g. 'kubernetes', 'mlflow')
        if " " not in term and len(term) > 2 and re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", clean.lower()):
            return False, f"introduces unsupported JD term '{term}'"
    return True, ""


def optimize_resume(
    profile: Profile,
    jd: JDAnalysis,
    client: Optional[OllamaClient] = None,
    *,
    use_llm: bool = True,
) -> OptimizedResume:
    """Produce a tailored profile: reordered skills + verified bullet rewrites."""
    reordered, skill_notes = reorder_skills(profile, jd)

    changes: list[ChangeEntry] = []
    rejected: list[str] = []
    new_profile = reordered.model_copy(deep=True)

    rewrite_map: dict[tuple[str, str], dict] = {}
    try:
        if use_llm:
            client = client or OllamaClient()
            items = _rewrite_bullets_llm(reordered, jd, client)
        else:
            items = _rewrite_bullets_heuristic(reordered, jd)
        for item in items:
            if isinstance(item, dict) and item.get("original"):
                rewrite_map[(item.get("company", ""), item["original"])] = item
    except Exception:
        items = _rewrite_bullets_heuristic(reordered, jd)
        for item in items:
            rewrite_map[(item.get("company", ""), item["original"])] = item

    # Apply verified rewrites to the profile's bullets.
    for job in new_profile.experience:
        new_bullets: list[str] = []
        for bullet in job.bullets:
            item = rewrite_map.get((job.company, bullet)) or rewrite_map.get(("", bullet))
            rewritten = (item or {}).get("rewritten", "")
            ok, why = _verify_rewrite(bullet, rewritten, profile, jd) if rewritten else (False, "no rewrite")
            if ok and normalize_plain_text(rewritten) != normalize_plain_text(bullet):
                new_bullets.append(sanitize_model_text(rewritten))
                changes.append(
                    ChangeEntry(
                        kind="bullet_rewrite",
                        company=job.company,
                        original=bullet,
                        updated=sanitize_model_text(rewritten),
                        reason=str((item or {}).get("reason", ""))[:400],
                        jd_requirement=str((item or {}).get("jd_requirement", ""))[:200],
                        keywords_added=[str(k)[:60] for k in (item or {}).get("keywords_added", [])][:10],
                        keywords_removed=[str(k)[:60] for k in (item or {}).get("keywords_removed", [])][:10],
                        supported_by_master_profile=True,
                        confidence=0.7,
                    )
                )
            else:
                if rewritten and not ok:
                    rejected.append(f"{job.company}: {why} — kept original.")
                new_bullets.append(bullet)
        job.bullets = new_bullets

    # Post-check: scan final bullets for unsupported claims and log them.
    final_bullets = [b for job in new_profile.experience for b in job.bullets]
    claims = unsupported_claims(final_bullets, profile)
    for claim in claims:
        changes.append(
            ChangeEntry(
                kind="unsupported_claim_warning",
                reason=claim,
                supported_by_master_profile=False,
                confidence=0.3,
            )
        )

    return OptimizedResume(profile=new_profile, changes=changes,
                           rejected_rewrites=rejected, skill_order_notes=skill_notes)
