"""Reports: change log Markdown, interview prep Markdown, match report JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from src.config import PROMPT_DIR
from src.latex_text import normalize_plain_text
from src.ollama_client import OllamaClient, extract_json_object
from src.schemas import ChangeEntry, JDAnalysis, Profile, ScoreBreakdown


def changes_to_markdown(
    changes: list[ChangeEntry],
    jd: JDAnalysis,
    original_score: ScoreBreakdown,
    tailored_score: ScoreBreakdown,
) -> str:
    lines = [
        "# Resume Change Log",
        "",
        f"- Job: {jd.job_title or 'N/A'} @ {jd.company_name or 'N/A'}",
        f"- Original match score: **{original_score.score}%**",
        f"- Tailored match score: **{tailored_score.score}%**",
        "",
        "## Score breakdown",
        "",
        "| Component | Original | Tailored |",
        "|---|---|---|",
    ]
    for key, label in original_score.weights_used.items():
        orig = original_score.components.get(key, 0.0)
        tail = tailored_score.components.get(key, 0.0)
        lines.append(f"| {key} | {orig:.1f}% | {tail:.1f}% |")
    lines += ["", original_score.methodology, ""]

    substantive = [c for c in changes if c.kind == "bullet_rewrite" and normalize_plain_text(c.original) != normalize_plain_text(c.updated)]
    warnings = [c for c in changes if c.kind == "unsupported_claim_warning"]
    skill_notes = [c for c in changes if c.kind == "skill_reorder"]

    lines += ["## Bullet changes", ""]
    if not substantive:
        lines.append("No bullet text was changed. (The optimizer kept every original bullet.)")
    for i, c in enumerate(substantive, 1):
        lines += [
            f"### Change {i} — {c.company}",
            "",
            f"- **Original:** {c.original}",
            f"- **Updated:** {c.updated}",
            f"- **Reason:** {c.reason or 'Wording clarified for JD alignment.'}",
            f"- **JD requirement addressed:** {c.jd_requirement or 'General relevance'}",
            f"- **Keywords added:** {', '.join(c.keywords_added) if c.keywords_added else 'none'}",
            f"- **Keywords removed:** {', '.join(c.keywords_removed) if c.keywords_removed else 'none'}",
            f"- **Supported by master profile:** {'yes' if c.supported_by_master_profile else 'NO — review'}",
            f"- **Confidence:** {c.confidence:.0%}",
            "",
        ]

    if skill_notes:
        lines += ["## Skill ordering", ""]
        for c in skill_notes:
            lines.append(f"- {c.reason}")
        lines.append("")

    if warnings:
        lines += ["## Unsupported claim warnings", ""]
        for c in warnings:
            lines.append(f"- {c.reason}")
        lines.append("")

    lines += [
        "## Missing requirements (not fabricated)",
        "",
    ]
    missing = tailored_score.missing_mandatory or original_score.missing_mandatory
    if missing:
        for m in sorted(set(missing)):
            lines.append(f"- {m}")
    else:
        lines.append("- None detected.")
    lines.append("")
    return "\n".join(lines)


def match_report_json(
    jd: JDAnalysis,
    original: ScoreBreakdown,
    tailored: ScoreBreakdown,
    changes: list[ChangeEntry],
    meta: Optional[dict] = None,
) -> str:
    payload = {
        "job": jd.model_dump(),
        "original_score": original.model_dump(),
        "tailored_score": tailored.model_dump(),
        "changes": [c.model_dump() for c in changes],
        "meta": meta or {},
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def interview_prep_markdown(
    profile: Profile,
    jd: JDAnalysis,
    changes: list[ChangeEntry],
    client: Optional[OllamaClient] = None,
) -> str:
    """Generate interview prep notes via the local model; degrade gracefully."""
    bullets = [
        {"company": c.company, "original": c.original, "updated": c.updated,
         "jd_requirement": c.jd_requirement}
        for c in changes if c.kind == "bullet_rewrite" and c.updated
    ]
    if not bullets:
        bullets = [
            {"company": j.company, "original": b, "updated": b, "jd_requirement": ""}
            for j in profile.experience for b in j.bullets
        ]
    payload = json.dumps({
        "job_title": jd.job_title,
        "company": jd.company_name,
        "required_skills": jd.required_skills,
        "responsibilities": jd.responsibilities[:8],
        "bullets": bullets[:12],
    })
    try:
        client = client or OllamaClient(timeout=1500)
        prompt = (PROMPT_DIR / "interview_preparation.txt").read_text(encoding="utf-8")
        raw = client.chat(
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": payload},
            ],
            json_mode=False,
            temperature=0.3,
            num_predict=1800,
        )
        return raw.strip() + "\n"
    except Exception as exc:
        # Deterministic fallback: list concepts per bullet without inventing detail.
        lines = [
            "# Interview Preparation",
            "",
            f"_LLM generation unavailable ({type(exc).__name__}). Showing verified bullets only._",
            "",
        ]
        for b in bullets[:15]:
            lines += [
                f"## {b['company']} — bullet",
                "",
                f"> {b['updated']}",
                "",
                "- **Concept to understand:** the technique named in this bullet.",
                "- **Likely questions:** how it was implemented, why it was chosen, measurable outcomes.",
                "- Preparation required — implementation details not available in master profile.",
                "",
            ]
        return "\n".join(lines)
