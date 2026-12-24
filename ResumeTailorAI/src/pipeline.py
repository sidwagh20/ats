"""End-to-end pipeline: JD -> analysis -> scoring -> optimization -> LaTeX -> PDF -> reports."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.config import MASTER_TEX, OUTPUT_DIR, PROFILE_JSON, USER_SKILLS_JSON
from src.jd_analyzer import analyze_jd
from src.latex_generator import generate_tex
from src.matcher import Matcher
from src.ollama_client import OllamaClient
from src.pdf_compiler import CompileResult, compile_tex, sanitize_filename
from src.reporting import changes_to_markdown, interview_prep_markdown, match_report_json
from src.resume_parser import parse_resume_file
from src.schemas import ChangeEntry, JDAnalysis, Profile, ScoreBreakdown, UserSkill


@dataclass
class PipelineResult:
    ok: bool
    output_dir: Path
    jd: Optional[JDAnalysis] = None
    original_score: Optional[ScoreBreakdown] = None
    tailored_score: Optional[ScoreBreakdown] = None
    compile: Optional[CompileResult] = None
    pdf_path: Optional[Path] = None
    tex_path: Optional[Path] = None
    changes_md_path: Optional[Path] = None
    report_json_path: Optional[Path] = None
    interview_path: Optional[Path] = None
    error: str = ""
    warnings: list[str] = field(default_factory=list)


def load_profile(apply_user_skills: bool = True) -> Profile:
    profile = parse_resume_file(MASTER_TEX)
    if apply_user_skills and USER_SKILLS_JSON.exists():
        try:
            raw = json.loads(USER_SKILLS_JSON.read_text(encoding="utf-8"))
            profile.user_skills = [UserSkill.model_validate(item) for item in raw if isinstance(item, dict)]
        except Exception:
            profile.user_skills = []
    return profile


def output_folder_name(profile: Profile, jd: JDAnalysis) -> str:
    company = jd.company_name or jd.job_title or "application"
    base = sanitize_filename(profile.name).lower().replace(" ", "_")
    company_slug = sanitize_filename(company).lower()
    return f"{base}_{company_slug}"


def run_pipeline(
    jd_text: str,
    client: Optional[OllamaClient] = None,
    *,
    company_hint: str = "",
    title_hint: str = "",
    compile_pdf: bool = True,
    output_root: Path = OUTPUT_DIR,
    progress=None,
) -> PipelineResult:
    """Run the full tailoring workflow. `progress` is an optional callable(str)."""

    def note(msg: str) -> None:
        if progress:
            progress(msg)

    client = client or OllamaClient()
    result = PipelineResult(ok=False, output_dir=output_root)

    note("Loading master resume profile…")
    profile = load_profile()

    note("Analyzing job description…")
    jd = analyze_jd(jd_text, client, company_hint=company_hint, title_hint=title_hint)
    result.jd = jd

    note("Scoring original resume against JD…")
    original_score = Matcher(profile, jd).score()
    result.original_score = original_score

    note("Tailoring resume content with local model…")
    from src.optimizer import optimize_resume

    optimized = optimize_resume(profile, jd, client)
    tailored_profile = optimized.profile

    for note_text in optimized.skill_order_notes:
        optimized.changes.append(ChangeEntry(kind="skill_reorder", reason=note_text, confidence=0.6))
    for rej in optimized.rejected_rewrites:
        result.warnings.append(f"Rejected unsafe rewrite: {rej}")
    for claim in optimized.changes:
        if claim.kind == "unsupported_claim_warning":
            result.warnings.append(claim.reason)

    folder_name = output_folder_name(profile, jd)
    out_dir = output_root / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    result.output_dir = out_dir

    base = sanitize_filename(f"{profile.name}_{jd.company_name or jd.job_title or 'application'}").lower()
    tex_path = out_dir / f"{base}.tex"
    pdf_path = out_dir / f"{base}.pdf"

    note("Generating LaTeX…")
    generate_tex(MASTER_TEX, tailored_profile, tex_path)
    result.tex_path = tex_path

    note("Compiling PDF…")
    compile_res = compile_tex(tex_path, pdf_path) if compile_pdf else CompileResult(ok=False, log_tail="skipped")
    result.compile = compile_res

    # Score the tailored resume by re-parsing the generated .tex when possible.
    note("Scoring tailored resume…")
    if tex_path.exists():
        try:
            from src.resume_parser import parse_resume_text

            tailored_parsed = parse_resume_text(tex_path.read_text(encoding="utf-8"))
            tailored_score = Matcher(tailored_parsed, jd).score()
        except Exception:
            tailored_score = Matcher(tailored_profile, jd).score()
    else:
        tailored_score = Matcher(tailored_profile, jd).score()
    result.tailored_score = tailored_score

    note("Writing reports…")
    changes_md = changes_to_markdown(optimized.changes, jd, original_score, tailored_score)
    changes_path = out_dir / f"{base}_changes.md"
    changes_path.write_text(changes_md, encoding="utf-8")
    result.changes_md_path = changes_path

    report_path = out_dir / f"{base}_match_report.json"
    report_path.write_text(
        match_report_json(jd, original_score, tailored_score, optimized.changes,
                          meta={"model": client.model, "host": client.host,
                                "folder": folder_name, "compiler": compile_res.compiler}),
        encoding="utf-8",
    )
    result.report_json_path = report_path

    prep_path = out_dir / f"{base}_interview_preparation.md"
    prep_client = OllamaClient(host=client.host, model=client.model, timeout=1500)
    prep_path.write_text(interview_prep_markdown(tailored_profile, jd, optimized.changes, prep_client), encoding="utf-8")
    result.interview_path = prep_path

    result.pdf_path = pdf_path if pdf_path.exists() else None
    result.ok = compile_res.ok if compile_pdf else bool(tex_path.exists())
    if compile_pdf and not compile_res.ok:
        result.error = compile_res.log_tail[-800:] or "PDF compilation failed."
    return result
