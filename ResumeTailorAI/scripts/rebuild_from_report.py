"""Rebuild .tex/.pdf from a saved match_report without re-calling the LLM.

Usage: python scripts/rebuild_from_report.py output/<folder>/<base>_match_report.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MASTER_TEX
from src.jd_analyzer import analyze_jd  # noqa: F401  (ensures src package import order)
from src.latex_generator import generate_tex
from src.ollama_client import OllamaClient
from src.optimizer import reorder_skills
from src.pdf_compiler import compile_tex
from src.pipeline import load_profile
from src.reporting import interview_prep_markdown
from src.schemas import ChangeEntry, JDAnalysis
from src.latex_text import normalize_plain_text


def main() -> None:
    report_path = Path(sys.argv[1])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    jd = JDAnalysis.model_validate(report["job"])
    changes = [ChangeEntry.model_validate(c) for c in report.get("changes", [])]

    profile = load_profile()
    reordered, _ = reorder_skills(profile, jd)

    rewrite_map = {
        (c.company, c.original): c.updated
        for c in changes
        if c.kind == "bullet_rewrite" and c.updated
    }
    for job in reordered.experience:
        job.bullets = [
            rewrite_map.get((job.company, b), rewrite_map.get(("", b), b))
            for b in job.bullets
        ]

    base = report_path.name.replace("_match_report.json", "")
    out_dir = report_path.parent
    tex_path = out_dir / f"{base}.tex"
    pdf_path = out_dir / f"{base}.pdf"

    generate_tex(MASTER_TEX, reordered, tex_path)
    result = compile_tex(tex_path, pdf_path)
    print("compile ok:", result.ok, "pages:", result.pages, "warnings:", result.warnings)
    if not result.ok:
        print(result.log_tail[-1500:])
        sys.exit(1)

    prep_path = out_dir / f"{base}_interview_preparation.md"
    try:
        prep_path.write_text(
            interview_prep_markdown(reordered, jd, changes, OllamaClient()),
            encoding="utf-8",
        )
        print("interview prep regenerated")
    except Exception as exc:
        print("interview prep failed:", exc)


if __name__ == "__main__":
    main()
