"""Generate a tailored .tex file by splicing content into the master template.

Strategy: keep the master LaTeX document (preamble, header, commands,
formatting) byte-for-byte, and only replace the SKILLS and EXPERIENCE
section bodies. Education is copied verbatim. All dynamic text is escaped.
"""

from __future__ import annotations

import re
from pathlib import Path

from src.latex_text import escape_latex
from src.schemas import Profile


def _section_span(tex: str, name: str) -> tuple[int, int]:
    """Return (start, end) of a \\section{Name} block up to the next \\section."""
    match = re.search(rf"\\section\s*\{{{re.escape(name)}\}}", tex)
    if not match:
        raise ValueError(f"Section {name} not found in master template.")
    rest = tex[match.end() :]
    nxt = re.search(r"\\section\s*\{", rest)
    end = match.end() + nxt.start() if nxt else len(tex)
    return match.start(), end


def _skills_block(profile: Profile) -> str:
    """Rebuild the SKILLS section with the same itemize/\\textbf-line format."""
    lines = ["\\section{SKILLS}", "", "\\begin{itemize}[leftmargin=0in, label={}]", "\\small{\\item{", ""]
    for idx, cat in enumerate(profile.skills):
        parts = []
        for group in cat.groups:
            parts.append(", ".join(escape_latex(item) for item in group))
        joined = " | ".join(parts)
        label_text = cat.category if cat.category.endswith(":") else cat.category + ":"
        label = escape_latex(label_text)
        lines.append(f"\\textbf{{{label}}} {joined}\\\\")
    lines += ["}}", "\\end{itemize}", ""]
    return "\n".join(lines)


def _experience_block(profile: Profile) -> str:
    lines = ["\\section{EXPERIENCE}", "  \\resumeSubHeadingListStart", ""]
    for job in profile.experience:
        lines += [
            "    \\resumeSubheading",
            f"      {{{escape_latex(job.company)}}}{{{escape_latex(job.dates)}}}",
            f"      {{{escape_latex(job.title)}}}{{{escape_latex(job.location)}}}",
            "      \\resumeItemListStart",
        ]
        for bullet in job.bullets:
            lines.append(f"        \\resumeItem{{{escape_latex(bullet)}}}")
        lines += ["      \\resumeItemListEnd", ""]
    lines += ["  \\resumeSubHeadingListEnd", ""]
    return "\n".join(lines)


def _header_block(tex: str, profile: Profile) -> str:
    """Everything before \\section{SKILLS}, with the candidate name refreshed."""
    skills_start, _ = _section_span(tex, "SKILLS")
    head = tex[:skills_start]
    # Replace the \\textbf{\\Huge Name} if the profile name differs.
    head = re.sub(
        r"(\\textbf\{\\Huge\s+)([^}]+)(\})",
        lambda m: m.group(1) + escape_latex(profile.name) + m.group(3),
        head,
        count=1,
    )
    return head


def _education_tail(tex: str) -> str:
    """From \\section{EDUCATION} to \\end{document} (inclusive), verbatim."""
    edu_start, _ = _section_span(tex, "EDUCATION")
    end_marker = tex.rfind("\\end{document}")
    if end_marker < 0:
        raise ValueError("Master template has no \\end{document}.")
    return tex[edu_start : end_marker + len("\\end{document}")]


def generate_tex(master_tex_path: Path, profile: Profile, out_path: Path) -> Path:
    """Write a tailored .tex preserving the master design."""
    tex = master_tex_path.read_text(encoding="utf-8")
    head = _header_block(tex, profile)
    skills = _skills_block(profile)
    experience = _experience_block(profile)
    tail = _education_tail(tex)
    document = head + skills + "\n" + experience + "\n" + tail + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(document, encoding="utf-8")
    return out_path
