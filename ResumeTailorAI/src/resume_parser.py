"""Parse the master LaTeX resume into structured profile data."""

from __future__ import annotations

import re
from pathlib import Path

from src.latex_text import unescape_latex
from src.schemas import Contact, Education, Job, Profile, SkillCategory


class ResumeParseError(ValueError):
    """The master LaTeX file could not be parsed."""


def extract_braced(source: str, index: int) -> tuple[str, int]:
    """Return the contents of a brace group starting at index, and the next index."""
    if index >= len(source) or source[index] != "{":
        raise ResumeParseError(f"Expected '{{' at position {index}.")
    depth = 0
    cursor = index
    buffer: list[str] = []
    while cursor < len(source):
        char = source[cursor]
        if char == "\\" and cursor + 1 < len(source):
            if depth >= 1:
                buffer.append(char)
                buffer.append(source[cursor + 1])
            cursor += 2
            continue
        if char == "{":
            depth += 1
            if depth > 1:
                buffer.append(char)
            cursor += 1
            continue
        if char == "}":
            depth -= 1
            if depth == 0:
                return "".join(buffer), cursor + 1
            buffer.append(char)
            cursor += 1
            continue
        if depth >= 1:
            buffer.append(char)
        cursor += 1
    raise ResumeParseError("Unbalanced braces in the master resume.")


def _section_body(tex: str, name: str) -> str:
    match = re.search(rf"\\section\s*\{{{name}\}}", tex)
    if not match:
        raise ResumeParseError(f"Section {name} was not found in the master resume.")
    rest = tex[match.end() :]
    nxt = re.search(r"\\section\s*\{", rest)
    return rest[: nxt.start()] if nxt else rest


def _split_csv(text: str) -> list[str]:
    parts: list[str] = []
    buffer: list[str] = []
    depth = 0
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        if char == "," and depth == 0:
            item = "".join(buffer).strip()
            if item:
                parts.append(item)
            buffer = []
        else:
            buffer.append(char)
    tail = "".join(buffer).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_skill_categories(section: str) -> list[SkillCategory]:
    categories: list[SkillCategory] = []
    token = r"\textbf"
    cursor = 0
    while True:
        start = section.find(token, cursor)
        if start < 0:
            break
        brace_at = section.find("{", start)
        label, after = extract_braced(section, brace_at)
        end = section.find(r"\\", after)
        raw_items = section[after:end] if end >= 0 else section[after:]
        groups = []
        for group in raw_items.split("|"):
            items = _split_csv(unescape_latex(group))
            if items:
                groups.append(items)
        if groups:
            categories.append(SkillCategory(category=unescape_latex(label), groups=groups))
        cursor = end + 2 if end >= 0 else after
    if not categories:
        raise ResumeParseError("No skill lines were found in the master resume.")
    return categories


def _parse_subheadings(section: str) -> list[tuple[list[str], list[str]]]:
    entries: list[tuple[list[str], list[str]]] = []
    token = r"\resumeSubheading"
    cursor = 0
    positions: list[int] = []
    while True:
        found = section.find(token, cursor)
        if found < 0:
            break
        positions.append(found)
        cursor = found + len(token)
    for index, found in enumerate(positions):
        cursor = found + len(token)
        fields: list[str] = []
        for _ in range(4):
            while cursor < len(section) and section[cursor] != "{":
                cursor += 1
            content, cursor = extract_braced(section, cursor)
            fields.append(unescape_latex(content))
        block_end = positions[index + 1] if index + 1 < len(positions) else len(section)
        block = section[cursor:block_end]
        bullets = _parse_items(block)
        entries.append((fields, bullets))
    return entries


def _parse_items(block: str) -> list[str]:
    bullets: list[str] = []
    cursor = 0
    for match in re.finditer(r"\\resumeItem\b", block):
        found = match.start()
        brace_at = block.find("{", found)
        if brace_at < 0:
            continue
        try:
            content, cursor = extract_braced(block, brace_at)
        except ResumeParseError:
            continue
        text = unescape_latex(content)
        if text:
            bullets.append(text)
    return bullets


def _parse_header(tex: str) -> tuple[str, Contact]:
    name_match = re.search(r"\\textbf\{\\Huge\s+([^}]+)\}", tex)
    if not name_match:
        raise ResumeParseError("Candidate name was not found in the resume header.")
    phone_match = re.search(r"\\faPhone\*\s*\\texttt\{([^}]+)\}", tex)
    email_match = re.search(r"\\faEnvelope(?:\[[^\]]*\])?\s*\\hspace\{[^}]*\}\s*\\texttt\{([^}]+)\}", tex)
    if not email_match:
        email_match = re.search(r"\\faEnvelope\s*\\hspace\{[^}]*\}\s*\\texttt\{([^}]+)\}", tex)
    location_match = re.search(r"\\faMapMarker\*\s*\\hspace\{[^}]*\}\\texttt\{([^}]+)\}", tex)
    links = re.findall(r"\\href\{([^}]+)\}\s*\{([^}]+)\}", tex)
    linkedin_url, linkedin_label = "", "LinkedIn"
    portfolio_url, portfolio_label = "", "Portfolio"
    for url, label in links:
        if "linkedin.com" in url.lower():
            linkedin_url, linkedin_label = url.strip(), unescape_latex(label)
        elif portfolio_url == "":
            portfolio_url, portfolio_label = url.strip(), unescape_latex(label)
    contact = Contact(
        phone=unescape_latex(phone_match.group(1)) if phone_match else "",
        email=unescape_latex(email_match.group(1)) if email_match else "",
        linkedin_url=linkedin_url,
        linkedin_label=linkedin_label,
        portfolio_url=portfolio_url,
        portfolio_label=portfolio_label,
        location=unescape_latex(location_match.group(1)) if location_match else "",
    )
    return unescape_latex(name_match.group(1)), contact


def parse_resume_text(tex: str) -> Profile:
    if r"\begin{document}" not in tex:
        raise ResumeParseError("The file is not a complete LaTeX resume.")
    name, contact = _parse_header(tex)
    skills = _parse_skill_categories(_section_body(tex, "SKILLS"))
    jobs: list[Job] = []
    for fields, bullets in _parse_subheadings(_section_body(tex, "EXPERIENCE")):
        jobs.append(
            Job(
                company=fields[0],
                dates=fields[1],
                title=fields[2],
                location=fields[3],
                bullets=bullets,
            )
        )
    education: list[Education] = []
    for fields, _bullets in _parse_subheadings(_section_body(tex, "EDUCATION")):
        education.append(
            Education(
                school=fields[0],
                dates=fields[1],
                degree=fields[2],
                location=fields[3],
            )
        )
    if not jobs:
        raise ResumeParseError("No employment history was found.")
    if not education:
        raise ResumeParseError("No education entries were found.")
    return Profile(name=name, contact=contact, skills=skills, experience=jobs, education=education)


def parse_resume_file(path: Path) -> Profile:
    if not path.exists():
        raise ResumeParseError(
            f"Master resume not found at {path}. Paste your LaTeX source into that file. "
            "Do not expect the app to invent resume content."
        )
    return parse_resume_text(path.read_text(encoding="utf-8"))


def profile_corpus(profile: Profile) -> str:
    parts = [profile.name, profile.contact.model_dump_json()]
    for category in profile.skills:
        parts.append(category.category)
        for group in category.groups:
            parts.extend(group)
    for job in profile.experience:
        parts.extend([job.company, job.title, job.dates, job.location, *job.bullets])
    for school in profile.education:
        parts.extend([school.school, school.degree, school.dates, school.location])
    parts.extend(profile.certifications)
    parts.extend(profile.projects)
    return "\n".join(parts)


def iter_skill_names(profile: Profile) -> list[str]:
    names: list[str] = []
    for category in profile.skills:
        for group in category.groups:
            names.extend(group)
    for skill in profile.user_skills:
        names.append(skill.name)
    return names
