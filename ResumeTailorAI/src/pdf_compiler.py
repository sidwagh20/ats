"""Compile generated LaTeX to PDF and verify the result."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class CompileResult:
    ok: bool
    pdf_path: Optional[Path] = None
    compiler: str = ""
    log_tail: str = ""
    warnings: list[str] = field(default_factory=list)
    pages: int = 0
    text_preview: str = ""


def detect_compiler() -> Optional[str]:
    for name in ("latexmk", "pdflatex", "xelatex"):
        path = shutil.which(name)
        if path:
            return name
    return None


def _run(cmd: list[str], cwd: Path, timeout: int = 180) -> tuple[int, str]:
    proc = subprocess.run(
        cmd, cwd=str(cwd), capture_output=True, text=True,
        timeout=timeout, encoding="utf-8", errors="replace",
    )
    return proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or "")


def compile_tex(tex_path: Path, pdf_path: Path) -> CompileResult:
    """Compile tex_path to pdf_path. Verifies the PDF exists and is readable."""
    compiler = detect_compiler()
    if not compiler:
        return CompileResult(ok=False, log_tail="No LaTeX compiler found (pdflatex/latexmk/xelatex).")

    work = Path(tempfile.mkdtemp(prefix="rtx_"))
    stem = tex_path.stem
    local_tex = work / tex_path.name
    local_tex.write_text(tex_path.read_text(encoding="utf-8"), encoding="utf-8")

    log = ""
    if compiler == "latexmk":
        code, log = _run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", local_tex.name], work)
    else:
        # two passes for references/TOC
        for _ in range(2):
            code, out = _run([compiler, "-interaction=nonstopmode", "-halt-on-error", local_tex.name], work)
            log += out
            if code != 0:
                break

    produced = work / f"{stem}.pdf"
    if code != 0 or not produced.exists():
        errors = _extract_errors(log)
        return CompileResult(ok=False, compiler=compiler, log_tail=log[-4000:], warnings=errors)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(produced, pdf_path)

    # Verify machine-readability and content
    try:
        import pymupdf

        doc = pymupdf.open(str(pdf_path))
        pages = doc.page_count
        text = "".join(page.get_text() for page in doc)
    except Exception as exc:
        return CompileResult(ok=False, pdf_path=pdf_path, compiler=compiler,
                             log_tail=f"PDF produced but unreadable: {exc}\n{log[-2000:]}")

    warnings = []
    if pages > 2:
        warnings.append(f"PDF is {pages} pages; target is 1 page.")
    if len(text.strip()) < 200:
        warnings.append("Extracted PDF text is suspiciously short — content may be missing.")

    return CompileResult(
        ok=pdf_path.exists() and pdf_path.stat().st_size > 1000,
        pdf_path=pdf_path,
        compiler=compiler,
        log_tail=log[-4000:],
        warnings=warnings,
        pages=pages,
        text_preview=text[:500],
    )


def _extract_errors(log: str) -> list[str]:
    lines = []
    for line in log.splitlines():
        if line.startswith("!") or "Fatal error" in line or "Emergency stop" in line:
            lines.append(line.strip())
    return lines[:10] or [log.strip().splitlines()[-1] if log.strip() else "unknown error"]


def sanitize_filename(name: str) -> str:
    """Make a company/title string safe for filenames."""
    value = re.sub(r"[^\w\s\-]+", "", (name or "").strip())
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._")
    return value[:80] or "application"
