from src.pipeline import load_profile
from src.latex_generator import generate_tex
from src.config import MASTER_TEX
from pathlib import Path


def test_generated_tex_compiles_structure(tmp_path):
    profile = load_profile()
    out = tmp_path / "resume.tex"
    generate_tex(MASTER_TEX, profile, out)
    text = out.read_text(encoding="utf-8")
    assert "\\documentclass" in text
    assert "\\begin{document}" in text
    assert "\\end{document}" in text
    assert "Siddhesh Wagh" in text
    assert "\\section{SKILLS}" in text
    assert "\\section{EXPERIENCE}" in text
    assert "\\section" in text and "EDUCATION" in text
    # every bullet is escaped inside \resumeItem{...}
    assert text.count("\\resumeItem{") >= 10
