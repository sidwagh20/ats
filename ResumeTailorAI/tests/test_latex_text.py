from src.latex_text import escape_latex, sanitize_model_text, unescape_latex


def test_escape_special_chars():
    assert escape_latex("R&D 100% $5 #tag_{x} ~ ^ \\ path") == (
        r"R\&D 100\% \$5 \#tag\_\{x\} \textasciitilde{} \textasciicircum{} \textbackslash{} path"
    )


def test_unescape_roundtrip():
    assert unescape_latex(r"30-40\% & R\&D") == "30-40% & R&D"


def test_sanitize_strips_latex_commands():
    out = sanitize_model_text(r"Built \section{Hack} things \input{evil} 50%")
    assert "\\section" not in out and "\\input" not in out
    assert "50%" in out


def test_sanitize_braces():
    assert "{" not in sanitize_model_text("a {b} c")
