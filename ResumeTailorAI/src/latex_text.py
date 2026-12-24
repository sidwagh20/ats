"""LaTeX escaping and plain-text cleanup for resume content."""

from __future__ import annotations

import re

_UNESCAPE = (
    (r"\textbackslash{}", "\\"),
    (r"\textasciitilde{}", "~"),
    (r"\textasciicircum{}", "^"),
    (r"\&", "&"),
    (r"\%", "%"),
    (r"\$", "$"),
    (r"\#", "#"),
    (r"\_", "_"),
    (r"\{", "{"),
    (r"\}", "}"),
)

_UNICODE = {
    "\u2013": "--",
    "\u2014": "---",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
    "\u2022": "",
    "\u00b7": "",
}

_COMMAND_RE = re.compile(r"\\[a-zA-Z@]+(\[[^\]]*\])?")
_FORBIDDEN_RE = re.compile(
    r"\\(input|include|write18|write|immediate|openout|documentclass|usepackage|"
    r"def|let|catcode|newcommand|renewcommand|input|href|url|section|resumeItem)",
    re.IGNORECASE,
)


def unescape_latex(text: str) -> str:
    value = text or ""
    for src, dst in _UNESCAPE:
        value = value.replace(src, dst)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def normalize_plain_text(text: str) -> str:
    value = text or ""
    for src, dst in _UNICODE.items():
        value = value.replace(src, dst)
    value = value.replace("\r", " ")
    value = re.sub(r"\s+", " ", value).strip()
    return value


def sanitize_model_text(text: str) -> str:
    """Strip model-written LaTeX so only plain resume text remains."""
    value = re.sub(r"<think>.*?</think>", " ", text or "", flags=re.IGNORECASE | re.DOTALL)
    value = normalize_plain_text(value)
    if _FORBIDDEN_RE.search(value) or _COMMAND_RE.search(value):
        value = _COMMAND_RE.sub("", value)
    value = value.replace("{", "(").replace("}", ")")
    value = value.replace("\\", "")
    value = re.sub(r"\s+", " ", value).strip()
    return value


def escape_latex(text: str) -> str:
    value = normalize_plain_text(text)
    out: list[str] = []
    for char in value:
        if char == "\\":
            out.append(r"\textbackslash{}")
        elif char == "&":
            out.append(r"\&")
        elif char == "%":
            out.append(r"\%")
        elif char == "$":
            out.append(r"\$")
        elif char == "#":
            out.append(r"\#")
        elif char == "_":
            out.append(r"\_")
        elif char == "{":
            out.append(r"\{")
        elif char == "}":
            out.append(r"\}")
        elif char == "~":
            out.append(r"\textasciitilde{}")
        elif char == "^":
            out.append(r"\textasciicircum{}")
        else:
            out.append(char)
    return "".join(out)


def escape_url(url: str) -> str:
    value = (url or "").replace("\\", "").replace("{", "").replace("}", "")
    value = value.replace("%", r"\%").replace("#", r"\#").replace(" ", "%20")
    return value
