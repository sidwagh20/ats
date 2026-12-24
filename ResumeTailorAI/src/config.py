"""Paths, Ollama settings, and default match weights."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TEMPLATE_DIR = ROOT / "templates"
PROMPT_DIR = ROOT / "prompts"
OUTPUT_DIR = ROOT / "output"
LOG_DIR = ROOT / "logs"

MASTER_TEX = DATA_DIR / "master_resume.tex"
PROFILE_JSON = DATA_DIR / "master_profile.json"
EVIDENCE_JSON = DATA_DIR / "skill_evidence.json"
USER_SKILLS_JSON = DATA_DIR / "user_skills.json"
RESUME_TEMPLATE = TEMPLATE_DIR / "resume_template.tex"

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M")

DEFAULT_WEIGHTS = {
    "required_skills": 0.35,
    "responsibilities": 0.25,
    "relevant_experience": 0.20,
    "tools": 0.10,
    "education": 0.10,
}

WEIGHT_LABELS = {
    "required_skills": "Required technical skills",
    "responsibilities": "Responsibilities",
    "relevant_experience": "Relevant experience",
    "tools": "Tools and technologies",
    "education": "Education and other requirements",
}

SCORE_DISCLAIMER = (
    "This percentage is a local, transparent estimate produced by ResumeTailor AI. "
    "It is not an official score from any ATS vendor."
)


def load_dotenv_file() -> None:
    """Load KEY=VALUE pairs from .env without adding a dependency."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    global OLLAMA_HOST, DEFAULT_MODEL
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)
    OLLAMA_HOST = os.environ.get("OLLAMA_HOST", OLLAMA_HOST).rstrip("/")
    DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)
