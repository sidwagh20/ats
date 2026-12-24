"""Extract structured requirements from a job description.

Primary path: local Ollama model + prompts/jd_analysis.txt.
Fallback path: deterministic keyword scan so the pipeline still produces
an honest (if shallower) analysis when the model is unavailable.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from src.config import PROMPT_DIR
from src.latex_text import normalize_plain_text, sanitize_model_text
from src.ollama_client import OllamaClient, extract_json_object
from src.schemas import JDAnalysis

_SKILL_VOCAB = [
    "python", "sql", "r", "fastapi", "flask", "rest api", "streamlit",
    "machine learning", "regression", "classification", "clustering",
    "random forest", "xgboost", "lightgbm", "time-series", "time series",
    "forecasting", "anomaly detection", "predictive maintenance",
    "neural network", "deep learning", "pytorch", "tensorflow", "keras",
    "physics-informed", "pinn", "llm", "large language model", "genai",
    "generative ai", "rag", "retrieval-augmented", "langchain", "llama",
    "sentence transformers", "embeddings", "semantic search", "chromadb",
    "vector database", "prompt engineering", "agentic", "agents",
    "etl", "data pipeline", "feature engineering", "model training",
    "model evaluation", "model deployment", "pyspark", "spark", "pandas",
    "numpy", "scikit-learn", "sklearn", "matplotlib", "seaborn",
    "docker", "git", "linux", "ci/cd", "jenkins", "kubernetes",
    "postgresql", "postgres", "mysql", "mongodb", "oracle", "db2",
    "aws", "azure", "gcp", "ibm cloud", "mlflow", "airflow",
    "statistics", "a/b testing", "experimentation", "nlp", "computer vision",
    "transformer", "fine-tuning", "finetuning", "hugging face", "openai",
    "langgraph", "crewai", "llamaindex", "faiss", "redis",
]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _load_prompt(name: str) -> str:
    path = PROMPT_DIR / name
    return path.read_text(encoding="utf-8")


def _heuristic_analysis(text: str) -> JDAnalysis:
    """Deterministic fallback: pull skills/keywords straight from the JD text."""
    normalized = normalize_plain_text(text).lower()
    found_skills = [s for s in _SKILL_VOCAB if re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", normalized)]

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(normalized) if len(s.strip()) > 20]
    responsibility_markers = ("you will", "you'll", "responsible for", "duties", "role involves", "what you'll do")
    responsibilities = [s[:300] for s in sentences if any(m in s for m in responsibility_markers)][:10]
    if not responsibilities:
        responsibilities = [s[:300] for s in sentences[:8]]

    required = [s for s in found_skills if any(w in normalized for w in ("required", "must have", "mandatory", "essential", "minimum"))]
    tools = [s for s in found_skills if s not in required]
    title_match = re.search(r"(?:job title|position|role)[:\-]\s*([^\n]{3,80})", text, re.IGNORECASE)
    company_match = re.search(r"(?:company|about us|organization)[:\-]\s*([^\n]{2,60})", text, re.IGNORECASE)

    return JDAnalysis(
        company_name=sanitize_model_text(company_match.group(1)).strip() or None,
        job_title=sanitize_model_text(title_match.group(1)).strip() or None,
        required_skills=found_skills[:25],
        preferred_skills=[],
        responsibilities=responsibilities,
        tools_and_technologies=tools[:25],
        experience_requirements=[m.group(0) for m in re.finditer(r"\b\d+\+?\s*(?:years?|yrs?)[^.\n]{0,60}", normalized)][:5],
        education_requirements=[s[:200] for s in sentences if "degree" in s or "bachelor" in s or "master" in s or "phd" in s][:5],
        ats_keywords=found_skills[:25],
        domain_terms=[],
        mandatory_requirements=required,
        optional_requirements=[],
        parser_notes=["Heuristic fallback analysis (Ollama unavailable or returned unusable JSON)."],
    )


def analyze_jd(
    jd_text: str,
    client: Optional[OllamaClient] = None,
    *,
    company_hint: str = "",
    title_hint: str = "",
) -> JDAnalysis:
    """Analyze a job description. Returns JDAnalysis; never invents facts."""
    text = (jd_text or "").strip()
    if not text:
        raise ValueError("Job description is empty.")

    prompt = _load_prompt("jd_analysis.txt")
    user_payload = {
        "company_name_hint": company_hint or "",
        "job_title_hint": title_hint or "",
        "job_description": text[:12000],
    }
    try:
        client = client or OllamaClient()
        raw = client.chat(
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(user_payload)},
            ],
            json_mode=True,
            temperature=0.0,
            num_predict=2048,
        )
        data = extract_json_object(raw)
        analysis = JDAnalysis.model_validate(data)
    except Exception as exc:
        analysis = _heuristic_analysis(text)
        analysis.parser_notes.append(f"LLM JD analysis failed ({type(exc).__name__}: {exc}); heuristic fallback used.")

    for item in analysis.required_skills + analysis.preferred_skills + analysis.tools_and_technologies:
        if item and len(item) > 80:
            analysis.parser_notes.append(f"Truncated overlong skill entry: {item[:60]}...")

    return analysis


def read_jd_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        try:
            import docx

            doc = docx.Document(str(path))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as exc:
            raise ValueError(f"Could not read .docx file: {exc}") from exc
    if suffix == ".pdf":
        try:
            import pymupdf

            doc = pymupdf.open(str(path))
            return "\n".join(page.get_text() for page in doc)
        except Exception as exc:
            raise ValueError(f"Could not read .pdf file: {exc}") from exc
    return path.read_text(encoding="utf-8", errors="replace")
