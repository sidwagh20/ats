# ResumeTailor AI

Fully local AI-powered resume tailoring and ATS optimization. No cloud APIs —
Ollama runs locally, LaTeX compiles locally, all output stays on your machine.

## Requirements

- Windows PC with [Ollama](https://ollama.com) running (`ollama serve` or the Ollama app)
- Model `qwen3:4b-instruct-2507-q4_K_M` (or any installed model — selectable in the UI)
- A LaTeX compiler: MiKTeX or TeX Live (`pdflatex` / `latexmk` on PATH)
- Python 3.12 venv in `.venv`

## Setup

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env   :: optional, defaults already match
```

## Run

```bat
.venv\Scripts\python.exe -m streamlit run app.py
```

## How it works

1. `src/resume_parser.py` parses `data/master_resume.tex` into a structured `Profile`.
2. `src/jd_analyzer.py` extracts requirements from the JD via Ollama
   (`prompts/jd_analysis.txt`), with a deterministic keyword fallback.
3. `src/matcher.py` scores the original resume deterministically
   (rapidfuzz + TF-IDF; weights in `src/config.py`). The LLM never assigns scores.
4. `src/optimizer.py` asks Ollama to rewrite bullets (`prompts/resume_optimization.txt`)
   in small batches; every rewrite is verified against the master profile and
   rejected if it introduces unsupported JD terms. Skills are reordered by
   JD relevance.
5. `src/latex_generator.py` splices the tailored content back into the master
   LaTeX template — the design is preserved exactly.
6. `src/pdf_compiler.py` compiles via latexmk/pdflatex and verifies the PDF
   is machine-readable.
7. `src/reporting.py` writes the change log, match report JSON, and interview
   prep notes into `output/<candidate>_<company>/`.

## Tests

```bat
.venv\Scripts\python.exe -m pytest tests/ -q
```

## Honesty guarantees

- No invented skills, employers, dates, metrics, or certifications.
- Unsupported JD requirements are reported as gaps, never fabricated.
- The match score is a transparent local estimate, not an official ATS score.
