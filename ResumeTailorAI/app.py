"""ResumeTailor AI — local Streamlit interface.

Run:  streamlit run app.py
Everything runs locally: Ollama at localhost:11434, LaTeX via MiKTeX/TeX Live.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.config import DEFAULT_MODEL, MASTER_TEX, OLLAMA_HOST, OUTPUT_DIR, USER_SKILLS_JSON, load_dotenv_file
from src.jd_analyzer import analyze_jd, read_jd_file
from src.matcher import Matcher
from src.ollama_client import OllamaClient, OllamaError
from src.pdf_compiler import sanitize_filename
from src.pipeline import load_profile, output_folder_name, run_pipeline
from src.schemas import UserSkill

load_dotenv_file()

st.set_page_config(page_title="ResumeTailor AI", layout="wide")
st.title("ResumeTailor AI")
st.caption("Fully local resume tailoring — Ollama + LaTeX. No cloud APIs.")


@st.cache_resource
def probe_ollama() -> dict:
    return OllamaClient(timeout=10).health()


def status_panel() -> OllamaClient:
    health = probe_ollama()
    models = health.get("models") or [DEFAULT_MODEL]
    if DEFAULT_MODEL not in models:
        models = [DEFAULT_MODEL, *models]
    model = st.sidebar.selectbox("Ollama model", models, index=models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0)
    client = OllamaClient(model=model)
    if health["ok"]:
        st.sidebar.success(f"Ollama connected — {len(health['models'])} model(s) installed")
        with st.sidebar.expander("Installed models"):
            for m in health["models"]:
                st.write(f"- `{m}`")
    else:
        st.sidebar.error("Ollama not reachable")
        st.sidebar.code(health["error"])
    return client


def main() -> None:
    client = status_panel()

    # ---------- sidebar: master resume status + verified skills ----------
    st.sidebar.subheader("Master resume")
    if MASTER_TEX.exists():
        st.sidebar.success(f"Loaded: {MASTER_TEX.name}")
    else:
        st.sidebar.error(f"Missing: {MASTER_TEX}")
        st.stop()

    with st.sidebar.expander("Verified skills (manual additions)"):
        try:
            user_skills = json.loads(USER_SKILLS_JSON.read_text(encoding="utf-8")) if USER_SKILLS_JSON.exists() else []
        except Exception:
            user_skills = []
        for i, sk in enumerate(user_skills):
            col1, col2 = st.columns([4, 1])
            col1.write(f"**{sk.get('name','')}** ({sk.get('category','other')})")
            if col2.button("Remove", key=f"rm_{i}"):
                user_skills.pop(i)
                USER_SKILLS_JSON.write_text(json.dumps(user_skills, indent=2), encoding="utf-8")
                st.rerun()
        with st.form("add_skill"):
            name = st.text_input("Skill name")
            cat = st.text_input("Category", value="Other")
            if st.form_submit_button("Add verified skill") and name.strip():
                user_skills.append({"category": cat, "name": name.strip(),
                                    "evidence": "Added manually by the user.",
                                    "verification_status": "user_added"})
                USER_SKILLS_JSON.write_text(json.dumps(user_skills, indent=2), encoding="utf-8")
                st.rerun()

    # ---------- JD input ----------
    st.header("1. Job description")
    col_text, col_file = st.columns([3, 2])
    with col_text:
        jd_text = st.text_area("Paste job description", height=260)
    with col_file:
        uploaded = st.file_uploader("…or upload .txt / .pdf / .docx", type=["txt", "pdf", "docx"])
        if uploaded is not None:
            tmp = Path(OUTPUT_DIR) / f"_upload_{uploaded.name}"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(uploaded.getvalue())
            try:
                jd_text = read_jd_file(tmp)
                st.success(f"Loaded {uploaded.name} ({len(jd_text)} chars)")
            except Exception as exc:
                st.error(str(exc))
        company_hint = st.text_input("Company name (optional)")
        title_hint = st.text_input("Job title (optional)")

    if st.button("Analyze JD", type="primary", disabled=not jd_text.strip()):
        with st.spinner("Analyzing job description with local model…"):
            try:
                analysis = analyze_jd(jd_text, client, company_hint=company_hint, title_hint=title_hint)
                st.session_state["jd_analysis"] = analysis
                st.session_state["jd_text"] = jd_text
                st.session_state["jd_meta"] = (company_hint, title_hint)
            except Exception as exc:
                st.error(f"JD analysis failed: {exc}")

    analysis = st.session_state.get("jd_analysis")
    if analysis:
        st.subheader("Extracted requirements")
        c1, c2, c3 = st.columns(3)
        c1.markdown("**Required skills**\n" + ("\n".join(f"- {s}" for s in analysis.required_skills) or "- none"))
        c2.markdown("**Preferred skills**\n" + ("\n".join(f"- {s}" for s in analysis.preferred_skills) or "- none"))
        c3.markdown("**Tools / tech**\n" + ("\n".join(f"- {s}" for s in analysis.tools_and_technologies[:15]) or "- none"))
        with st.expander("Responsibilities & keywords"):
            st.write("**Responsibilities:**")
            for r in analysis.responsibilities[:10]:
                st.write(f"- {r}")
            st.write("**ATS keywords:** " + ", ".join(analysis.ats_keywords[:30]))
            if analysis.parser_notes:
                st.caption("Parser notes: " + " | ".join(analysis.parser_notes))

        # ---------- scoring ----------
        st.header("2. Match scores")
        try:
            profile = load_profile()
        except Exception as exc:
            st.error(f"Could not parse master resume: {exc}")
            st.stop()
        original = Matcher(profile, analysis).score()
        st.metric("Original resume match score", f"{original.score}%")
        with st.expander("Original score breakdown"):
            st.json({"components": original.components, "missing_mandatory": original.missing_mandatory,
                     "keyword_coverage": original.keyword_coverage})
            st.caption(original.methodology)
        st.write("**Missing mandatory requirements:**")
        for m in original.missing_mandatory:
            st.write(f"- {m}")

        # ---------- generate ----------
        st.header("3. Generate tailored resume")
        if st.button("Generate tailored resume + PDF", type="primary"):
            progress = st.empty()
            try:
                result = run_pipeline(
                    st.session_state["jd_text"], client,
                    company_hint=company_hint, title_hint=title_hint,
                    progress=lambda m: progress.info(m),
                )
            except OllamaError as exc:
                st.error(str(exc))
                st.stop()
            except Exception as exc:
                st.error(f"Pipeline failed: {exc}")
                st.stop()
            finally:
                progress.empty()

            st.session_state["result"] = result

    result = st.session_state.get("result")
    if result:
        st.header("4. Results")
        if result.tailored_score:
            st.metric("Tailored resume match score", f"{result.tailored_score.score}%")
            st.caption(f"Original: {result.original_score.score if result.original_score else '—'}%")
            with st.expander("Tailored breakdown"):
                st.json({"components": result.tailored_score.components,
                         "missing_mandatory": result.tailored_score.missing_mandatory,
                         "keyword_coverage": result.tailored_score.keyword_coverage})
        if result.warnings:
            st.warning("Warnings:\n" + "\n".join(f"- {w}" for w in result.warnings[:10]))
        if result.error:
            st.error(result.error[-600:])
        if result.pdf_path and result.pdf_path.exists():
            st.success(f"PDF generated: {result.pdf_path}")
            st.download_button("Download PDF", result.pdf_path.read_bytes(),
                               file_name=result.pdf_path.name, mime="application/pdf")
        else:
            st.error("No PDF was produced. Check the compile log below.")
        if result.compile:
            with st.expander("Compile log"):
                st.code(result.compile.log_tail[-3000:])
        if result.tex_path and result.tex_path.exists():
            st.download_button("Download LaTeX", result.tex_path.read_text(encoding="utf-8"),
                               file_name=result.tex_path.name, mime="text/plain")
        if result.changes_md_path and result.changes_md_path.exists():
            st.download_button("Download change log", result.changes_md_path.read_text(encoding="utf-8"),
                               file_name=result.changes_md_path.name, mime="text/markdown")
            with st.expander("Change log preview"):
                st.markdown(result.changes_md_path.read_text(encoding="utf-8")[:6000])
        if result.report_json_path and result.report_json_path.exists():
            st.download_button("Download match report (JSON)", result.report_json_path.read_text(encoding="utf-8"),
                               file_name=result.report_json_path.name, mime="application/json")
        if result.interview_path and result.interview_path.exists():
            st.download_button("Download interview prep", result.interview_path.read_text(encoding="utf-8"),
                               file_name=result.interview_path.name, mime="text/markdown")
            with st.expander("Interview prep preview"):
                st.markdown(result.interview_path.read_text(encoding="utf-8")[:4000])


if __name__ == "__main__":
    main()
