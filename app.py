import json
from html import escape
from pathlib import Path
import tomllib

import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


st.set_page_config(
    page_title="SignalHire AI",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="expanded",
)


SAMPLE_JOB_DESCRIPTION = """Senior AI Engineer

We are hiring a Senior AI Engineer to build production-grade LLM applications for customer support and internal operations. The role requires strong Python skills, LangChain or LangGraph experience, API design, evaluation workflows, prompt engineering, and deployment experience on cloud infrastructure.

Responsibilities:
- Build retrieval augmented generation workflows
- Design robust evaluation and monitoring practices
- Partner with product and recruiting stakeholders
- Ship secure APIs and production services

Requirements:
- 5+ years of software engineering experience
- Strong Python, FastAPI, SQL, and cloud deployment experience
- Experience with LLM tooling such as LangChain, vector databases, and model evaluation
- Clear communication and ownership in cross-functional teams
"""

SAMPLE_RESUME = """Maya Chen
AI Platform Engineer

Built LLM workflow tools for a fintech support team using Python, FastAPI, LangChain, Postgres, and Redis. Designed retrieval pipelines with embeddings and vector search, added regression evaluations for prompt changes, and improved answer acceptance from 62% to 81%.

Experience:
- 6 years building backend and AI systems
- Shipped cloud services on AWS with Docker and CI/CD
- Led stakeholder demos with product, compliance, and support teams
- Comfortable with observability, API design, and production incident response

Skills: Python, FastAPI, LangChain, RAG, SQL, AWS, Docker, evaluation datasets, prompt engineering, stakeholder communication
"""

API_KEY_FILE = Path(".streamlit") / "secrets.toml"


def get_file_api_key():
    key_path = Path(__file__).parent / API_KEY_FILE
    try:
        with key_path.open("rb") as key_file:
            secrets = tomllib.load(key_file)
    except FileNotFoundError:
        return "", str(API_KEY_FILE), "missing"
    except tomllib.TOMLDecodeError:
        return "", str(API_KEY_FILE), "invalid file format"

    api_key = str(secrets.get("GROQ_API_KEY", "")).strip()
    if not api_key:
        return "", str(API_KEY_FILE), "missing GROQ_API_KEY"

    return api_key, str(API_KEY_FILE), "loaded"


def format_analysis_error(exc, api_key_source):
    message = str(exc)
    source_note = f" from {api_key_source}" if api_key_source else " from the key file"

    if (
        "invalid_api_key" in message
        or "Invalid API Key" in message
        or "Error code: 401" in message
    ):
        return (
            f"Groq rejected the API key{source_note}. Update the key in "
            f"{API_KEY_FILE}, then run the analysis again."
        )

    if isinstance(exc, json.JSONDecodeError):
        return "The model responded, but the app could not read the JSON scorecard. Please run the analysis again."

    return f"Analysis failed: {message}"


def inject_styles():
    st.markdown(
        """
        <style>
            :root {
                --ink: #162033;
                --muted: #657189;
                --paper: #fbfcff;
                --line: #dbe2ee;
                --panel: rgba(255, 255, 255, 0.86);
                --accent: #0f766e;
                --accent-strong: #0b5f59;
                --coral: #d95f43;
                --gold: #b78214;
                --berry: #8751a5;
                --good-bg: #e8f7f1;
                --warn-bg: #fff4df;
                --bad-bg: #fcebea;
            }

            .stApp {
                background:
                    linear-gradient(135deg, rgba(15, 118, 110, 0.11), transparent 34%),
                    linear-gradient(45deg, rgba(217, 95, 67, 0.11), transparent 38%),
                    var(--paper);
                color: var(--ink);
            }

            [data-testid="stHeader"] {
                background: rgba(251, 252, 255, 0.72);
                backdrop-filter: blur(14px);
                border-bottom: 1px solid rgba(219, 226, 238, 0.7);
            }

            [data-testid="stToolbar"] {
                display: none;
            }

            [data-testid="stSidebar"] {
                background: #101827;
            }

            [data-testid="stSidebar"] * {
                color: #edf3ff;
            }

            [data-testid="stSidebar"] input {
                color: #162033;
            }

            .block-container {
                padding-top: 2rem;
                padding-bottom: 4rem;
                max-width: 1280px;
            }

            h1, h2, h3 {
                letter-spacing: 0;
            }

            div[data-testid="stTextArea"] textarea {
                border: 1px solid #cad4e3;
                border-radius: 8px;
                background: rgba(255, 255, 255, 0.94);
                box-shadow: 0 10px 34px rgba(22, 32, 51, 0.06);
                color: var(--ink);
                font-size: 0.94rem;
                line-height: 1.55;
            }

            div[data-testid="stTextArea"] textarea::placeholder {
                color: #718098;
                opacity: 1;
            }

            div[data-testid="stTextInput"] input {
                border-radius: 8px;
            }

            .stButton > button {
                border-radius: 8px;
                border: 1px solid rgba(15, 118, 110, 0.35);
                background: linear-gradient(135deg, var(--accent), #1f8a70);
                color: #ffffff;
                min-height: 3rem;
                font-weight: 760;
                box-shadow: 0 12px 30px rgba(15, 118, 110, 0.24);
            }

            .stButton > button:hover {
                border-color: var(--accent-strong);
                background: linear-gradient(135deg, var(--accent-strong), #16765f);
                color: #ffffff;
            }

            .hero {
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1.25rem 1.35rem;
                background:
                    linear-gradient(135deg, rgba(255,255,255,0.96), rgba(255,255,255,0.82)),
                    linear-gradient(135deg, rgba(15,118,110,0.10), rgba(135,81,165,0.09));
                box-shadow: 0 20px 70px rgba(22, 32, 51, 0.08);
                margin-bottom: 1rem;
            }

            .hero-top {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 1rem;
                flex-wrap: wrap;
            }

            .eyebrow {
                color: var(--accent-strong);
                font-size: 0.76rem;
                font-weight: 800;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                margin-bottom: 0.35rem;
            }

            .hero h1 {
                color: var(--ink);
                font-size: clamp(2rem, 4vw, 4.2rem);
                line-height: 0.98;
                margin: 0;
                max-width: 760px;
            }

            .hero p {
                color: var(--muted);
                font-size: 1.04rem;
                line-height: 1.55;
                max-width: 740px;
                margin: 0.9rem 0 0;
            }

            .status-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                border: 1px solid rgba(15,118,110,0.3);
                background: #f2fbf8;
                color: var(--accent-strong);
                border-radius: 999px;
                padding: 0.48rem 0.72rem;
                font-size: 0.84rem;
                font-weight: 760;
                white-space: nowrap;
            }

            .section-label {
                color: var(--muted);
                font-size: 0.78rem;
                font-weight: 800;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                margin: 0.2rem 0 0.4rem;
            }

            .input-shell {
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1rem 1rem 0.2rem;
                background: rgba(255, 255, 255, 0.76);
                box-shadow: 0 16px 48px rgba(22, 32, 51, 0.06);
                min-height: 100%;
            }

            .input-title {
                color: var(--ink);
                font-size: 1.18rem;
                font-weight: 820;
                margin-bottom: 0.1rem;
            }

            .input-help {
                color: var(--muted);
                font-size: 0.9rem;
                min-height: 2.8rem;
                line-height: 1.45;
            }

            .stat-grid {
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 0.75rem;
                margin: 1rem 0 1.2rem;
            }

            .stat {
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 0.8rem 0.85rem;
                background: rgba(255,255,255,0.8);
            }

            .stat b {
                display: block;
                color: var(--ink);
                font-size: 1.3rem;
                line-height: 1.2;
            }

            .stat span {
                color: var(--muted);
                display: block;
                font-size: 0.78rem;
                font-weight: 720;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                margin-top: 0.2rem;
            }

            .gauge-wrap {
                border: 1px solid var(--line);
                border-radius: 8px;
                background: rgba(255,255,255,0.88);
                padding: 1rem;
                box-shadow: 0 18px 48px rgba(22, 32, 51, 0.07);
            }

            .score-row {
                display: flex;
                align-items: end;
                justify-content: space-between;
                gap: 1rem;
            }

            .score-number {
                color: var(--ink);
                font-size: clamp(3rem, 8vw, 5.8rem);
                font-weight: 900;
                line-height: 0.92;
            }

            .score-number span {
                color: var(--muted);
                font-size: 1.1rem;
                font-weight: 760;
            }

            .score-band {
                height: 0.85rem;
                border-radius: 999px;
                background: linear-gradient(90deg, #b94a48, #d8a341, #0f766e);
                overflow: hidden;
                position: relative;
                margin-top: 1rem;
            }

            .score-marker {
                position: absolute;
                top: -0.32rem;
                width: 0.28rem;
                height: 1.5rem;
                border-radius: 999px;
                background: #162033;
                box-shadow: 0 0 0 3px rgba(255,255,255,0.88);
            }

            .verdict {
                border-radius: 999px;
                padding: 0.5rem 0.72rem;
                font-weight: 820;
                font-size: 0.86rem;
                white-space: nowrap;
            }

            .verdict-strong {
                background: var(--good-bg);
                color: #0c614d;
            }

            .verdict-watch {
                background: var(--warn-bg);
                color: #805507;
            }

            .verdict-risk {
                background: var(--bad-bg);
                color: #923232;
            }

            .chip-zone {
                display: flex;
                flex-wrap: wrap;
                gap: 0.48rem;
                margin-top: 0.65rem;
            }

            .chip {
                border: 1px solid var(--line);
                border-radius: 999px;
                padding: 0.44rem 0.62rem;
                background: #ffffff;
                color: var(--ink);
                font-size: 0.86rem;
                font-weight: 710;
            }

            .chip.match {
                border-color: rgba(15,118,110,0.35);
                background: #effaf6;
                color: #0a5e52;
            }

            .chip.missing {
                border-color: rgba(217,95,67,0.32);
                background: #fff4ef;
                color: #98442e;
            }

            .result-panel {
                border: 1px solid var(--line);
                border-radius: 8px;
                background: rgba(255,255,255,0.86);
                padding: 1rem;
                min-height: 100%;
                box-shadow: 0 14px 42px rgba(22, 32, 51, 0.06);
            }

            .recommendation {
                border-left: 4px solid var(--accent);
                background: #f5fbfa;
                border-radius: 6px;
                padding: 0.9rem 1rem;
                color: var(--ink);
                line-height: 1.55;
            }

            .empty-state {
                border: 1px dashed #b8c4d6;
                border-radius: 8px;
                background: rgba(255,255,255,0.68);
                padding: 1.1rem;
                color: var(--muted);
                line-height: 1.55;
            }

            @media (max-width: 800px) {
                .stat-grid {
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }

                .score-row {
                    align-items: start;
                    flex-direction: column;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def count_words(text):
    return len([word for word in text.split() if word.strip()])


def count_lines(text):
    return len([line for line in text.splitlines() if line.strip()])


def clean_json_response(content):
    clean_content = content.strip()
    if clean_content.startswith("```json"):
        clean_content = clean_content[7:]
    if clean_content.startswith("```"):
        clean_content = clean_content[3:]
    if clean_content.endswith("```"):
        clean_content = clean_content[:-3]
    return json.loads(clean_content.strip())


def get_verdict(score):
    if score >= 80:
        return "Strong shortlist", "verdict-strong"
    if score >= 60:
        return "Worth screening", "verdict-watch"
    return "High gap risk", "verdict-risk"


def render_chip_list(items, chip_type):
    if not items:
        st.markdown('<div class="empty-state">No skills returned in this category.</div>', unsafe_allow_html=True)
        return

    chips = "".join(
        f'<span class="chip {chip_type}">{escape(str(item))}</span>' for item in items
    )
    st.markdown(f'<div class="chip-zone">{chips}</div>', unsafe_allow_html=True)


def render_score(score):
    score = max(0, min(100, int(score or 0)))
    verdict, verdict_class = get_verdict(score)
    marker_left = max(0, min(98, score))

    st.markdown(
        f"""
        <div class="gauge-wrap">
            <div class="score-row">
                <div>
                    <div class="section-label">Compatibility Signal</div>
                    <div class="score-number">{score}<span>/100</span></div>
                </div>
                <div class="verdict {verdict_class}">{verdict}</div>
            </div>
            <div class="score-band">
                <div class="score-marker" style="left: calc({marker_left}% - 0.14rem);"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_grid(job_description, resume_text):
    st.markdown(
        f"""
        <div class="stat-grid">
            <div class="stat"><b>{count_words(job_description):,}</b><span>JD Words</span></div>
            <div class="stat"><b>{count_words(resume_text):,}</b><span>Resume Words</span></div>
            <div class="stat"><b>{count_lines(job_description):,}</b><span>Role Signals</span></div>
            <div class="stat"><b>{count_lines(resume_text):,}</b><span>Candidate Signals</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def analyze_match(groq_api_key, job_description, resume_text, hiring_lens):
    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name="llama-3.3-70b-versatile",
        temperature=0.1,
    )

    system_prompt = """You are an expert AI technical recruiter.
Compare the candidate resume against the job description using the selected hiring lens.

You MUST respond ONLY with a raw JSON object with this exact structure, no extra text:
{{
  "score": 85,
  "matching_skills": ["SkillA", "SkillB"],
  "missing_skills": ["SkillC", "SkillD"],
  "recommendation": "A 2-3 sentence summary on whether to shortlist the candidate and why."
}}"""

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            (
                "user",
                "HIRING LENS:\n{lens}\n\nJOB DESCRIPTION:\n{jd}\n\n-----\n\nRESUME:\n{resume}",
            ),
        ]
    )

    chain = prompt | llm
    response = chain.invoke(
        {"lens": hiring_lens, "jd": job_description, "resume": resume_text}
    )
    return clean_json_response(response.content)


inject_styles()

if "job_description" not in st.session_state:
    st.session_state.job_description = ""
if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "latest_inputs" not in st.session_state:
    st.session_state.latest_inputs = None

with st.sidebar:
    st.markdown("## SignalHire AI")
    st.caption("Screening controls")
    groq_api_key, api_key_source, api_key_state = get_file_api_key()

    st.markdown("---")
    hiring_lens = st.radio(
        "Hiring lens",
        ["Balanced", "Technical depth", "Startup operator", "Enterprise fit"],
        horizontal=False,
        help="Changes how the AI weighs evidence in the final recommendation.",
    )

    strictness = st.slider(
        "Screening strictness",
        min_value=1,
        max_value=5,
        value=3,
        help="A front-end calibration hint for recruiters reviewing the score.",
    )

    st.markdown("---")
    if st.button("Load demo profile", use_container_width=True):
        st.session_state.job_description = SAMPLE_JOB_DESCRIPTION
        st.session_state.resume_text = SAMPLE_RESUME
        st.session_state.latest_result = None
        st.session_state.latest_inputs = None
        st.rerun()

    if st.button("Clear workspace", use_container_width=True):
        st.session_state.job_description = ""
        st.session_state.resume_text = ""
        st.session_state.latest_result = None
        st.session_state.latest_inputs = None
        st.rerun()

    if not groq_api_key:
        st.caption(f"Setup needed: add GROQ_API_KEY to {api_key_source}.")

st.markdown(
    f"""
    <section class="hero">
        <div class="hero-top">
            <div>
                <div class="eyebrow">Recruiting intelligence workspace</div>
                <h1>SignalHire AI</h1>
            </div>
            <div class="status-pill">{'Key loaded from file' if groq_api_key else 'Add key file to run analysis'}</div>
        </div>
        <p>Compare a role against a candidate profile with a polished scorecard, evidence-first skill mapping, and a recruiter-ready recommendation.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

render_stat_grid(st.session_state.job_description, st.session_state.resume_text)

left_col, right_col = st.columns(2, gap="large")

with left_col:
    st.markdown(
        """
        <div class="input-shell">
            <div class="section-label">Role Intake</div>
            <div class="input-title">Job description</div>
            <div class="input-help">Paste the responsibilities, requirements, seniority expectations, and must-have skills.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    job_description = st.text_area(
        "Job description",
        key="job_description",
        height=360,
        label_visibility="collapsed",
        placeholder="Paste the job description here...",
    )

with right_col:
    st.markdown(
        """
        <div class="input-shell">
            <div class="section-label">Candidate Intake</div>
            <div class="input-title">Candidate resume</div>
            <div class="input-help">Paste the resume, LinkedIn summary, project notes, or recruiter screen transcript.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    resume_text = st.text_area(
        "Candidate resume",
        key="resume_text",
        height=360,
        label_visibility="collapsed",
        placeholder="Paste the candidate profile here...",
    )

action_col, note_col = st.columns([0.34, 0.66], gap="large")
with action_col:
    analyze_clicked = st.button("Analyze candidate match", type="primary", use_container_width=True)
with note_col:
    st.markdown(
        f"""
        <div class="empty-state">
            Lens: <b>{hiring_lens}</b> | Strictness: <b>{strictness}/5</b>. The score is a decision aid, not an automated hiring decision.
        </div>
        """,
        unsafe_allow_html=True,
    )

if analyze_clicked:
    if not groq_api_key:
        st.error(f"Add a valid GROQ_API_KEY to {API_KEY_FILE}, then run the analysis again.")
    elif not job_description.strip() or not resume_text.strip():
        st.warning("Please fill in both the job description and the candidate resume.")
    else:
        with st.spinner("Building the match scorecard..."):
            try:
                result = analyze_match(groq_api_key, job_description, resume_text, hiring_lens)
                st.session_state.latest_result = result
                st.session_state.latest_inputs = {
                    "job_description": job_description,
                    "resume_text": resume_text,
                    "hiring_lens": hiring_lens,
                }
            except Exception as exc:
                st.session_state.latest_result = None
                st.session_state.latest_inputs = None
                st.error(format_analysis_error(exc, api_key_source))

result = st.session_state.get("latest_result")

st.markdown("### Evaluation Dashboard")
if result:
    result_is_stale = st.session_state.latest_inputs != {
        "job_description": job_description,
        "resume_text": resume_text,
        "hiring_lens": hiring_lens,
    }
    if result_is_stale:
        st.warning("Inputs changed after the last analysis. Re-run the scorecard for the current profile.")

    score = result.get("score", 0)
    dash_left, dash_right = st.columns([0.42, 0.58], gap="large")

    with dash_left:
        render_score(score)

    with dash_right:
        st.markdown('<div class="result-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Recruiter Recommendation</div>', unsafe_allow_html=True)
        recommendation = escape(str(result.get("recommendation", "No recommendation provided.")))
        st.markdown(f'<div class="recommendation">{recommendation}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    match_col, missing_col = st.columns(2, gap="large")
    with match_col:
        st.markdown('<div class="result-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Evidence To Advance</div>', unsafe_allow_html=True)
        st.markdown("#### Matching skills")
        render_chip_list(result.get("matching_skills", []), "match")
        st.markdown("</div>", unsafe_allow_html=True)

    with missing_col:
        st.markdown('<div class="result-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Risks To Probe</div>', unsafe_allow_html=True)
        st.markdown("#### Missing skills")
        render_chip_list(result.get("missing_skills", []), "missing")
        st.markdown("</div>", unsafe_allow_html=True)
else:
    st.markdown(
        """
        <div class="empty-state">
            Run an analysis to generate a visual score, recruiter recommendation, matching strengths, and screening gaps.
        </div>
        """,
        unsafe_allow_html=True,
    )
