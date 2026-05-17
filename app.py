import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import json
import os

# Page Configuration
st.set_page_config(
    page_title="AI Recruitment Matcher",
    page_icon="💼",
    layout="wide"
)

st.title("💼 AI Recruitment Matcher")
st.markdown("Instantly analyze how well a candidate's resume aligns with a job description using Llama 3.")
st.markdown("---")

# Sidebar for API Key
st.sidebar.header("Configuration")
groq_api_key = st.sidebar.text_input(
    "Enter Groq API Key",
    type="password",
    help="Get your key from console.groq.com."
)

if not groq_api_key:
    try:
        groq_api_key = st.secrets.get("GROQ_API_KEY", "") or os.environ.get("GROQ_API_KEY", "")
    except:
        groq_api_key = os.environ.get("GROQ_API_KEY", "")

# Main Input Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Job Description")
    job_description = st.text_area(
        "Paste the job requirements here:",
        height=300,
        placeholder="We are looking for a Python Developer with experience in Streamlit, LangChain..."
    )

with col2:
    st.subheader("📄 Candidate Resume")
    resume_text = st.text_area(
        "Paste the resume text here:",
        height=300,
        placeholder="John Doe\nPython Engineer with 3 years of experience building AI tools..."
    )

# Analysis Button
if st.button("🚀 Analyze Match", type="primary"):
    if not groq_api_key:
        st.error("Please provide a Groq API Key in the sidebar.")
    elif not job_description.strip() or not resume_text.strip():
        st.warning("Please fill in both the Job Description and the Candidate Resume.")
    else:
        with st.spinner("Analyzing profile compatibility..."):
            try:
                llm = ChatGroq(
                    groq_api_key=groq_api_key,
                    model_name="llama-3.3-70b-versatile",
                    temperature=0.1
                )

                system_prompt = """You are an expert AI Technical Recruiter. Compare the candidate resume against the job description.

You MUST respond ONLY with a raw JSON object with this exact structure, no extra text:
{{
  "score": 85,
  "matching_skills": ["SkillA", "SkillB"],
  "missing_skills": ["SkillC", "SkillD"],
  "recommendation": "A 2-3 sentence summary on whether to shortlist the candidate and why."
}}"""

                prompt = ChatPromptTemplate.from_messages([
                    ("system", system_prompt),
                    ("user", "JOB DESCRIPTION:\n{jd}\n\n-----\n\nRESUME:\n{resume}")
                ])

                chain = prompt | llm
                response = chain.invoke({"jd": job_description, "resume": resume_text})

                try:
                    clean_content = response.content.strip()
                    if clean_content.startswith("```json"):
                        clean_content = clean_content[7:]
                    if clean_content.startswith("```"):
                        clean_content = clean_content[3:]
                    if clean_content.endswith("```"):
                        clean_content = clean_content[:-3]
                    clean_content = clean_content.strip()
                    result = json.loads(clean_content)
                except Exception as parse_err:
                    st.error("Failed to parse the AI model's output.")
                    st.text(response.content)
                    result = None

                if result:
                    st.success("Analysis Complete!")
                    st.markdown("### 📊 Evaluation Dashboard")
                    score = result.get("score", 0)
                    st.metric(label="Overall Match Score", value=f"{score} / 100")

                    scol1, scol2 = st.columns(2)
                    with scol1:
                        st.markdown("#### ✅ Matching Skills")
                        for skill in result.get("matching_skills", []):
                            st.markdown(f"- **{skill}**")
                    with scol2:
                        st.markdown("#### ❌ Missing Skills")
                        for skill in result.get("missing_skills", []):
                            st.markdown(f"- {skill}")

                    st.markdown("---")
                    st.markdown("#### 🤖 AI Recruiter Recommendation")
                    st.info(result.get("recommendation", "No recommendation provided."))

            except Exception as e:
                st.error(f"An error occurred: {str(e)}")