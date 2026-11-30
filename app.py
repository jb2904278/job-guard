"""JobGuard - Streamlit app that scores a job posting for fraud risk.

Run:  streamlit run app.py
(train.py must be run first to create models/jobguard.joblib)
"""
from pathlib import Path

import joblib
import streamlit as st

from src.features import prepare_single
from src.models import explain

MODEL_PATH = Path("models/jobguard.joblib")

EXAMPLES = {
    "(blank)": {},
    "Example: suspicious posting": {
        "title": "Data Entry Clerk - Work From Home - $45/hr",
        "company_profile": "",
        "description": ("Earn up to $2,000 weekly from home! No experience needed. Immediate start. "
                        "We will send you a cheque to buy your home office equipment from our "
                        "approved vendor. Contact our hiring manager on Telegram to begin."),
        "requirements": "Must have a computer and internet. Must be available immediately.",
        "benefits": "Weekly pay, flexible hours",
        "has_company_logo": False, "has_questions": False, "telecommuting": True,
        "salary_range": "",
    },
    "Example: ordinary posting": {
        "title": "Junior Software Developer",
        "company_profile": ("We are a 60-person software company in Toronto building scheduling "
                            "tools for clinics and hospitals."),
        "description": ("You will join our platform team to build and test features in Python and "
                        "React, take part in code reviews and work with product managers on the "
                        "roadmap."),
        "requirements": ("Diploma or degree in computer science or related field. Experience with "
                         "Git, SQL and one web framework."),
        "benefits": "Health and dental, RRSP matching, learning budget",
        "has_company_logo": True, "has_questions": True, "telecommuting": False,
        "salary_range": "60000-70000",
    },
}


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


def risk_band(p, thr):
    if p >= thr:
        return "High", "#d93f3f"
    if p >= thr / 2:
        return "Medium", "#e3a008"
    return "Low", "#1f9d6b"


st.set_page_config(page_title="JobGuard", page_icon="🛡️", layout="centered")
st.title("JobGuard")
st.caption("Estimates how likely a job posting is to be fraudulent. "
           "Advisory only: always verify the employer yourself.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train.py` first to create models/jobguard.joblib.")
    st.stop()

bundle = load_bundle()

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(bundle["models"]),
                              index=list(bundle["models"]).index(bundle["best"]))
    m = bundle["metrics"][model_name]
    st.markdown(f"**Test-set results**  \nPrecision {m['precision']:.2f} · "
                f"Recall {m['recall']:.2f} · F1 {m['f1']:.2f}")
    default_thr = float(bundle["thresholds"][model_name])
    thr = st.slider("Decision threshold", 0.05, 0.95, round(default_thr, 2), 0.01,
                    help="Lower = catch more scams but flag more real postings.")
    example = st.selectbox("Load an example", list(EXAMPLES))

ex = EXAMPLES[example]
with st.form("posting"):
    title = st.text_input("Job title", ex.get("title", ""))
    company_profile = st.text_area("Company profile", ex.get("company_profile", ""), height=80)
    description = st.text_area("Job description", ex.get("description", ""), height=160)
    requirements = st.text_area("Requirements", ex.get("requirements", ""), height=80)
    benefits = st.text_area("Benefits", ex.get("benefits", ""), height=60)
    salary_range = st.text_input("Salary range (leave blank if not listed)",
                                 ex.get("salary_range", ""))
    c1, c2, c3 = st.columns(3)
    has_logo = c1.checkbox("Company logo shown", ex.get("has_company_logo", False))
    has_questions = c2.checkbox("Screening questions", ex.get("has_questions", False))
    remote = c3.checkbox("Remote job", ex.get("telecommuting", False))
    submitted = st.form_submit_button("Check posting", type="primary")

if submitted:
    if not (title or description):
        st.warning("Enter at least a job title or description.")
        st.stop()

    X = prepare_single(title, company_profile, description, requirements, benefits,
                       has_logo, has_questions, remote, salary_range)
    model = bundle["models"][model_name]
    p = float(model.predict_proba(X)[0, 1])
    band, color = risk_band(p, thr)

    st.markdown(
        f"<div style='padding:16px;border-radius:10px;background:{color}1a;"
        f"border-left:6px solid {color}'>"
        f"<div style='font-size:14px;color:#555'>Fraud risk</div>"
        f"<div style='font-size:32px;font-weight:700;color:{color}'>{band}</div>"
        f"<div style='font-size:14px'>Estimated probability: {p:.0%} "
        f"(threshold {thr:.2f}, model: {model_name})</div></div>",
        unsafe_allow_html=True)

    st.subheader("Why?")
    reasons = explain(bundle["models"]["Logistic Regression"], X)
    if reasons:
        st.write("Words and details that raised the risk (Logistic Regression weights):")
        for feat, w in reasons:
            st.markdown(f"- `{feat}`  (+{w:.2f})")
    else:
        st.write("No individual words strongly pushed this posting toward fraud.")

    missing = [label for flag, label in [(has_logo, "no company logo"),
                                         (bool(company_profile.strip()), "no company profile"),
                                         (has_questions, "no screening questions")] if not flag]
    if missing:
        st.write("Missing details that are more common in fraudulent postings: "
                 + ", ".join(missing) + ".")

    st.info("JobGuard is a study prototype trained on 2012-2014 postings. "
            "It can be wrong in both directions; use it as a prompt to check, not a verdict.")
