"""JobGuard - Streamlit app that scores a job posting for fraud risk.

Run:  streamlit run app.py
(train.py must be run first to create models/jobguard.joblib)
"""
import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.features import prepare_single
from src.models import explain, forest_top_features, forest_votes

MODEL_PATH = Path("models/jobguard.joblib")

# The four yes/no details the model uses, and the question shown for each
DETAILS = [
    ("has_company_logo", "Is a company logo shown on the posting?"),
    ("has_company_profile", "Does the posting have an “About the company” section?"),
    ("has_questions", "Does it ask screening questions when you apply?"),
    ("telecommuting", "Is it a remote / work-from-home job?"),
]
ANSWERS = ["Not sure", "Yes", "No"]

# Used if an older model file has no saved rates (values from the training set)
DEFAULT_PRIOR = {"has_company_logo": 0.793, "has_company_profile": 0.813,
                 "has_questions": 0.493, "telecommuting": 0.042}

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
        "salary_range": "",
        "answers": {"has_company_logo": "No", "has_company_profile": "No",
                    "has_questions": "No", "telecommuting": "Yes"},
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
        "salary_range": "60000-70000",
        "answers": {"has_company_logo": "Yes", "has_company_profile": "Yes",
                    "has_questions": "Yes", "telecommuting": "No"},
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


def score(model, X, known, prior):
    """Fraud probability when some details are unknown.

    Every combination of the unknown yes/no details is scored and the results are
    averaged, weighted by how common each answer is in the training data.
    Returns (expected probability, lowest, highest).
    """
    unknown = [f for f, v in known.items() if v is None]
    rows, weights = [], []
    for combo in itertools.product([0, 1], repeat=len(unknown)):
        row = X.copy()
        w = 1.0
        for f in known:
            if known[f] is not None:
                row[f] = known[f]
        for f, v in zip(unknown, combo):
            row[f] = v
            w *= prior[f] if v else 1 - prior[f]
        rows.append(row)
        weights.append(w)
    probs = model.predict_proba(pd.concat(rows, ignore_index=True))[:, 1]
    weights = np.array(weights)
    return float(np.dot(probs, weights) / weights.sum()), float(probs.min()), float(probs.max())


st.set_page_config(page_title="JobGuard", page_icon="🛡️", layout="centered")
st.title("JobGuard")
st.caption("Estimates how likely a job posting is to be fraudulent. "
           "Advisory only: always verify the employer yourself.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train.py` first to create models/jobguard.joblib.")
    st.stop()

bundle = load_bundle()
prior = bundle.get("flag_prior", DEFAULT_PRIOR)

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(bundle["models"]),
                              index=list(bundle["models"]).index(bundle["best"]))
    m = bundle["metrics"][model_name]
    st.markdown(f"**Test-set results (fraud class)**  \nPrecision {m['precision']:.2f} · "
                f"Recall {m['recall']:.2f} · F1 {m['f1']:.2f}"
                + (f"  \nAccuracy {m['accuracy']:.3f}" if "accuracy" in m else ""))
    st.caption("Accuracy is high for every model because 95% of postings are real: "
               "a model that never flags anything is already 95.2% accurate. "
               "Precision, recall and F1 show how well scams are actually caught.")
    default_thr = float(bundle["thresholds"][model_name])
    thr = st.slider("Decision threshold", 0.05, 0.95, round(default_thr, 2), 0.01,
                    help="The fraud probability is compared with this value. "
                         "At or above it: High risk. Above half of it: Medium. Below: Low. "
                         "It changes the risk label only, not the probability or the reasons. "
                         "Lower = catch more scams but flag more real postings.")
    st.caption(f"Default {default_thr:.2f} was tuned by cross-validation to give the best F1.")
    example = st.selectbox("Load an example", list(EXAMPLES))

ex = EXAMPLES[example]
ex_answers = ex.get("answers", {})

with st.form("posting"):
    st.subheader("1. Posting text")
    title = st.text_input("Job title", ex.get("title", ""))
    description = st.text_area(
        "Job description", ex.get("description", ""), height=180,
        help="You can paste the whole posting here if it isn't split into sections.")
    company_profile = st.text_area("About the company (if the posting has one)",
                                   ex.get("company_profile", ""), height=80)
    requirements = st.text_area("Requirements", ex.get("requirements", ""), height=80)
    benefits = st.text_area("Benefits", ex.get("benefits", ""), height=60)
    salary_range = st.text_input("Salary range (leave blank if not listed)",
                                 ex.get("salary_range", ""))

    st.subheader("2. Posting details")
    st.caption("Answer what you can see on the posting. “Not sure” is fine: "
               "the app then averages over both answers.")
    logo_file = st.file_uploader("Company logo from the posting (optional)",
                                 type=["png", "jpg", "jpeg", "webp", "gif"],
                                 help="Uploading a logo sets “logo shown” to Yes. The model "
                                      "uses whether a logo is present, not the image itself.")
    answers = {}
    for flag, question in DETAILS:
        default = ex_answers.get(flag, "Not sure")
        answers[flag] = st.radio(question, ANSWERS, index=ANSWERS.index(default),
                                 horizontal=True, key=f"{flag}-{example}")
    submitted = st.form_submit_button("Check posting", type="primary")

if submitted:
    if not (title or description):
        st.warning("Enter at least a job title or description.")
        st.stop()

    # Turn answers into 1 / 0 / None (unknown)
    known = {f: {"Yes": 1, "No": 0, "Not sure": None}[a] for f, a in answers.items()}
    if logo_file is not None:
        known["has_company_logo"] = 1
    if known["has_company_profile"] is None and company_profile.strip():
        known["has_company_profile"] = 1

    X = prepare_single(title, company_profile, description, requirements, benefits,
                       salary_range=salary_range)
    model = bundle["models"][model_name]
    p, p_low, p_high = score(model, X, known, prior)
    band, color = risk_band(p, thr)

    unsure = [q for (f, q) in DETAILS if known[f] is None]
    range_text = (f"<br>Between {p_low:.0%} and {p_high:.0%} depending on the "
                  f"“Not sure” answers" if unsure and p_high - p_low >= 0.05 else "")
    st.markdown(
        f"<div style='padding:16px;border-radius:10px;background:{color}1a;"
        f"border-left:6px solid {color}'>"
        f"<div style='font-size:14px;color:#555'>Fraud risk</div>"
        f"<div style='font-size:32px;font-weight:700;color:{color}'>{band}</div>"
        f"<div style='font-size:14px'>Estimated probability: {p:.0%} "
        f"(model: {model_name})<br>Label rule: High if ≥ {thr:.2f} (threshold), "
        f"Medium if ≥ {thr / 2:.2f}, otherwise Low{range_text}</div></div>",
        unsafe_allow_html=True)

    if logo_file is not None:
        st.image(logo_file, caption="Uploaded logo", width=120)

    st.subheader("Why?")
    # Unknown details use their average value from the training data
    X_exp = X.copy()
    for f, v in known.items():
        X_exp[f] = prior[f] if v is None else v

    if model_name == "Random Forest":
        votes, n_trees = forest_votes(model, X_exp)
        st.write(f"**{votes} of {n_trees} trees** voted *fraudulent* "
                 f"({votes / n_trees:.0%} of the vote).")
        st.caption(f"A plain majority vote would need {n_trees // 2 + 1} trees. JobGuard "
                   f"instead compares the forest's probability with the tuned threshold "
                   f"({thr:.2f}), because fraud is rare and a strict majority misses many scams.")
        top = forest_top_features(model, X_exp)
        if top:
            st.write("Words and details in this posting that the forest relies on most "
                     "(feature importance; Random Forest has no per-word weights, so these "
                     "show what matters, not which direction it pushes):")
            for feat, imp in top:
                st.markdown(f"- `{feat}`  (importance {imp:.4f})")
    else:
        reasons = explain(model, X_exp)
        if reasons:
            st.write("Words and details that raised the risk (Logistic Regression weights: "
                     "each feature in the posting × its learned weight):")
            for feat, w in reasons:
                st.markdown(f"- `{feat}`  (+{w:.2f})")
        else:
            st.write("No individual words strongly pushed this posting toward fraud.")

    missing = [label for f, label in [("has_company_logo", "no company logo"),
                                      ("has_company_profile", "no “About the company” section"),
                                      ("has_questions", "no screening questions")]
               if known[f] == 0]
    if missing:
        st.write("Your answers that raised the risk (these details are inputs to the "
                 "model): "
                 + ", ".join(missing) + ".")
    if unsure:
        st.write("Answering the “Not sure” questions will make the result more precise.")

    st.info("JobGuard is a study prototype trained on 2012–2014 postings, mostly from the US. "
            "It is less reliable for office and administrative jobs, which were common scam "
            "targets in that data. Use it as a prompt to check, not a verdict.")
