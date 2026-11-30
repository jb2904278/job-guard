"""Shared feature preparation for JobGuard.

The same functions are used by train.py (training) and app.py (prediction),
so a posting is cleaned and encoded the same way in both places.
"""
import re

import pandas as pd

# Free-text fields that are joined into one "text" column
TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]

# Simple yes/no signals about the posting (0 or 1)
FLAG_COLS = [
    "has_company_logo",
    "has_questions",
    "telecommuting",
    "has_company_profile",
    "has_salary",
]

_HTML_TAG = re.compile(r"<[^>]+>")
_URL_TOKEN = re.compile(r"#url_[^#]*#", re.IGNORECASE)
_EMAIL_TOKEN = re.compile(r"#email_[^#]*#", re.IGNORECASE)
_PHONE_TOKEN = re.compile(r"#phone_[^#]*#", re.IGNORECASE)
_RAW_URL = re.compile(r"https?://\S+|www\.\S+")
_RAW_EMAIL = re.compile(r"\S+@\S+\.\S+")
_NON_ALNUM = re.compile(r"[^a-z0-9$ ]+")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, strip HTML, and turn masked links/emails/phones into plain words."""
    if not isinstance(text, str):
        return ""
    text = _HTML_TAG.sub(" ", text)
    # The dataset masks contact details as #URL_...#, #EMAIL_...#, #PHONE_...#
    text = _URL_TOKEN.sub(" urltoken ", text)
    text = _EMAIL_TOKEN.sub(" emailtoken ", text)
    text = _PHONE_TOKEN.sub(" phonetoken ", text)
    # Unmasked versions typed into the app get the same tokens
    text = _RAW_URL.sub(" urltoken ", text)
    text = _RAW_EMAIL.sub(" emailtoken ", text)
    text = text.lower()
    text = _NON_ALNUM.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def _filled(series: pd.Series) -> pd.Series:
    """1 if the field has real content, else 0."""
    return series.fillna("").astype(str).str.strip().ne("").astype(int)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw dataset rows into the model's input columns: text + flags."""
    out = pd.DataFrame(index=df.index)
    joined = df.reindex(columns=TEXT_COLS).fillna("").astype(str).agg(" ".join, axis=1)
    out["text"] = joined.map(clean_text)

    for col in ["has_company_logo", "has_questions", "telecommuting"]:
        out[col] = pd.to_numeric(df.get(col, 0), errors="coerce").fillna(0).astype(int)
    out["has_company_profile"] = _filled(df.get("company_profile", pd.Series("", index=df.index)))
    out["has_salary"] = _filled(df.get("salary_range", pd.Series("", index=df.index)))
    return out


def prepare_single(title="", company_profile="", description="", requirements="",
                   benefits="", has_company_logo=False, has_questions=False,
                   telecommuting=False, salary_range="") -> pd.DataFrame:
    """Build a one-row input from the fields typed into the app."""
    row = pd.DataFrame([{
        "title": title,
        "company_profile": company_profile,
        "description": description,
        "requirements": requirements,
        "benefits": benefits,
        "has_company_logo": int(has_company_logo),
        "has_questions": int(has_questions),
        "telecommuting": int(telecommuting),
        "salary_range": salary_range,
    }])
    return prepare(row)
