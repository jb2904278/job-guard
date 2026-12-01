"""Model definitions for JobGuard: a keyword baseline and two ML pipelines."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features import FLAG_COLS

RANDOM_STATE = 42

# Phrases commonly linked to employment scams (used only by the baseline)
SCAM_KEYWORDS = [
    "work from home", "earn", "no experience", "data entry", "cash",
    "weekly pay", "immediate start", "urgent", "easy money", "wire",
    "money transfer", "upfront", "training fee", "personal assistant",
    "home based", "online", "per hour", "income", "$",
]


class KeywordBaseline(BaseEstimator, ClassifierMixin):
    """Rule-based baseline: counts scam keywords and adds 1 if there is no logo.

    A posting is flagged when its score reaches `min_score`. This is what a
    simple non-AI filter would do, so the ML models are compared against it.
    """

    def __init__(self, keywords=None, min_score=3):
        self.keywords = keywords
        self.min_score = min_score

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def score_postings(self, X: pd.DataFrame) -> np.ndarray:
        words = self.keywords or SCAM_KEYWORDS
        text = X["text"]
        hits = sum(text.str.contains(w, regex=False).astype(int) for w in words)
        return (hits + (1 - X["has_company_logo"])).to_numpy()

    def predict_proba(self, X):
        # Turn the integer score into a 0-1 value so it can share the PR curve code
        s = self.score_postings(X)
        p = np.clip(s / (2 * self.min_score), 0, 1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.score_postings(X) >= self.min_score).astype(int)


def _features():
    return ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9,
                                 max_features=50000, stop_words="english",
                                 sublinear_tf=True), "text"),
        ("flags", "passthrough", FLAG_COLS),
    ])


def logistic_regression() -> Pipeline:
    return Pipeline([
        ("features", _features()),
        ("clf", LogisticRegression(C=4.0, class_weight="balanced",
                                   max_iter=3000, solver="liblinear")),
    ])


def random_forest() -> Pipeline:
    return Pipeline([
        ("features", _features()),
        ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                       min_samples_leaf=1, n_jobs=-1,
                                       random_state=RANDOM_STATE)),
    ])


def feature_names(pipeline: Pipeline) -> np.ndarray:
    ct = pipeline.named_steps["features"]
    words = ct.named_transformers_["text"].get_feature_names_out()
    return np.concatenate([words, np.array([f"[{c}]" for c in FLAG_COLS])])


def explain(lr_pipeline: Pipeline, X_one: pd.DataFrame, top_n: int = 8):
    """Return the features that pushed this posting most toward 'fraudulent'.

    Works on a Logistic Regression pipeline: contribution = feature value x weight.
    """
    vec = lr_pipeline.named_steps["features"].transform(X_one)
    coefs = lr_pipeline.named_steps["clf"].coef_[0]
    names = feature_names(lr_pipeline)
    row = vec.tocsr() if hasattr(vec, "tocsr") else vec
    idx = row.nonzero()[1]
    contrib = np.asarray(row[0, idx].todense()).ravel() * coefs[idx] if hasattr(row, "todense") \
        else row[0, idx] * coefs[idx]
    order = np.argsort(contrib)[::-1]
    return [(names[idx[i]], float(contrib[i])) for i in order[:top_n] if contrib[i] > 0]


def forest_votes(rf_pipeline: Pipeline, X_one: pd.DataFrame):
    """How many trees in the Random Forest vote 'fraudulent' for this posting."""
    vec = rf_pipeline.named_steps["features"].transform(X_one)
    trees = rf_pipeline.named_steps["clf"].estimators_
    votes = sum(int(t.predict(vec)[0] == 1) for t in trees)
    return votes, len(trees)


def forest_top_features(rf_pipeline: Pipeline, X_one: pd.DataFrame, top_n: int = 8):
    """Features present in this posting that the forest relies on most overall.

    Random Forest has no per-word weights; feature importance says how much each
    feature helps the trees split real from fraudulent postings across the data.
    """
    vec = rf_pipeline.named_steps["features"].transform(X_one)
    row = vec.tocsr() if hasattr(vec, "tocsr") else vec
    present = row.nonzero()[1]
    imp = rf_pipeline.named_steps["clf"].feature_importances_
    names = feature_names(rf_pipeline)
    order = present[np.argsort(imp[present])[::-1]]
    return [(names[i], float(imp[i])) for i in order[:top_n] if imp[i] > 0]
