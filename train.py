"""Train and evaluate JobGuard models.

Usage:
    python train.py --data data/fake_job_postings.csv

Outputs:
    models/jobguard.joblib   saved models + decision thresholds (used by app.py)
    results/                 metrics, charts and error examples for the report
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.features import prepare
from src.models import (RANDOM_STATE, KeywordBaseline, feature_names, logistic_regression,
                        random_forest)

RESULTS = Path("results")
MODELS = Path("models")

COLORS = {"Keyword baseline": "#9aa0a6", "Logistic Regression": "#2a6fdb",
          "Random Forest": "#1f9d6b"}


def best_threshold(y_true, proba):
    """Pick the probability cut-off with the highest F1 for the fraud class."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i])


def scores(y_true, y_pred, proba):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "pr_auc": average_precision_score(y_true, proba),
    }


def main(data_path: str, test_size: float):
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    raw = pd.read_csv(data_path)
    y = raw["fraudulent"].astype(int)
    X = prepare(raw)
    print(f"Loaded {len(raw):,} postings, {y.sum():,} fraudulent ({y.mean():.1%})")

    # ---- Dataset overview chart ------------------------------------------------
    flag_rates = pd.DataFrame({
        "Real": X[y == 0][["has_company_logo", "has_company_profile", "has_salary",
                            "has_questions", "telecommuting"]].mean(),
        "Fraudulent": X[y == 1][["has_company_logo", "has_company_profile", "has_salary",
                                  "has_questions", "telecommuting"]].mean(),
    })
    flag_rates.to_csv(RESULTS / "flag_rates.csv")
    ax = flag_rates.mul(100).plot.barh(color=["#2a6fdb", "#d93f3f"], figsize=(7, 3.6))
    ax.set_xlabel("% of postings")
    ax.set_title("How often each posting detail is present")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(RESULTS / "flag_rates.png", dpi=160)
    plt.close()

    # ---- Split -----------------------------------------------------------------
    X_tr, X_te, y_tr, y_te, raw_tr, raw_te = train_test_split(
        X, y, raw, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
    print(f"Train {len(X_tr):,} / Test {len(X_te):,}")

    models = {
        "Keyword baseline": KeywordBaseline(),
        "Logistic Regression": logistic_regression(),
        "Random Forest": random_forest(),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, probas, thresholds, fitted = {}, {}, {}, {}

    for name, model in models.items():
        t0 = time.time()
        if name == "Keyword baseline":
            model.fit(X_tr, y_tr)
            proba = model.predict_proba(X_te)[:, 1]
            pred = model.predict(X_te)
            thr = None
        else:
            # Tune the threshold on training data only (5-fold out-of-fold predictions)
            oof = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
            thr = best_threshold(y_tr, oof)
            model.fit(X_tr, y_tr)
            proba = model.predict_proba(X_te)[:, 1]
            pred = (proba >= thr).astype(int)
        secs = time.time() - t0
        results[name] = {**scores(y_te, pred, proba), "threshold": thr, "train_seconds": secs}
        probas[name], thresholds[name], fitted[name] = proba, thr, model
        r = results[name]
        print(f"{name:20s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
              f"PR-AUC={r['pr_auc']:.3f} Acc={r['accuracy']:.3f}  ({secs:.0f}s)")

        cm = confusion_matrix(y_te, pred)
        results[name]["confusion_matrix"] = cm.tolist()
        disp = ConfusionMatrixDisplay(cm, display_labels=["Real", "Fraudulent"])
        disp.plot(cmap="Blues", colorbar=False, values_format="d")
        plt.title(name)
        plt.tight_layout()
        plt.savefig(RESULTS / f"cm_{name.lower().replace(' ', '_')}.png", dpi=160)
        plt.close()

    # Effect of threshold tuning (what the default 0.5 cut-off would have given)
    for name in ["Logistic Regression", "Random Forest"]:
        pred05 = (probas[name] >= 0.5).astype(int)
        results[name]["at_0.5"] = scores(y_te, pred05, probas[name])

    # ---- Metrics table + charts ------------------------------------------------
    table = pd.DataFrame(results).T[["precision", "recall", "f1", "pr_auc", "accuracy",
                                     "threshold", "train_seconds"]]
    table.to_csv(RESULTS / "metrics.csv")
    with open(RESULTS / "metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    metric_cols = ["precision", "recall", "f1"]
    width = 0.26
    for i, name in enumerate(results):
        vals = [results[name][m] for m in metric_cols]
        bars = ax.bar(np.arange(3) + (i - 1) * width, vals, width, label=name,
                      color=COLORS[name])
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(np.arange(3), ["Precision", "Recall", "F1-score"])
    ax.set_ylim(0, 1.1)
    ax.set_title("Fraud-class scores on the held-out test set")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(RESULTS / "model_comparison.png", dpi=160)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, proba in probas.items():
        p, r, _ = precision_recall_curve(y_te, proba)
        ax.plot(r, p, label=f"{name} (AUC {results[name]['pr_auc']:.2f})", color=COLORS[name])
    ax.axhline(y_te.mean(), ls="--", color="#bbb", lw=1, label=f"Random guess ({y_te.mean():.2f})")
    ax.set_xlabel("Recall (share of scams caught)")
    ax.set_ylabel("Precision (share of flags that are scams)")
    ax.set_title("Precision-recall curves")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(RESULTS / "pr_curves.png", dpi=160)
    plt.close()

    # ---- Most influential words (Logistic Regression) ---------------------------
    lr = fitted["Logistic Regression"]
    names = feature_names(lr)
    coefs = lr.named_steps["clf"].coef_[0]
    order = np.argsort(coefs)
    top_fraud = pd.DataFrame({"feature": names[order[::-1][:20]], "weight": coefs[order[::-1][:20]]})
    top_real = pd.DataFrame({"feature": names[order[:20]], "weight": coefs[order[:20]]})
    top_fraud.to_csv(RESULTS / "top_fraud_features.csv", index=False)
    top_real.to_csv(RESULTS / "top_real_features.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, df, color, title in [(axes[0], top_fraud.head(15), "#d93f3f", "Push toward FRAUDULENT"),
                                 (axes[1], top_real.head(15), "#2a6fdb", "Push toward REAL")]:
        ax.barh(df["feature"][::-1], df["weight"].abs()[::-1], color=color)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("|weight|")
        ax.spines[["top", "right"]].set_visible(False)
    plt.suptitle("Logistic Regression: most influential features")
    plt.tight_layout()
    plt.savefig(RESULTS / "top_features.png", dpi=160)
    plt.close()

    # ---- Pick the best model by fraud-class F1 ---------------------------------
    ml_names = ["Logistic Regression", "Random Forest"]
    best = max(ml_names, key=lambda n: results[n]["f1"])
    print(f"Best model: {best}")

    # ---- Duplicate check: many scams reuse the same text -----------------------
    # Re-score only test postings whose description never appears in training,
    # to see how the models do on genuinely new wording.
    def _desc(df):
        return df["description"].fillna("").str.strip()
    seen = set(_desc(raw_tr)) - {""}
    unseen = ~_desc(raw_te).isin(seen).to_numpy()
    dup = {"test_postings": int(len(y_te)), "unseen_postings": int(unseen.sum()),
           "fraud_in_test": int(y_te.sum()),
           "fraud_with_duplicate_in_train": int((~unseen & (y_te.to_numpy() == 1)).sum())}
    for name in results:
        if thresholds[name] is None:
            pred_u = models[name].predict(X_te)[unseen]
        else:
            pred_u = (probas[name][unseen] >= thresholds[name]).astype(int)
        dup[name] = scores(y_te.to_numpy()[unseen], pred_u, probas[name][unseen])
    with open(RESULTS / "duplicate_check.json", "w") as f:
        json.dump(dup, f, indent=2, default=float)
    print(f"Unseen-description test set: {dup['unseen_postings']:,} postings")
    for name in results:
        r = dup[name]
        print(f"  {name:20s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}")

    # ---- Bias check: error rates for postings with and without a logo ----------
    best_pred = (probas[best] >= thresholds[best]).astype(int)
    rows = []
    for col, label in [("has_company_logo", "Company logo"),
                       ("has_company_profile", "Company profile"),
                       ("telecommuting", "Remote job")]:
        for val in [1, 0]:
            m = (X_te[col] == val).to_numpy()
            yt, yp = y_te.to_numpy()[m], best_pred[m]
            real = yt == 0
            fraud = yt == 1
            rows.append({
                "group": f"{label}: {'yes' if val else 'no'}",
                "postings": int(m.sum()),
                "fraud_rate": float(yt.mean()),
                "false_positive_rate": float((yp[real] == 1).mean()) if real.any() else np.nan,
                "recall": float((yp[fraud] == 1).mean()) if fraud.any() else np.nan,
            })
    bias = pd.DataFrame(rows)
    bias.to_csv(RESULTS / "bias_check.csv", index=False)
    print(bias.to_string(index=False))

    # ---- Error examples for the report -----------------------------------------
    err = raw_te[["title", "location", "company_profile", "description"]].copy()
    err["actual"] = y_te.values
    err["probability"] = probas[best]
    err["predicted"] = best_pred
    fp = err[(err.actual == 0) & (err.predicted == 1)].sort_values("probability", ascending=False)
    fn = err[(err.actual == 1) & (err.predicted == 0)].sort_values("probability")
    for df, fname in [(fp, "false_positives.csv"), (fn, "false_negatives.csv")]:
        out = df.head(15).copy()
        out["description"] = out["description"].fillna("").str.slice(0, 300)
        out["company_profile"] = out["company_profile"].fillna("").str.slice(0, 150)
        out.to_csv(RESULTS / fname, index=False)

    # ---- Save for the app -------------------------------------------------------
    # Refit nothing: the app uses exactly the models evaluated above.
    joblib.dump({
        "best": best,
        "models": {n: fitted[n] for n in ml_names},
        "thresholds": {n: thresholds[n] for n in ml_names},
        # How common each detail is in training data; the app uses these
        # when the user answers "Not sure".
        "flag_prior": X_tr[["has_company_logo", "has_company_profile", "has_questions",
                            "telecommuting"]].mean().round(3).to_dict(),
        "metrics": {n: {k: results[n][k] for k in ["precision", "recall", "f1", "pr_auc", "accuracy"]}
                    for n in ml_names},
    }, MODELS / "jobguard.joblib", compress=3)
    print(f"Saved models/jobguard.joblib and charts in results/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/fake_job_postings.csv")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    main(args.data, args.test_size)
