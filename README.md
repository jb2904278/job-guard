# JobGuard: Fake Job Posting Detection

JobGuard is a small machine-learning app that estimates how likely a job posting is to be fraudulent and shows which words and posting details raised the risk. It was built for the *AI for Software Developers* final project.

## How it works

1. **Features** (`src/features.py`): the title, company profile, description, requirements and benefits are cleaned and joined into one text field. Five yes/no flags are added: company logo, screening questions, remote job, company profile present, salary present.
2. **Models** (`src/models.py`):
   - Keyword baseline: counts scam phrases, adds 1 when there is no logo, and flags the posting at a score of 3 or more.
   - Logistic Regression on TF-IDF (single words and two-word phrases) plus the flags.
   - Random Forest on the same features.
   Both ML models use class weighting because only about 5% of postings are fraudulent.
3. **Training** (`train.py`): a stratified 80/20 split. The decision threshold is tuned on the training set with 5-fold cross-validation, models are scored on the test set, and the best model is saved by fraud-class F1.
4. **App** (`app.py`): a Streamlit form where you paste a posting and get a Low / Medium / High risk label, its probability, and the reasons behind it.
   - Each posting detail (logo, "About the company" section, screening questions, remote) is answered **Yes / No / Not sure**. For "Not sure", the app scores both answers and averages them, weighted by how common each is in the training data. It also shows the range of possible results.
   - You can upload the company logo from the posting. This sets "logo shown" to Yes, because the model only uses whether a logo is present, not the image.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download `fake_job_postings.csv` from the [Real / Fake Job Posting Prediction dataset on Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) and place it in `data/`.

## Run

```bash
python train.py --data data/fake_job_postings.csv   # trains, evaluates, writes results/ and models/
streamlit run app.py                                # opens the app in your browser
```

Training takes a few minutes on a laptop, and Random Forest is the slowest part.

## Outputs (`results/`)

| File | Contents |
| --- | --- |
| `metrics.csv`, `metrics.json` | Precision, recall, F1, PR-AUC, accuracy and threshold for each model |
| `model_comparison.png` | Fraud-class precision, recall and F1 for all three approaches |
| `pr_curves.png` | Precision-recall curves |
| `cm_*.png` | Confusion matrices |
| `top_features.png`, `top_*_features.csv` | Words that push toward fraudulent or real |
| `flag_rates.png` | How often each posting detail appears in real vs. fraudulent postings |
| `bias_check.csv` | False-positive rate and recall for postings with and without a logo or profile, and remote vs. on-site |
| `false_positives.csv`, `false_negatives.csv` | Examples for error analysis |

## Project structure

```
app.py              Streamlit interface
train.py            training and evaluation
src/features.py     text cleaning and feature flags (shared by train and app)
src/models.py       baseline, model pipelines, explanation helper
data/               dataset (not committed)
models/             saved model bundle (created by train.py)
results/            metrics and charts (created by train.py)
```

## Limitations

The data comes from postings made between 2012 and 2014, most of them in the US. The app is a study prototype and gives advice, not a verdict.
