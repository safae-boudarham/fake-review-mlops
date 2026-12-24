# Fake Review Detection — MLOps (Week 1)

A binary English hotel-review classifier: **truthful** or **deceptive**. Academic
project for MLOps, filière IASD, 2026–2027, Prof. Mohamed Tammal. This baseline
uses only TF-IDF and Logistic Regression. The four notebooks mirror the
teacher's Chapter 7 example. The scripts are the single source of truth.

## 1. Architecture and pipeline

```text
data/raw/reviews.csv
    |  python -m src.data.process
data/processed/cleaned.csv
    |  python -m src.features.build_features
    +-- data/processed/train.csv + test.csv
    +-- data/processed/features_train.npz + features_test.npz
    +-- models/preprocessor.pkl
    |  python -m src.models.train
    +-- models/model.pkl + manifest.json
    +-- metrics.json
    +-- reports/evaluation.json + confusion_matrix.png
    |  python -m src.models.predict "..."
    -> local prediction (future API will reuse this function)
```

| Directory | Responsibility |
|---|---|
| data/raw | Verified original-corpus CSV, source README and license; never edit manually |
| data/processed | Rebuildable cleaned text, split metadata and sparse TF-IDF matrices |
| notebooks | 00 collection/cleaning, 01 EDA, 02 feature engineering, 03 experimentation |
| src/data | Download and canonical cleaning |
| src/features | Original-fold split, fit and save vectorizer, transform train and test |
| src/models | Fit logistic regression, evaluate, save and reload artifacts |
| models | Matched model, fitted preprocessor, checksums/version manifest |
| reports | Evaluation outputs, confusion matrix, weekly report |
| tests | Offline standard-library unittest suite |
| api, streamlit_app, src/monitoring, .github/workflows | Reserved for upcoming phases |

The teacher uses a dense features.csv for tabular data. TF-IDF is sparse,
so the equivalent is two NPZ matrices and two CSV files, with rows in the
same order. The sparse format is smaller and efficient. The split is made
**before fitting TF-IDF** (the reference house-price example fits its
preprocessor before splitting; that would leak test vocabulary/IDF here).

## 2. Dataset and license

Deceptive Opinion Spam Corpus v1.4, 1,600 English reviews of 20 Chicago hotels.
Labels: 800 truthful and 800 deceptive; each label has 400 positive and 400
negative reviews. Four original folds are used for training, fold 5 for
testing. Each fold contains four distinct hotels. Only review text is an
input; metadata including source, hotel, polarity, fold, ID and label
must never become features.

Original author download:
https://myleott.com/op_spam_v1.4.zip

Original archive and canonical CSV checksums are recorded in params.yaml.
The download script reads the ZIP without extracting executable files,
converts the text members to CSV, preserves review IDs and original text,
and verifies the full corpus. The CSV and processed datasets are derived
from the original corpus; the source README and license are preserved
under data/raw. The corpus is licensed CC BY-NC-SA 3.0; use and share the
data for this noncommercial academic project with attribution and the
same license. The reviews are not included in Git history.

References:
- M. Ott, Y. Choi, C. Cardie, J. T. Hancock (2011), Finding Deceptive Opinion
  Spam by Any Stretch of the Imagination: https://aclanthology.org/P11-1032/
- M. Ott, C. Cardie, J. T. Hancock (2013), Negative Deceptive Opinion Spam:
  https://aclanthology.org/N13-1053/

## 3. Installation — Windows PowerShell

Extract the ZIP, open the folder `fake-review-mlops` in VS Code, and open
a PowerShell terminal at the project root (where params.yaml is located).
Use Python 3.12, 64-bit. Do not run commands from inside src/ or notebooks/.

```powershell
py -3.12 --version
git --version
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The first two commands check tools; venv isolates dependencies, Activate
selects its interpreter, pip installs pinned packages, and pip check
verifies dependency consistency. If activation is blocked, use
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` and retry
activation, or use `.\.venv\Scripts\python.exe` in place of python.
In VS Code, choose .venv as Python interpreter and notebook kernel.

## 4. Execute Week 1 in order

```powershell
python -m src.data.download
python -m src.data.process
python -m src.features.build_features
python -m src.models.train
python -m unittest discover -s tests -v
python -m src.models.predict "The room was clean, the bed was comfortable, and the front desk was helpful."
Get-Content metrics.json
Get-Content reports/evaluation.json
```

1. Download validates the original archive and creates raw/reviews.csv. If the
   included verified CSV already exists it checks the SHA-256 and skips the download.
2. Process validates schema and labels, normalizes Unicode/case/whitespace,
   drops invalid blank text and same-label normalized duplicates, rejects
   contradictory labels. It never modifies raw/reviews.csv.
3. Featurize holds out original fold 5; TF-IDF fits on folds 1–4 only. It
   exports the exact same vocabulary/IDF needed at inference.
4. Train reads matrices plus matching labels, validates row/feature alignment,
   fits Logistic Regression (C=1, solver=liblinear, max_iter=1000, seed=42),
   evaluates the test fold and writes metrics and model artifacts.
5. unittest verifies normalization, duplicates, label contradictions, a
   non-overlapping split, training-only vocabulary, model reload and
   mismatch/invalid-input handling using small artificial fixtures.
6. Predict reloads the actual trained model and vectorizer (no fitting),
   outputs label and class probabilities; the final two commands show results.

Optional if the automatic download fails during setup: download
the original ZIP in your browser from the source URL, retain its name and run
`python -m src.data.download --archive "C:\Path\To\op_spam_v1.4.zip"`.
You can also use PowerShell: `curl.exe -L "https://myleott.com/op_spam_v1.4.zip" -o "data/raw/op_spam_v1.4.zip"` followed by `python -m src.data.download --archive data/raw/op_spam_v1.4.zip`. The ZIP must match the archive checksum in params.yaml. Do not use a different
dataset or relabel manually.

## 5. Verified baseline results

The actual original corpus and all three stages were executed in the
development environment using Python 3.12, pandas 2.2.3, scikit-learn 1.8.0,
NumPy 2.3.5, SciPy 1.17.0 and joblib 1.5.3. These are observed results,
not targets. Reproduce on both Windows machines and record any differences.

| Check | Observed |
|---|---:|
| Raw reviews | 1,600 |
| Missing values | 0 |
| Normalized duplicates removed | 4 |
| Cleaned reviews | 1,596 |
| Training/test reviews | 1,276 / 320 |
| Training/test hotels | 16 / 4 (no overlap) |
| TF-IDF vocabulary | 10,000 |
| Accuracy | 89.0625% |
| Precision (deceptive) | 90.8497% |
| Recall (deceptive) | 86.8750% |
| F1-score (deceptive) | 88.8179% |
| Unit/integration tests | 5 passed |

Confusion matrix: rows actual, columns predicted, ordered truthful/deceptive.
```text
                  predicted truthful  predicted deceptive
actual truthful                  146                   14
actual deceptive                  21                  139
```
Open reports/confusion_matrix.png and reports/evaluation.json for details.
A prediction is a statistical estimate, not evidence of fraud.
The original experimental corpus uses different collection sources across
classes. The model may learn source or writing-style effects and is not
validated outside English hotel reviews. Holdout hotels are unseen; near-
duplicate semantic content and all possible confounders are not guaranteed
absent. Keep fold 5 fixed for final assessment; in Week 3 compare candidate
C values using only training folds and refit the vectorizer inside each
validation fold, not on the held-out test set.

## 6. Notebooks

Open and run in order using the .venv kernel:
- 00_data_engineers.ipynb — raw acquisition, quality checks, cleaning.
- 01_eda.ipynb — class balance and review lengths, EDA on train only.
- 02_feature_engineering.ipynb — split, TF-IDF, vocabulary, artifact.
- 03_experimentation.ipynb — one model baseline, metrics, matrix, prediction.

They call production functions, so notebook calculations cannot diverge
from the command-line pipeline. Notebook output is not a second dataset.
Clear all cell outputs before committing to keep Git diffs small.
The notebooks can regenerate the same artifacts; do not run two pipelines
concurrently in one checkout.


## 9. Troubleshooting

| Symptom | Action |
|---|---|
| py -3.12 not found | Install Python 3.12 64-bit, reopen PowerShell. |
| Execution policy blocks activation | Use process-scoped RemoteSigned or call .venv Python directly. |
| No module named src | Change directory to project root; use python -m src.... |
| Dependency missing | Select .venv and python -m pip install -r requirements.txt. |
| Download fails | Use the already bundled verified CSV, or manually download original ZIP and use --archive. |
| Wrong SHA-256 | Restore original archive/CSV; do not disable verification. |
| Missing artifact/mismatched shape/hash | Re-run process, featurize and train in order. Do not mix versions. |
| No known words | Enter a nonempty English hotel review with recognizable vocabulary. |
| Git accidentally stages data | Before commit use git restore --staged PATH; inspect .gitignore. |
| Push denied | Accept the owner invitation, authenticate in Git, check git remote -v. |
| Notebook imports fail | Select .venv kernel, ensure notebooks are inside repository. |

