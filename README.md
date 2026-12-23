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
dataset or relabel manually. If you wish to test downloading from scratch,
move the existing data/raw/reviews.csv outside the repo first.
Both teammates can reproduce the canonical CSV from the same source.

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
concurrently in one checkout. On both teammates' PCs regenerate the saved
artifacts through the scripts instead of relying on foreign pickle files.

## 7. GitHub collaboration (Week 1)

**Recommended division:**
- Ismail (Data Engineer): dataset acquisition, raw checks, process.py,
  notebooks 00 and 01, data provenance and reproducibility.
- Teammate (Data Scientist / ML Engineer): build_features.py, train.py,
  predict.py, notebooks 02 and 03, tests and evaluation.
- Together: compare metrics, review each other's changes, complete report.

One person creates a new empty GitHub repository named fake-review-mlops
(no auto README/license/ignore), adds teammate as collaborator, and uses
the repository root created by extracting this archive:

```powershell
git init -b main
git add .
git status --short
git commit -m "feat: complete Week 1 ML baseline"
git remote add origin https://github.com/YOUR-USERNAME/fake-review-mlops.git
git push -u origin main
```

Replace YOUR-USERNAME with the repository owner's real GitHub username.
Review git status before committing. It should include src, tests,
configuration, notebooks (without outputs), dataset attribution files,
README, reserved files, metrics.json and the weekly report. It must not
include .venv, raw/processed CSVs, NPZ files, PKLs, manifest or generated
evaluation plots/json. No DVC setup is done today.

Teammate accepts invite and clones (choose a parent directory, outside any
existing copy so clone can create a new folder):
```powershell
git clone https://github.com/YOUR-USERNAME/fake-review-mlops.git
cd fake-review-mlops
```
The teammate follows sections 3–5 to download the same corpus and recreate
artifacts. Never copy a teammate's .venv or untrusted pickles.

For independent review and real edits, each starts from current main:
```powershell
git switch main
git pull --ff-only origin main
```
Ismail:
```powershell
git switch -c week1-data
# Make and verify any needed data/EDA changes, then:
git add src/data notebooks/00_data_engineers.ipynb notebooks/01_eda.ipynb
git diff --cached
git commit -m "review: validate data and EDA"
git push -u origin week1-data
```
Teammate:
```powershell
git switch -c week1-model
# Make and verify any needed feature/model/test changes, then:
git add src/features src/models tests notebooks/02_feature_engineering.ipynb notebooks/03_experimentation.ipynb
git diff --cached
git commit -m "review: validate feature and model pipeline"
git push -u origin week1-model
```
Only run commit/push if you actually made edits. Do not manufacture commits.
Open PRs into main, review code, merge one then the other. If GitHub reports
a conflict, coordinate on the file, update the branch using
`git fetch origin` and `git merge origin/main`, resolve, stage, commit, push.
Do not force-push. Both then switch main and pull --ff-only. Rerun pipeline
and tests. The owner alone updates shared params.yaml, README, metrics.json
and weekly report after both code branches merge and a final reproducible run.

## 8. Future compatibility (not implemented yet)

- Week 2: use three DVC stages called process, featurize, train. The
  stage commands are the commands in section 4; use module invocation
  from root. DVC raw input = data/raw/reviews.csv. Stage file contracts
  are section 1. Declare src/config.py and all imported local code as
  dependencies where used, plus requirements.txt and the relevant params.
  Featurize owns split CSVs, NPZ matrices, preprocessor; train owns model,
  manifest and evaluation outputs; metrics.json is a Git-tracked DVC metric.
  No overlapping output ownership; do not separately dvc add stage outputs.
  Use one shared accessible remote, not a private local folder on only one PC.
- Week 3: log parameters/metrics/artifacts; register a text-to-label pipeline
  (normalization + fitted vectorizer + classifier), or bundle the matched
  artifact pair and preprocessing code so registration cannot lose the TF-IDF step.
  Compare C on training folds before testing; API must load matching artifacts.
- Week 4: automate offline tests and reproducible stage checks.
- Week 5: FastAPI + Docker; reuse load_artifacts/predict_review. Streamlit calls API.
- Week 6: use training text as reference, incoming texts separately.
  Monitor useful text/model statistics; retraining requires assessment.
- Week 7: test integration, document and demonstrate.
dvc.yaml, Dockerfile and docker-compose.yml are intentionally inactive
reserved files. No future-phase dependencies or services are installed.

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

## 10. Submission checklist

- [x] Verified and parsed the real source corpus in development environment.
- [x] Cleaned, explored, split before fitting, generated TF-IDF.
- [x] Trained and evaluated Logistic Regression with actual metrics.
- [x] Saved reusable model, vectorizer and manifest.
- [x] Added four notebooks, configuration, scripts and tests.
- [x] Tested script pipeline and local prediction in development environment.
- [ ] Both students reproduce on Windows and capture their actual screenshots.
- [ ] Complete names in report, verify Git commits and merged PRs, submit.
- [ ] Week 2 DVC only when requested.
