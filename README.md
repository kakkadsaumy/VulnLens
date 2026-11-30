# VulnLens

Ranks C/C++ functions by how likely they are to contain a security vulnerability, so code reviewers read the riskiest functions first.
Course project (AI application, Java course). Team: Null & Void (Saumy Kakkad, Arushee Chethna Dusoruth), VIT Mauritius.

## What is in here
| Part | File | Language |
|---|---|---|
| Data preparation (dedup, project-wise split) | `vulnlens_review2.py` | Python |
| Model training (UniXcoder fine-tuning) | `vulnlens_final.py`, `vulnlens_common.py` | Python |
| Evaluation (TF-IDF baseline, ensemble, bootstrap CIs, ablations) | `vulnlens_eval.py` | Python |
| Backend: C/C++ function splitter and rule-based scanner | `backend/VulnBackend.java` | Java |
| Demo app | `app.py` | Python (Streamlit) |

## Data
DiverseVul (Chen, Ding, Wagner, RAID 2023): https://github.com/wagner-group/diversevul. Public open-source code, no personal data.
Not included in this repository (about 700 MB). Labels come from security-fix commits and are noisy.

## Evaluation design
Exact and near-duplicate removal, and the split is by whole project (train/val/test projects never overlap), so the test set measures
generalisation to unseen code. Metric: PR-AUC and recall in the top 10% (about 5.6% of test functions are vulnerable, so accuracy is meaningless).
Confidence intervals resample projects, not functions.

## Results
_Fill in from `report/final_table.csv` before submission._

## Run it
```
pip install torch            # see requirements.txt for the right build
pip install -r requirements.txt
python vulnlens_review2.py prepare --raw diversevul.json --work WORK   # produces WORK/data/*.parquet
python vulnlens_eval.py tfidf --data WORK/data --out WORK/runs/tfidf
python vulnlens_final.py --data WORK/data --out WORK/runs/ht512 --trunc headtail --max_len 512 --epochs 4
python vulnlens_eval.py report --data WORK/data --out WORK/report --runs "TF-IDF=WORK/runs/tfidf" "UniXcoder=WORK/runs/ht512" --ens "TF-IDF,UniXcoder"
python vulnlens_eval.py examples --data WORK/data --out examples --run WORK/runs/ht512
# demo: needs Java 17+ ('java -version'); the app starts the Java backend itself
set VULNLENS_RUN=WORK/runs/ht512     # (PowerShell: $env:VULNLENS_RUN="WORK/runs/ht512")
streamlit run app.py
```

## Limits and responsible use
Noisy labels; models can learn project style instead of bugs; long functions are truncated; it misses vulnerabilities and flags safe code;
it supports human review and never replaces it. Source code stays on the local machine.

## AI tool use
Parts of the code were written with the help of Claude (Anthropic). The authors reviewed, ran and evaluated it. _Add a short, specific statement of who did what._
