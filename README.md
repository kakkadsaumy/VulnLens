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
