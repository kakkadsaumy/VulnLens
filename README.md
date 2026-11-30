## Results
Test set: 31,463 functions from 110 projects never seen in training (5.6% vulnerable). Project-level bootstrap 95% CIs.

| Model | PR-AUC | Recall in top 10% | Precision in top 10% |
|---|---|---|---|
| Random | 0.056 | 0.100 | 0.056 |
| Rule-based scanner (our Java implementation) | 0.083 | 0.194 | 0.108 |
| TF-IDF + logistic regression | 0.155 | 0.319 | 0.178 |
| UniXcoder fine-tuned (512 tokens, used in the app) | 0.148 | 0.316 | 0.176 |
| UniXcoder fine-tuned (1024 tokens, best on validation) | 0.148 | 0.308 | 0.172 |
| Ensemble (TF-IDF + UniXcoder) | 0.158 | 0.325 | 0.182 |
| Length-only (score = token count) | 0.166 | 0.347 | 0.194 |

Findings: (1) the fine-tuned model is statistically tied with TF-IDF and does not beat a length-only score; it clearly beats the rule scanner.
(2) A random function-level split inflates TF-IDF PR-AUC to 0.238 vs 0.155 with the project split.
(3) Removing project-specific identifiers did not change test performance significantly.
Full tables: `report/`, per-run scores: `results/`.

## Model weights
Download link: will be updated soon
Put the folder in `run_final/best`, plus `test_scores.csv` and `metrics.json` from `results/c1_ht512_e4/`.

## Data and licensing note
The demo examples in `examples/` are excerpts of open-source functions from DiverseVul, used for research and demonstration. They keep their original projects' licenses.
