"""
VulnLens evaluation toolkit (CPU only; no GPU or torch needed except the optional --tokenizer).

Stages
  tfidf     train TF-IDF + logistic regression, save val/test scores (needed for the ensemble)
            add --abstract to test whether TF-IDF relies on project-specific identifier names
  leakage   same TF-IDF model with a RANDOM function-level split vs the project-wise split
  rules     score the test set with the Java rule-based scanner (needs the Java backend running)
  report    final tables, project-level bootstrap CIs, ensemble, length analysis, per-project / per-CWE, plots
  examples  pick real test functions for the demo app (caught, false alarm, missed, long, mixed file)

Every run folder uses the same layout: test_scores.csv, val_scores.csv (optional), metrics.json
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from vulnlens_common import prepare_code, best_f1_threshold, evaluate, recall_at_top_k

TOKEN_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|\+\+|--|&&|\|\||<<|>>|[^\sA-Za-z0-9_]"


def load(data, split):
    return pd.read_parquet(os.path.join(data, f"{split}.parquet"))


def fit_tfidf(tr_code, y_tr, C_list):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(token_pattern=TOKEN_PATTERN, lowercase=False, ngram_range=(1, 2),
                          max_features=100000, min_df=3, sublinear_tf=True)
    return vec, vec.fit_transform(tr_code)


# ------------------------------------------------------------------ stage: tfidf
def stage_tfidf(a):
    from sklearn.linear_model import LogisticRegression
    import joblib
    os.makedirs(a.out, exist_ok=True)
    tr, va, te = (load(a.data, s) for s in ("train", "val", "test"))
    code = lambda df: [prepare_code(c, a.abstract) for c in df["func"]]
    vec, Xtr = fit_tfidf(code(tr), tr["target"], None)
    Xva, Xte = vec.transform(code(va)), vec.transform(code(te))
    best = None
    for C in [float(c) for c in a.C_list.split(",")]:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="liblinear")
        clf.fit(Xtr, tr["target"])
        pr = average_precision_score(va["target"], clf.predict_proba(Xva)[:, 1])
        print(f"C={C:<5} val PR-AUC={pr:.4f}", flush=True)
        if best is None or pr > best[0]:
            best = (pr, C, clf)
    _, C, clf = best
    sva, ste = clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1]
    thr = best_f1_threshold(va["target"], sva)
    res = {"model": "TF-IDF + LogReg" + (" (abstracted identifiers)" if a.abstract else ""), "best_C": C,
           "val": evaluate(va["target"], sva, thr), "test": evaluate(te["target"], ste, thr)}
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    pd.DataFrame({"uid": va["uid"], "target": va["target"], "score": sva}).to_csv(os.path.join(a.out, "val_scores.csv"), index=False)
    pd.DataFrame({"uid": te["uid"], "target": te["target"], "score": ste}).to_csv(os.path.join(a.out, "test_scores.csv"), index=False)
    joblib.dump({"vectorizer": vec, "clf": clf, "abstract": a.abstract}, os.path.join(a.out, "model.joblib"))
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    json.dump({"most_vulnerable_tokens": names[order[-30:]][::-1].tolist(),
               "most_safe_tokens": names[order[:30]].tolist()},
              open(os.path.join(a.out, "top_tokens.json"), "w"), indent=2)
    print(json.dumps(res["test"], indent=2))


# ------------------------------------------------------------------ stage: leakage
def stage_leakage(a):
    from sklearn.linear_model import LogisticRegression
    os.makedirs(a.out, exist_ok=True)
    allf = pd.concat([load(a.data, s) for s in ("train", "val", "test")], ignore_index=True)
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(allf))
    n_te, n_va = int(0.1 * len(allf)), int(0.1 * len(allf))
    te_i, tr_i = perm[:n_te], perm[n_te + n_va:]
    tr, te = allf.iloc[tr_i], allf.iloc[te_i]
    shared = len(set(te["project"]) & set(tr["project"])) / te["project"].nunique()
    code = lambda df: [prepare_code(c, False) for c in df["func"]]
    vec, Xtr = fit_tfidf(code(tr), tr["target"], None)
    clf = LogisticRegression(C=a.C, class_weight="balanced", max_iter=2000, solver="liblinear").fit(Xtr, tr["target"])
    ste = clf.predict_proba(vec.transform(code(te)))[:, 1]
    r = evaluate(te["target"], ste, 0.5)
    out = {"random_split": {k: r[k] for k in ("n", "prevalence", "pr_auc", "roc_auc", "recall_top10", "lift_top10")},
           "share_of_test_projects_also_in_train": float(shared), "C": a.C}
    if a.project_metrics and os.path.exists(a.project_metrics):
        m = json.load(open(a.project_metrics))["test"]
        out["project_split"] = {k: m[k] for k in ("n", "prevalence", "pr_auc", "roc_auc", "recall_top10", "lift_top10")}
    json.dump(out, open(os.path.join(a.out, "leakage.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


# ------------------------------------------------------------------ stage: rules
def stage_rules(a):
    """Score every TEST function with the Java rule-based scanner (the 'how it is done today' baseline).
    Needs the backend running:  java backend\\VulnBackend.java 8080"""
    import requests
    os.makedirs(a.out, exist_ok=True)
    te = load(a.data, "test").reset_index(drop=True)
    w = {"high": 3, "medium": 2, "low": 1}
    sess, url, scores = requests.Session(), a.backend.rstrip("/") + "/scan", []
    for i, code in enumerate(te["func"]):
        r = sess.post(url, data=code.encode("utf-8"), timeout=30)
        r.raise_for_status()
        scores.append(sum(w[h["severity"]] for h in r.json()["hits"]))
        if i % 5000 == 0:
            print(f"  scanned {i}/{len(te)}", flush=True)
    sc = np.array(scores, dtype=float)
    flagged = sc >= 1
    sc = sc + np.random.default_rng(a.seed).random(len(sc)) * 1e-3   # random tie-break (jitter < 1 keeps the order)
    y = te["target"].values
    res = {"model": "Rule-based scanner (Java)", "share_flagged": float(flagged.mean()),
           "test": evaluate(y, sc, 1.0)}
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    pd.DataFrame({"uid": te["uid"], "target": y, "score": sc}).to_csv(os.path.join(a.out, "test_scores.csv"), index=False)
    t = res["test"]
    print(f"Functions with at least one rule hit: {flagged.mean():.1%}")
    print(f"'Any hit' detector: precision {t['precision']:.3f}  recall {t['recall']:.3f}  F1 {t['f1']:.3f}")
    print(f"Ranked by severity-weighted hits: PR-AUC {t['pr_auc']:.3f}  recall in top 10% {t['recall_top10']:.3f}")


# ------------------------------------------------------------------ stage: report
def read_run(path):
    if os.path.isfile(path):                                     # a scores csv given directly
        vs = path.replace("test_scores", "val_scores")
        return pd.read_csv(path), (pd.read_csv(vs) if vs != path and os.path.exists(vs) else None)
    ts = os.path.join(path, "test_scores.csv")
    if not os.path.exists(ts):
        cands = glob.glob(os.path.join(path, "*test_scores.csv"))
        assert cands, f"no test_scores.csv in {path}"
        ts = cands[0]
    vs = ts.replace("test_scores", "val_scores")
    return pd.read_csv(ts), (pd.read_csv(vs) if os.path.exists(vs) else None)


def rank_pct(x):
    return pd.Series(x).rank(pct=True).values


def bootstrap(y, scores, groups, n_boot, seed=0):
    """Resample PROJECTS (not functions): functions of one project are correlated, so this is the honest CI."""
    rng = np.random.default_rng(seed)
    projs = list(groups.keys())
    res = {m: {"pr": [], "r10": []} for m in scores}
    for _ in range(n_boot):
        pick = rng.integers(0, len(projs), len(projs))
        idx = np.concatenate([groups[projs[i]] for i in pick])
        if y[idx].sum() == 0:
            continue
        for m, s in scores.items():
            res[m]["pr"].append(average_precision_score(y[idx], s[idx]))
            res[m]["r10"].append(recall_at_top_k(y[idx], s[idx], 0.10)[0])
    return {m: {k: np.array(v) for k, v in d.items()} for m, d in res.items()}


def ci(v):
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def stage_report(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)
    te = load(a.data, "test").reset_index(drop=True)
    y = te["target"].values
    runs, vals = {}, {}
    for spec in a.runs:
        name, path = spec.split("=", 1)
        s, v = read_run(path)
        assert (s["uid"].values == te["uid"].values).all(), f"{name}: test rows not aligned with test.parquet"
        runs[name], vals[name] = s["score"].values, v
    names = list(runs)

    if a.ens:                                                    # rank-average ensemble, weight tuned on VALIDATION
        e1, e2 = a.ens.split(",")
        w = 0.5
        if vals[e1] is not None and vals[e2] is not None:
            va = load(a.data, "val")
            assert (vals[e1]["uid"].values == va["uid"].values).all()
            grid = [(average_precision_score(va["target"], x * rank_pct(vals[e1]["score"]) + (1 - x) * rank_pct(vals[e2]["score"])), x)
                    for x in np.linspace(0, 1, 11)]
            w = max(grid)[1]
            print(f"ensemble weight on {e1}: {w:.1f} (chosen on validation)")
        ename = f"Ensemble ({e1} {w:.1f} / {e2} {1 - w:.1f})"
        runs[ename] = w * rank_pct(runs[e1]) + (1 - w) * rank_pct(runs[e2])
        if vals[e1] is not None and vals[e2] is not None:
            vals[ename] = pd.DataFrame({"uid": vals[e1]["uid"], "target": vals[e1]["target"],
                                        "score": w * rank_pct(vals[e1]["score"]) + (1 - w) * rank_pct(vals[e2]["score"])})
        else:
            vals[ename] = None
        names.append(ename)

    groups = {p: np.where(te["project"].values == p)[0] for p in te["project"].unique()}
    bs = bootstrap(y, runs, groups, a.n_boot)
    ref = a.ref if a.ref in runs else names[0]

    rows = []
    for m in names:
        s = runs[m]
        thr = best_f1_threshold(vals[m]["target"], vals[m]["score"]) if vals[m] is not None else 0.5
        ev = evaluate(y, s, thr)
        lo, hi = ci(bs[m]["pr"]); rlo, rhi = ci(bs[m]["r10"])
        d = bs[m]["pr"] - bs[ref]["pr"]
        rows.append({"Model": m, "PR-AUC": round(ev["pr_auc"], 3), "PR-AUC 95% CI (project bootstrap)": f"{lo:.3f} to {hi:.3f}",
                     f"PR-AUC diff vs {ref} (95% CI)": "-" if m == ref else f"{np.mean(d):+.3f} ({np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f})",
                     "Recall in top 10%": round(ev["recall_top10"], 3), "Recall top10 95% CI": f"{rlo:.3f} to {rhi:.3f}",
                     "Precision in top 10%": round(ev["precision_top10"], 3), "Lift top 10%": round(ev["lift_top10"], 2),
                     "ROC-AUC": round(ev["roc_auc"], 3), "F1 (val threshold)": round(ev["f1"], 3),
                     "Precision": round(ev["precision"], 3), "Recall": round(ev["recall"], 3)})
    prev = float(y.mean())
    lenscore = te["n_tokens"].values.astype(float)
    rows.append({"Model": "Length-only (score = token count)", "PR-AUC": round(average_precision_score(y, lenscore), 3),
                 "Recall in top 10%": round(recall_at_top_k(y, lenscore, 0.10)[0], 3),
                 "Precision in top 10%": round(recall_at_top_k(y, lenscore, 0.10)[1], 3),
                 "Lift top 10%": round(recall_at_top_k(y, lenscore, 0.10)[1] / prev, 2)})
    rows.append({"Model": "Random ranker", "PR-AUC": round(prev, 3), "Recall in top 10%": 0.10,
                 "Precision in top 10%": round(prev, 3), "Lift top 10%": 1.0})
    tbl = pd.DataFrame(rows)
    tbl.to_csv(os.path.join(a.out, "final_table.csv"), index=False)
    print(tbl.to_string(index=False))

    ks = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
    trows = []
    for m in names:
        for k in ks:
            r, p = recall_at_top_k(y, runs[m], k)
            trows.append({"Model": m, "reviewed_top": f"{k:.1%}", "precision": round(p, 3), "recall": round(r, 3)})
    pd.DataFrame(trows).to_csv(os.path.join(a.out, "topk_table.csv"), index=False)

    lens = te["n_tokens"].values
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        tok.model_max_length = 10 ** 9
        lens = np.array([len(x) for x in tok([prepare_code(c) for c in te["func"]], add_special_tokens=False)["input_ids"]])
    lrows = []
    for label, mask in [("<= 512 tokens", lens <= 512), ("> 512 tokens", lens > 512)]:
        if mask.sum() == 0:
            continue
        r = {"group": label, "functions": int(mask.sum()), "vulnerable": int(y[mask].sum()),
             "prevalence": round(float(y[mask].mean()), 3)}
        for m in names:
            r[m] = round(average_precision_score(y[mask], runs[m][mask]), 3) if y[mask].sum() > 0 else None
        lrows.append(r)
    pd.DataFrame(lrows).to_csv(os.path.join(a.out, "length_split.csv"), index=False)
    print("\nLength split (token counts from", "UniXcoder tokenizer" if a.tokenizer else "regex tokenizer", "):")
    print(pd.DataFrame(lrows).to_string(index=False))

    best = max((m for m in names), key=lambda m: average_precision_score(y, runs[m]))
    d = te.copy(); d["score"] = runs[best]
    prow = []
    for p, g in d.groupby("project"):
        if g.target.sum() >= 5 and g.target.nunique() == 2:
            prow.append({"project": p, "functions": len(g), "vulnerable": int(g.target.sum()),
                         "PR-AUC": round(average_precision_score(g.target, g.score), 3), "prevalence": round(g.target.mean(), 3)})
    pd.DataFrame(prow).sort_values("vulnerable", ascending=False).to_csv(os.path.join(a.out, "per_project.csv"), index=False)
    pos_by_proj = te[te.target == 1].groupby("project").size().sort_values(ascending=False)
    print(f"\nTest set: {te.project.nunique()} projects; top 3 projects hold {pos_by_proj.head(3).sum() / pos_by_proj.sum():.0%} "
          f"of the vulnerable functions: {pos_by_proj.head(3).to_dict()}")
    print("Best model on test PR-AUC:", best)

    if "cwe" in d.columns:
        cut = np.sort(runs[best])[::-1][max(0, int(round(len(y) * 0.10)) - 1)]
        pos = d[d.target == 1].copy()
        pos["cwe"] = pos["cwe"].map(lambda x: list(x) if hasattr(x, "__len__") and not isinstance(x, str) else [str(x)])
        pos["in_top10"] = (pos["score"] >= cut).astype(int)
        per = pos.explode("cwe").groupby("cwe")["in_top10"].agg(["size", "mean"]).rename(columns={"size": "n_vulnerable", "mean": "recall_in_top10"})
        per[per.n_vulnerable >= 10].sort_values("n_vulnerable", ascending=False).head(15).to_csv(os.path.join(a.out, "per_cwe.csv"))

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for m in names:
        p_, r_, _ = precision_recall_curve(y, runs[m])
        ax.plot(r_, p_, label=f"{m} ({average_precision_score(y, runs[m]):.3f})")
    ax.axhline(prev, color="grey", ls="--", label=f"random ({prev:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall on unseen projects")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(a.out, "pr_curve.png"), dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    xs = np.linspace(0.005, 1, 200)
    for m in names:
        yy = y[np.argsort(-runs[m], kind="stable")]
        cum = np.cumsum(yy) / yy.sum()
        ax.plot(xs * 100, [cum[max(0, int(k * len(yy)) - 1)] for k in xs], label=m)
    ax.plot([0, 100], [0, 1], color="grey", ls="--", label="random"); ax.axvline(10, color="k", ls=":", lw=0.8)
    ax.set_xlabel("% of functions reviewed (riskiest first)"); ax.set_ylabel("share of vulnerable functions found")
    ax.set_title("Review the riskiest code first"); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(a.out, "gain_curve.png"), dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for i, m in enumerate(names):
        lo, hi = ci(bs[m]["pr"]); v = average_precision_score(y, runs[m])
        ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt="o", capsize=5)
    ax.axhline(prev, color="grey", ls="--"); ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n[:22] for n in names], rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("PR-AUC (95% CI over projects)"); ax.set_title("Test PR-AUC with project-level uncertainty")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "ci_plot.png"), dpi=170); plt.close(fig)
    print("\nSaved final_table.csv, topk_table.csv, length_split.csv, per_project.csv, per_cwe.csv and plots to", a.out)


# ------------------------------------------------------------------ stage: examples
def stage_examples(a):
    os.makedirs(a.out, exist_ok=True)
    te = load(a.data, "test").reset_index(drop=True)
    s, _ = read_run(a.run)
    assert (s["uid"].values == te["uid"].values).all()
    te["score"] = s["score"].values
    te["lines"] = te["func"].str.count("\n") + 1
    te["pct"] = te["score"].rank(pct=True)
    short = te[(te.lines >= 6) & (te.lines <= 45) & (te.func.str.len() < 1800)]

    def pick(df, n, ascending=False):
        out, seen = [], set()
        for _, r in df.sort_values("score", ascending=ascending).iterrows():
            if r["project"] in seen:
                continue
            seen.add(r["project"]); out.append(r)
            if len(out) == n:
                break
        return out

    chosen = []
    for r in pick(short[short.target == 1], 3):
        chosen.append(("vulnerable_caught", "Real vulnerable function the model ranks near the top", r))
    for r in pick(short[short.target == 1], 2, ascending=True):
        chosen.append(("vulnerable_missed", "Real vulnerable function the model misses (failure case)", r))
    for r in pick(short[short.target == 0], 2):
        chosen.append(("false_alarm", "Safe function the model flags (failure case)", r))
    for r in pick(short[short.target == 0], 2, ascending=True):
        chosen.append(("safe_low", "Safe function the model ranks as low risk", r))
    long_ = te[(te.lines > 80) & (te.lines < 200)]
    for r in pick(long_, 1):
        chosen.append(("long_function", "Long function (context beyond the model's input window)", r))

    index = []
    for i, (kind, note, r) in enumerate(chosen, 1):
        fn = f"{i:02d}_{kind}.c"
        open(os.path.join(a.out, fn), "w", encoding="utf-8").write(r["func"])
        index.append({"file": fn, "kind": kind, "note": note, "project": r["project"], "true_label": int(r["target"]),
                      "score": round(float(r["score"]), 4), "percentile": round(float(r["pct"]), 4),
                      "cwe": [str(c) for c in r["cwe"]] if hasattr(r.get("cwe", None), "__len__") and not isinstance(r.get("cwe"), str) else str(r.get("cwe", ""))})
    mixed = [r for k, _, r in chosen if k in ("vulnerable_caught", "false_alarm", "safe_low")][:5]
    open(os.path.join(a.out, "00_mixed_file.c"), "w", encoding="utf-8").write("\n\n".join(r["func"] for r in mixed))
    index.insert(0, {"file": "00_mixed_file.c", "kind": "mixed", "note": "A file with several functions: ranks them all", "project": "mixed"})
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=2)
    print(json.dumps(index, indent=2)[:3000])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tfidf", "leakage", "rules", "report", "examples"])
    ap.add_argument("--data", required=True, help="folder with train/val/test.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--abstract", action="store_true")
    ap.add_argument("--C_list", default="0.1,0.3,1,3,10", help="tfidf: regularisation values to try (use the best one from Review 2 to go faster)")
    ap.add_argument("--C", type=float, default=1.0, help="leakage: fixed regularisation")
    ap.add_argument("--project_metrics", help="leakage: metrics.json of the project-split TF-IDF run, for the side-by-side")
    ap.add_argument("--runs", nargs="+", help='report: name=folder pairs, e.g. "TF-IDF=runs/tfidf" "UniXcoder=runs/ht512"')
    ap.add_argument("--ens", help="report: two run names to ensemble, e.g. 'TF-IDF,UniXcoder'")
    ap.add_argument("--ref", default="TF-IDF", help="report: reference run for paired differences")
    ap.add_argument("--n_boot", type=int, default=300)
    ap.add_argument("--tokenizer", help="report: e.g. microsoft/unixcoder-base to count real tokens for the length split")
    ap.add_argument("--run", help="examples: run folder whose scores pick the demo functions")
    ap.add_argument("--backend", default="http://127.0.0.1:8080", help="rules: URL of the Java backend")
    a = ap.parse_args()
    {"tfidf": stage_tfidf, "leakage": stage_leakage, "rules": stage_rules, "report": stage_report, "examples": stage_examples}[a.stage](a)


if __name__ == "__main__":
    main()
