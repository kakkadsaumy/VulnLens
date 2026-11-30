"""
VulnLens - Review 2 pipeline in ONE file.

Stages (run one, or 'all'):
  prepare   load DiverseVul, dedup (exact + near), project-wise split, EDA stats
  baseline  TF-IDF + Logistic Regression (the number UniXcoder must beat)
  finetune  fine-tune microsoft/unixcoder-base (needs a GPU; resumable)
  compare   comparison table, PR curve, gain curve, per-CWE recall, error analysis
  all       prepare -> baseline -> finetune -> compare

Everything lives under one --work folder:
  WORK/data/     train|val|test.parquet, data_stats.json, eda.png
  WORK/results/  *_metrics.json, *_test_scores.csv, tables, plots, error_analysis.txt
  WORK/ckpt/     UniXcoder checkpoints (best/ and last.pt)

Examples (Colab):
  !pip -q install datasketch pyarrow tabulate transformers
  !python vulnlens_review2.py prepare  --raw DRIVE/diversevul.json --work DRIVE/vulnlens
  !python vulnlens_review2.py baseline --work DRIVE/vulnlens
  !python vulnlens_review2.py finetune --work DRIVE/vulnlens --quick     # smoke test first
  !python vulnlens_review2.py finetune --work DRIVE/vulnlens             # real run (add --resume if disconnected)
  !python vulnlens_review2.py compare  --work DRIVE/vulnlens
"""
import argparse, hashlib, json, os, random, re, time
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, f1_score)

# =====================================================================================
# SECTION 1 - SHARED HELPERS (cleaning + metrics). Used by every stage so results are comparable.
# =====================================================================================
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|\+\+|--|&&|\|\||<<|>>|\S")


def clean_code(code: str) -> str:
    """Remove comments (they can leak hints like 'fix overflow') but KEEP line structure so lines
    can still be highlighted in the final prototype. Used by BOTH models."""
    code = _COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), code)
    return re.sub(r"\n\s*\n+", "\n", code).strip()


def normalise(code: str) -> str:
    """Strip comments and collapse whitespace so trivially-different copies hash the same."""
    return re.sub(r"\s+", " ", _COMMENT.sub(" ", code)).strip()


def best_f1_threshold(y_true, scores):
    """Pick the decision threshold with best F1 on VALIDATION data (never on test)."""
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def recall_at_top_k(y_true, scores, k=0.10):
    """Rank by score, take the top k fraction; return (share of ALL vulnerable functions inside it,
    precision inside it). 'Recall in top 10%' is the first number."""
    y_true = np.asarray(y_true)
    n_top = max(1, int(round(len(y_true) * k)))
    order = np.argsort(-np.asarray(scores), kind="stable")[:n_top]
    return float(y_true[order].sum() / max(1, y_true.sum())), float(y_true[order].mean())


def evaluate(y_true, scores, threshold):
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    pred = (scores >= threshold).astype(int)
    rec10, prec10 = recall_at_top_k(y_true, scores, 0.10)
    prev = float(y_true.mean())
    return {
        "n": int(len(y_true)), "prevalence": prev,
        "pr_auc": float(average_precision_score(y_true, scores)),
        "pr_auc_random_baseline": prev,               # a random ranker scores ~ prevalence
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "recall_top10": rec10, "precision_top10": prec10,
        "lift_top10": float(prec10 / prev) if prev > 0 else float("nan"),
    }


def bootstrap_ci(y_true, scores, fn, n_boot=200, seed=0):
    """95% CI by resampling test functions (ignores project clustering, so slightly optimistic)."""
    rng = np.random.default_rng(seed)
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        vals.append(fn(y_true[idx], scores[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paths(a):
    d, r, c = (os.path.join(a.work, x) for x in ("data", "results", "ckpt"))
    for p in (d, r, c):
        os.makedirs(p, exist_ok=True)
    return d, r, c


def load_splits(data_dir):
    out = []
    for sp in ("train", "val", "test"):
        df = pd.read_parquet(os.path.join(data_dir, f"{sp}.parquet"))
        df["code"] = df["func"].map(clean_code)
        out.append(df)
    return out


# =====================================================================================
# SECTION 2 - STAGE "prepare": data ready
# =====================================================================================
def exact_dedup(df):
    df["norm"] = df["func"].map(normalise)
    df["norm_hash"] = df["norm"].map(lambda s: hashlib.md5(s.encode("utf-8", "ignore")).hexdigest())
    # identical code with CONFLICTING labels is label noise -> drop every copy
    nlab = df.groupby("norm_hash")["target"].nunique()
    conflict = set(nlab[nlab > 1].index)
    n_conflict = int(df["norm_hash"].isin(conflict).sum())
    df = df[~df["norm_hash"].isin(conflict)]
    before = len(df)
    df = df.drop_duplicates("norm_hash", keep="first")
    return df, {"label_conflict_rows_dropped": n_conflict, "exact_duplicates_dropped": before - len(df)}


def near_dedup(df, threshold=0.9, num_perm=64, shingle=4):
    """MinHash-LSH over token shingles; keep the first function of each near-duplicate cluster.
    Clusters are built SEPARATELY per label, so a vulnerable function and its near-identical safe
    twin are both kept (hard but legitimate; both are from the same project so same split)."""
    from datasketch import MinHash, MinHashLSH
    lshs = {0: MinHashLSH(threshold=threshold, num_perm=num_perm),
            1: MinHashLSH(threshold=threshold, num_perm=num_perm)}
    labels = df["target"].tolist()
    keep = np.zeros(len(df), dtype=bool)
    for i, code in enumerate(df["norm"].tolist()):
        lsh = lshs[labels[i]]
        toks = TOKEN_RE.findall(code)
        grams = {" ".join(toks[j:j + shingle]) for j in range(max(1, len(toks) - shingle + 1))}
        m = MinHash(num_perm=num_perm)
        for g in grams:
            m.update(g.encode("utf-8", "ignore"))
        if lsh.query(m):                      # a near-copy was already kept
            continue
        lsh.insert(str(i), m)
        keep[i] = True
        if i % 20000 == 0:
            print(f"  near-dup progress {i}/{len(df)}", flush=True)
    return df[keep], {"near_duplicates_dropped": int((~keep).sum())}


def project_split(df, fracs=(0.8, 0.1, 0.1), tries=300, seed=42):
    """Assign WHOLE projects to train/val/test; try many random assignments and keep the one whose
    function-share and positive-rate are closest to the targets."""
    g = df.groupby("project")["target"].agg(["size", "sum"])
    projects = g.index.to_numpy()
    total, pos_rate = g["size"].sum(), df["target"].mean()
    best, best_cost = None, 1e9
    for t in range(tries):
        rng = np.random.default_rng(seed + t)
        assign, counts, poss = {}, [0, 0, 0], [0, 0, 0]          # index 0=test 1=val 2=train
        targets = [fracs[2] * total, fracs[1] * total]
        slot = 0
        for k in rng.permutation(len(projects)):
            s = slot if slot < 2 else 2
            assign[projects[k]] = ["test", "val", "train"][s]
            counts[s] += g["size"].iloc[k]; poss[s] += g["sum"].iloc[k]
            if slot < 2 and counts[s] >= targets[slot]:
                slot += 1
        if min(counts) == 0:
            continue
        shares = np.array(counts) / total
        rates = np.array([poss[i] / counts[i] for i in range(3)])
        cost = abs(shares[0] - fracs[2]) + abs(shares[1] - fracs[1]) + 5 * np.abs(rates - pos_rate).sum()
        if cost < best_cost:
            best, best_cost = assign, cost
    df = df.copy()
    df["split"] = df["project"].map(best)
    return df


def run_prepare(a):
    data_dir, _, _ = paths(a)
    stats = {}
    print("Loading raw data ...")
    keep = ["func", "target", "cwe", "project", "commit_id", "hash", "size"]
    rows, bad = [], 0
    with open(a.raw, "r", encoding="utf-8") as f:       # line by line: pandas read_json fails on huge files
        for n, ln in enumerate(f):
            ln = ln.strip()
            if not ln:
                continue
            try:
                d = json.loads(ln)
            except ValueError:
                bad += 1
                continue
            rows.append({k: d.get(k) for k in keep})
            if n % 100000 == 0:
                print(f"  read {n} lines", flush=True)
    print(f"Read {len(rows)} records ({bad} unreadable lines skipped)")
    df = pd.DataFrame(rows); del rows
    for c in ("hash", "commit_id"):                     # huge ints (e.g. 128-bit hashes) break parquet -> store as text
        if c in df.columns:
            df[c] = df[c].astype(str)
    cols = [c for c in ["func", "target", "cwe", "project", "commit_id", "hash", "size"] if c in df.columns]
    df = df[cols].dropna(subset=["func", "target", "project"]).reset_index(drop=True)
    df["target"] = df["target"].astype(int)
    stats.update(raw_functions=len(df), raw_projects=int(df["project"].nunique()),
                 raw_positive_rate=float(df["target"].mean()))

    ntok = df["func"].str.count(r"\S+")                       # drop tiny / giant functions
    df = df[(ntok >= 5) & (df["func"].str.len() <= 30000)].reset_index(drop=True)
    stats["after_length_filter"] = len(df)

    print("Exact de-duplication ...")
    df, s = exact_dedup(df); stats.update(s); stats["after_exact_dedup"] = len(df)
    df = df.reset_index(drop=True)

    if not a.skip_near_dup:
        print("Near-duplicate removal (MinHash; 10-20 min on full data) ...")
        df, s = near_dedup(df, a.near_dup_threshold); stats.update(s)
        df = df.reset_index(drop=True)
    stats["after_near_dedup"] = len(df)

    df["n_tokens"] = df["norm"].map(lambda s: len(TOKEN_RE.findall(s)))
    df = df.drop(columns=["norm", "norm_hash"])

    print("Project-wise split ...")
    df = project_split(df, seed=a.seed)
    assert df.groupby("project")["split"].nunique().max() == 1, "project leakage between splits!"
    df = df.reset_index(drop=True)
    df.insert(0, "uid", np.arange(len(df)))
    for sp in ("train", "val", "test"):
        part = df[df["split"] == sp]
        stats[f"{sp}_functions"] = len(part)
        stats[f"{sp}_projects"] = int(part["project"].nunique())
        stats[f"{sp}_positive_rate"] = float(part["target"].mean())
        part.to_parquet(os.path.join(data_dir, f"{sp}.parquet"), index=False)

    stats["token_len_percentiles"] = {str(q): float(np.percentile(df["n_tokens"], q)) for q in (50, 75, 90, 95, 99)}
    stats["share_over_512_tokens"] = float((df["n_tokens"] > 512).mean())
    if "cwe" in df.columns:
        cw = df[df["target"] == 1]["cwe"].explode().astype(str).value_counts().head(10)
        stats["top10_cwe_among_vulnerable"] = {k: int(v) for k, v in cw.items()}
    stats["top10_projects_by_size"] = {k: int(v) for k, v in df["project"].value_counts().head(10).items()}
    json.dump(stats, open(os.path.join(data_dir, "data_stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].hist(df["n_tokens"].clip(upper=2000), bins=60); ax[0].axvline(512, color="r", ls="--")
        ax[0].set_title("Function length (tokens, red = 512 limit)")
        sp = df.groupby("split")["target"].mean().reindex(["train", "val", "test"]) * 100
        ax[1].bar(sp.index, sp.values); ax[1].set_title("% vulnerable per split")
        plt.tight_layout(); plt.savefig(os.path.join(data_dir, "eda.png"), dpi=150); plt.close()
    except Exception as e:
        print("plot skipped:", e)


# =====================================================================================
# SECTION 3 - STAGE "baseline": TF-IDF + logistic regression
# =====================================================================================
TFIDF_TOKEN_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|\+\+|--|&&|\|\||<<|>>|[^\sA-Za-z0-9_]"


def run_baseline(a):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    data_dir, res_dir, _ = paths(a)
    tr, va, te = load_splits(data_dir)

    vec = TfidfVectorizer(token_pattern=TFIDF_TOKEN_PATTERN, lowercase=False, ngram_range=(1, 2),
                          max_features=100000, min_df=3, sublinear_tf=True)
    Xtr = vec.fit_transform(tr["code"])                       # fit on TRAIN only (no leakage)
    Xva, Xte = vec.transform(va["code"]), vec.transform(te["code"])
    print("TF-IDF matrix:", Xtr.shape)

    best = None
    for C in [0.1, 0.3, 1, 3, 10]:                            # tune ONLY on validation PR-AUC
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="liblinear")
        clf.fit(Xtr, tr["target"])
        pr = average_precision_score(va["target"], clf.predict_proba(Xva)[:, 1])
        print(f"C={C:<5} val PR-AUC={pr:.4f}")
        if best is None or pr > best[0]:
            best = (pr, C, clf)
    _, C, clf = best
    sva, ste = clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1]
    thr = best_f1_threshold(va["target"], sva)                # threshold from val, applied to test
    res = {"model": "TF-IDF + LogReg", "best_C": C,
           "val": evaluate(va["target"], sva, thr), "test": evaluate(te["target"], ste, thr)}
    json.dump(res, open(os.path.join(res_dir, "tfidf_metrics.json"), "w"), indent=2)
    pd.DataFrame({"uid": te["uid"], "target": te["target"], "score": ste}).to_csv(
        os.path.join(res_dir, "tfidf_test_scores.csv"), index=False)

    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    top = {"most_vulnerable_tokens": names[order[-30:]][::-1].tolist(),
           "most_safe_tokens": names[order[:30]].tolist()}
    json.dump(top, open(os.path.join(res_dir, "tfidf_top_tokens.json"), "w"), indent=2)
    print(json.dumps(res["test"], indent=2))
    print("Top 'vulnerable' tokens:", top["most_vulnerable_tokens"][:15])


# =====================================================================================
# SECTION 4 - STAGE "finetune": UniXcoder (GPU). torch/transformers are imported lazily.
# =====================================================================================
def run_finetune(a):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    data_dir, res_dir, ckpt_dir = paths(a)
    if a.quick:                                               # tiny run to catch problems early
        a.max_train, a.val_max, a.epochs, a.max_len = 4000, 2000, 1, 256
        res_dir = os.path.join(a.work, "results_quick"); ckpt_dir = os.path.join(a.work, "ckpt_quick")
        os.makedirs(res_dir, exist_ok=True); os.makedirs(ckpt_dir, exist_ok=True)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device, torch.cuda.get_device_name(0) if device == "cuda"
          else "(NO GPU - Runtime > Change runtime type > T4 GPU)")

    tr, va, te = load_splits(data_dir)

    # ---- imbalance handling 1: sample training set = ALL positives + neg_ratio x negatives ----
    pos, neg = tr[tr.target == 1], tr[tr.target == 0]
    neg = neg.sample(n=min(len(neg), int(a.neg_ratio * len(pos))), random_state=a.seed)
    trs = pd.concat([pos, neg]).sample(frac=1, random_state=a.seed)
    if a.max_train and len(trs) > a.max_train:
        trs = trs.sample(n=a.max_train, random_state=a.seed)
    n_pos, n_neg = int(trs.target.sum()), int((trs.target == 0).sum())
    print(f"Train sample: {len(trs)} rows ({n_pos} vulnerable / {n_neg} safe); full train = {len(tr)}")

    # ---- imbalance handling 2: class-weighted loss ----
    w = torch.tensor([1.0, n_neg / max(1, n_pos)], device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    va_sel = va.sample(n=min(len(va), a.val_max), random_state=a.seed) if a.val_max else va

    tok = AutoTokenizer.from_pretrained(a.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(a.model_name, num_labels=2).to(device)

    class CodeDS(Dataset):
        def __init__(self, codes, labels): self.c, self.l = list(codes), list(labels)
        def __len__(self): return len(self.c)
        def __getitem__(self, i): return self.c[i], self.l[i]

    def collate(batch):                                       # dynamic padding = faster training
        codes, labels = zip(*batch)
        enc = tok(list(codes), truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    @torch.no_grad()
    def predict(m, codes, bs=64):
        m.eval()
        order = np.argsort([len(c) for c in codes])           # length-sorted batches, then restored
        probs = np.zeros(len(codes), dtype=np.float32)
        for i in range(0, len(codes), bs):
            idx = order[i:i + bs]
            enc = tok([codes[j] for j in idx], truncation=True, max_length=a.max_len,
                      padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits = m(**enc).logits
            probs[idx] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        return probs

    dl = DataLoader(CodeDS(trs["code"], trs["target"]), batch_size=a.bs, shuffle=True,
                    collate_fn=collate, num_workers=2)
    steps = (len(dl) // a.grad_accum) * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    last_path, best_dir = os.path.join(ckpt_dir, "last.pt"), os.path.join(ckpt_dir, "best")
    start_epoch, best_pr, history = 0, -1.0, []
    if a.resume and os.path.exists(last_path):
        st = torch.load(last_path, map_location=device)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start_epoch, best_pr, history = st["epoch"] + 1, st["best_pr"], st["history"]
        print(f"Resumed after epoch {st['epoch'] + 1}; best val PR-AUC so far {best_pr:.4f}")

    t0 = time.time()
    for ep in range(start_epoch, a.epochs):
        model.train(); run, nb = 0.0, 0
        opt.zero_grad()
        for step, batch in enumerate(dl):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels) / a.grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % a.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()
            run += loss.item() * a.grad_accum; nb += 1
            if step % 100 == 0:
                print(f"ep {ep + 1}/{a.epochs} step {step}/{len(dl)} loss {run / nb:.4f} "
                      f"elapsed {(time.time() - t0) / 60:.1f} min", flush=True)

        pv = predict(model, va_sel["code"].tolist())
        pr = float(average_precision_score(va_sel["target"], pv))
        history.append({"epoch": ep + 1, "train_loss": run / nb, "val_pr_auc": pr,
                        "minutes": (time.time() - t0) / 60})
        print(f"== epoch {ep + 1}: train loss {run / nb:.4f} | val PR-AUC {pr:.4f}")
        if pr > best_pr:                                      # keep best epoch by VALIDATION PR-AUC
            best_pr = pr
            model.save_pretrained(best_dir); tok.save_pretrained(best_dir)
            print("   saved new best model")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best_pr": best_pr,
                    "history": history}, last_path)         # resumable checkpoint every epoch
        json.dump(history, open(os.path.join(res_dir, "unixcoder_history.json"), "w"), indent=2)

    print("Scoring full val + test with the best checkpoint ...")
    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    sva, ste = predict(model, va["code"].tolist()), predict(model, te["code"].tolist())
    thr = best_f1_threshold(va["target"], sva)
    res = {"model": "UniXcoder fine-tuned", "config": {k: v for k, v in vars(a).items()},
           "train_rows": len(trs), "train_pos": n_pos, "train_neg": n_neg,
           "val": evaluate(va["target"], sva, thr), "test": evaluate(te["target"], ste, thr),
           "history": history}
    json.dump(res, open(os.path.join(res_dir, "unixcoder_metrics.json"), "w"), indent=2)
    pd.DataFrame({"uid": te["uid"], "target": te["target"], "score": ste}).to_csv(
        os.path.join(res_dir, "unixcoder_test_scores.csv"), index=False)
    print(json.dumps(res["test"], indent=2))


# =====================================================================================
# SECTION 5 - STAGE "compare": table, plots, per-CWE recall, error analysis
# =====================================================================================
def run_compare(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data_dir, res_dir, _ = paths(a)
    te = pd.read_parquet(os.path.join(data_dir, "test.parquet"))

    models = {}
    for key, label in [("tfidf", "TF-IDF + LogReg"), ("unixcoder", "UniXcoder (fine-tuned)")]:
        sp, mp = (os.path.join(res_dir, f"{key}_{x}") for x in ("test_scores.csv", "metrics.json"))
        if os.path.exists(sp) and os.path.exists(mp):
            s = pd.read_csv(sp)
            assert (s["uid"].values == te["uid"].values).all(), f"{key}: test rows not aligned"
            models[label] = (s, json.load(open(mp))["test"])
    assert models, "no results found - run baseline / finetune first"

    rows = []
    for label, (s, m) in models.items():
        lo, hi = bootstrap_ci(s["target"], s["score"], average_precision_score)
        rows.append({"Model": label, "PR-AUC": f"{m['pr_auc']:.3f} [{lo:.3f}-{hi:.3f}]",
                     "ROC-AUC": f"{m['roc_auc']:.3f}", "F1": f"{m['f1']:.3f}",
                     "Precision": f"{m['precision']:.3f}", "Recall": f"{m['recall']:.3f}",
                     "Recall in top 10%": f"{m['recall_top10']:.3f}",
                     "Precision in top 10%": f"{m['precision_top10']:.3f}",
                     "Lift (top 10%)": f"{m['lift_top10']:.1f}x"})
    prev = next(iter(models.values()))[1]["prevalence"]
    rows.append({"Model": "Random ranker (reference)", "PR-AUC": f"{prev:.3f}", "ROC-AUC": "0.500",
                 "F1": "-", "Precision": "-", "Recall": "-", "Recall in top 10%": "0.100",
                 "Precision in top 10%": f"{prev:.3f}", "Lift (top 10%)": "1.0x"})
    tbl = pd.DataFrame(rows)
    tbl.to_csv(os.path.join(res_dir, "comparison_table.csv"), index=False)
    try:
        open(os.path.join(res_dir, "comparison_table.md"), "w").write(tbl.to_markdown(index=False))
    except ImportError:
        print("(pip install tabulate for the .md table; csv saved)")
    print(tbl.to_string(index=False))

    plt.figure(figsize=(5.5, 4.2))                            # precision-recall curves
    for label, (s, m) in models.items():
        p, r, _ = precision_recall_curve(s["target"], s["score"])
        plt.plot(r, p, label=f"{label} (PR-AUC {m['pr_auc']:.3f})")
    plt.axhline(prev, color="grey", ls="--", label="random")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-recall on unseen projects")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "pr_curve.png"), dpi=170); plt.close()

    plt.figure(figsize=(5.5, 4.2))                            # gain curve: review riskiest x% first
    ks = np.linspace(0.01, 1, 100)
    for label, (s, m) in models.items():
        y = s["target"].values[np.argsort(-s["score"].values, kind="stable")]
        cum = np.cumsum(y) / max(1, y.sum())
        plt.plot(ks * 100, [cum[max(0, int(k * len(y)) - 1)] for k in ks], label=label)
    plt.plot([0, 100], [0, 1], "grey", ls="--", label="random"); plt.axvline(10, color="k", ls=":", lw=0.8)
    plt.xlabel("% of functions reviewed (riskiest first)"); plt.ylabel("share of vulnerable functions found")
    plt.title("Review the riskiest code first"); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "gain_curve.png"), dpi=170); plt.close()

    best_label = max(models, key=lambda k: models[k][1]["pr_auc"])
    s, m = models[best_label]
    d = te.copy(); d["score"] = s["score"].values; d["pred"] = (d["score"] >= m["threshold"]).astype(int)
    print("\nBest model by test PR-AUC:", best_label)

    if "cwe" in d.columns:
        pos = d[d.target == 1].copy()
        pos["cwe"] = pos["cwe"].map(lambda x: list(x) if hasattr(x, "__len__") and not isinstance(x, str) else [str(x)])
        per = pos.explode("cwe").groupby("cwe")["pred"].agg(["size", "mean"]).rename(
            columns={"size": "n_vulnerable", "mean": "recall"})
        per = per[per.n_vulnerable >= 10].sort_values("n_vulnerable", ascending=False).head(15)
        per.to_csv(os.path.join(res_dir, "per_cwe_recall.csv"))
        print("\nRecall per CWE:\n", per.to_string())

    with open(os.path.join(res_dir, "error_analysis.txt"), "w") as f:
        f.write(f"Model: {best_label}  threshold={m['threshold']:.3f}\n")
        f.write("Per-project test PR-AUC (projects with >=5 vulnerable functions):\n")
        for proj, g in d.groupby("project"):
            if g.target.sum() >= 5 and g.target.nunique() == 2:
                f.write(f"  {proj:<25} n={len(g):<6} pos={int(g.target.sum()):<4} "
                        f"PR-AUC={average_precision_score(g.target, g.score):.3f}\n")
        for title, sub in [("CONFIDENT FALSE POSITIVES (safe code flagged)", d[d.target == 0].nlargest(8, "score")),
                           ("MISSED VULNERABILITIES (false negatives)", d[d.target == 1].nsmallest(8, "score"))]:
            f.write(f"\n{'=' * 70}\n{title}\n{'=' * 70}\n")
            for _, r in sub.iterrows():
                f.write(f"\n--- project={r['project']} score={r['score']:.3f} cwe={r.get('cwe', '')}\n")
                f.write(clean_code(r["func"])[:900] + "\n")
    print("\nSaved tables, plots and error_analysis.txt to", res_dir)


# =====================================================================================
# SECTION 6 - COMMAND LINE
# =====================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "baseline", "finetune", "compare", "all"])
    ap.add_argument("--work", required=True, help="working folder (put it on Google Drive in Colab)")
    ap.add_argument("--raw", help="path to the DiverseVul JSON-lines file (prepare / all)")
    ap.add_argument("--seed", type=int, default=42)
    # prepare
    ap.add_argument("--skip_near_dup", action="store_true")
    ap.add_argument("--near_dup_threshold", type=float, default=0.9)
    # finetune
    ap.add_argument("--model_name", default="microsoft/unixcoder-base")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--neg_ratio", type=float, default=4.0, help="safe functions per vulnerable one in TRAIN")
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--val_max", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test run of the fine-tuning")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    if a.stage in ("prepare", "all"):
        assert a.raw, "--raw is required for prepare/all"
        run_prepare(a)
    if a.stage in ("baseline", "all"):
        run_baseline(a)
    if a.stage in ("finetune", "all"):
        run_finetune(a)
    if a.stage in ("compare", "all"):
        run_compare(a)


if __name__ == "__main__":
    main()
