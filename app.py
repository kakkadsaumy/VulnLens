"""
VulnLens demo app.   streamlit run app.py

Pipeline: C/C++ source -> Java backend (splits into functions, rule-based scan) -> fine-tuned UniXcoder
(vulnerability risk score) -> ranked list, percentile against the held-out test set, line-level explanation.

Environment variables (all optional)
  VULNLENS_RUN       folder of the trained run (best/, test_scores.csv, metrics.json)   default ./run_final
  VULNLENS_EXAMPLES  folder with example functions (index.json)                          default ./examples
  VULNLENS_BACKEND   URL of the Java backend                                            default http://127.0.0.1:8080
  VULNLENS_MOCK=1    UI test only: replaces the model with a dummy scorer (clearly labelled on screen)
"""
import html, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).parent
RUN = Path(os.environ.get("VULNLENS_RUN", ROOT / "run_final"))
EXAMPLES = Path(os.environ.get("VULNLENS_EXAMPLES", ROOT / "examples"))
BACKEND = os.environ.get("VULNLENS_BACKEND", "http://127.0.0.1:8080")
MOCK = os.environ.get("VULNLENS_MOCK") == "1"

sys.path.insert(0, str(ROOT))
from vulnlens_common import prepare_code, encode_ids  # noqa: E402

st.set_page_config(page_title="VulnLens", layout="wide")


# ------------------------------------------------------------------ backend (Java)
@st.cache_resource
def ensure_backend():
    def up():
        try:
            return requests.get(BACKEND + "/health", timeout=1).ok
        except Exception:
            return False
    if up():
        return "already running"
    port = BACKEND.rsplit(":", 1)[1]
    subprocess.Popen(["java", str(ROOT / "backend" / "VulnBackend.java"), port],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        if up():
            return "started"
        time.sleep(0.5)
    raise RuntimeError("Could not start the Java backend. Is Java 17+ installed ('java -version')?")


def analyse(src):
    r = requests.post(BACKEND + "/analyze", data=src.encode("utf-8"), timeout=30)
    r.raise_for_status()
    return r.json()["functions"]


# ------------------------------------------------------------------ model
@st.cache_resource
def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    best = RUN / "best"
    cfg = {"max_len": 512, "trunc": "head", "abstract": False}
    if (best / "vulnlens_config.json").exists():
        cfg.update(json.load(open(best / "vulnlens_config.json")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(best)
    model = AutoModelForSequenceClassification.from_pretrained(best).eval().to(dev)
    return tok, model, cfg, dev


def mock_score(code):
    k = sum(code.count(w) for w in ("strcpy", "gets(", "sprintf", "memcpy", "malloc"))
    return float(1 / (1 + np.exp(-(0.6 * k - 2.5 + 0.002 * len(code)))))


def score_codes(codes, bs=16):
    if MOCK:
        return np.array([mock_score(c) for c in codes], dtype=np.float32)
    import torch
    tok, model, cfg, dev = load_model()
    ids = encode_ids(tok, [prepare_code(c, cfg["abstract"]) for c in codes], cfg["max_len"], cfg["trunc"])
    order = np.argsort([len(x) for x in ids])
    out = np.zeros(len(ids), dtype=np.float32)
    for i in range(0, len(ids), bs):
        idx = order[i:i + bs]
        b = tok.pad({"input_ids": [ids[j] for j in idx]}, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            logits = model(**b).logits
        out[idx] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    return out


@st.cache_data
def reference_scores():
    p = RUN / "test_scores.csv"
    return np.sort(pd.read_csv(p)["score"].values) if p.exists() else None


@st.cache_data
def run_metrics():
    p = RUN / "metrics.json"
    return json.load(open(p))["test"] if p.exists() else None


def percentile(score):
    ref = reference_scores()
    return None if ref is None else float(np.searchsorted(ref, score, side="right") / len(ref))


def band(pct):
    if pct is None:
        return "n/a"
    return "Review first (top 10%)" if pct >= 0.90 else "Elevated (top 30%)" if pct >= 0.70 else "Lower"


def occlusion(code, base, max_lines):
    lines = code.split("\n")
    cand = [i for i, l in enumerate(lines) if l.strip() and not l.strip().startswith(("//", "/*", "*"))][:max_lines]
    variants = ["\n".join(lines[:i] + lines[i + 1:]) for i in cand]
    scores = score_codes(variants) if variants else []
    imp = np.zeros(len(lines))
    for i, s in zip(cand, scores):
        imp[i] = base - float(s)            # positive = removing the line lowers risk = line pushes risk up
    return imp


def render_code(code, imp, rule_lines, top_n=5):
    lines = code.split("\n")
    top = set(np.argsort(-imp)[:top_n]) if imp is not None else set()
    mx = max(imp.max(), 1e-9) if imp is not None else 1
    rows = []
    for i, l in enumerate(lines):
        alpha = 0.0
        if i in top and imp[i] > 0:
            alpha = 0.15 + 0.55 * imp[i] / mx
        tag = f'  <span style="opacity:.7">[rule: {html.escape(rule_lines[i + 1])}]</span>' if (i + 1) in rule_lines else ""
        rows.append(f'<div style="background:rgba(230,60,60,{alpha:.2f});white-space:pre;font-family:monospace;font-size:13px">'
                    f'<span style="opacity:.45">{i + 1:>3} </span>{html.escape(l)}{tag}</div>')
    return '<div style="overflow-x:auto;border:1px solid rgba(128,128,128,.35);padding:6px;border-radius:6px">' + "".join(rows) + "</div>"


# ------------------------------------------------------------------ UI
st.title("VulnLens")
st.caption("Ranks C/C++ functions by how likely they are to contain a vulnerability, so reviewers read the riskiest code first. "
           "A ranking aid, not proof that code is safe or vulnerable.")
if MOCK:
    st.error("MOCK SCORER ACTIVE: this is a UI test, the scores are NOT from the trained model.")

try:
    ensure_backend()
except Exception as e:
    st.error(str(e)); st.stop()

index = json.load(open(EXAMPLES / "index.json")) if (EXAMPLES / "index.json").exists() else []


def load_example():
    name = st.session_state.get("example")
    if name and name != "(none)":
        st.session_state["code"] = (EXAMPLES / name).read_text(encoding="utf-8", errors="replace")
        st.session_state.pop("result", None)


c1, c2 = st.columns([3, 2])
with c2:
    labels = {"(none)": "(none)"}
    labels.update({e["file"]: f'{e["file"]}  [{e["kind"]}]' for e in index})
    st.selectbox("Load an example from the held-out test projects", list(labels), key="example",
                 format_func=lambda k: labels[k], on_change=load_example)
    up = st.file_uploader("or upload a C/C++ file", type=["c", "h", "cc", "cpp", "cxx", "hpp", "txt"])
    if up is not None and st.session_state.get("_up") != up.file_id:
        st.session_state["code"] = up.getvalue().decode("utf-8", errors="replace")
        st.session_state["_up"] = up.file_id
        st.session_state.pop("result", None)
    max_lines = st.slider("Max lines to explain per function", 20, 200, 80, 10)
with c1:
    code = st.text_area("C/C++ source (one function or a whole file)", key="code", height=260)

if st.button("Analyze", type="primary") and code.strip():
    with st.spinner("Splitting (Java) and scoring (model)..."):
        funcs = analyse(code)
        split_note = f"Java backend found {len(funcs)} function(s)."
        if not funcs:
            funcs = [{"name": "(whole snippet)", "startLine": 1, "endLine": code.count("\n") + 1, "code": code, "rules": []}]
            split_note = "No function definition recognised; scoring the whole text as one function."
        scores = score_codes([f["code"] for f in funcs])
        for f, s in zip(funcs, scores):
            f["score"], f["pct"] = float(s), percentile(float(s))
        funcs.sort(key=lambda f: -f["score"])
        st.session_state["result"] = {"funcs": funcs, "note": split_note}
        st.session_state.pop("imp", None)

res = st.session_state.get("result")
if res:
    funcs = res["funcs"]
    st.write(res["note"])
    sev = {"high": 3, "medium": 2, "low": 1}
    df = pd.DataFrame([{
        "Rank": i + 1, "Function": f["name"], "Lines": f'{f["startLine"]}-{f["endLine"]}',
        "Risk score": round(f["score"], 3),
        "Riskier than % of test functions": None if f["pct"] is None else round(100 * f["pct"], 1),
        "Verdict": band(f["pct"]),
        "Rule hits": len(f["rules"]),
        "Worst rule severity": max((r["severity"] for r in f["rules"]), key=lambda s: sev[s], default="-"),
    } for i, f in enumerate(funcs)])
    st.dataframe(df, hide_index=True, width="stretch")

    pick = st.selectbox("Inspect a function", range(len(funcs)), format_func=lambda i: f'#{i + 1}  {funcs[i]["name"]}')
    f = funcs[pick]
    left, right = st.columns([3, 2])
    with left:
        key = (pick, f["name"], f["startLine"])
        if st.button("Explain: which lines drive this score? (removes one line at a time)"):
            with st.spinner("Re-scoring the function with each line removed..."):
                st.session_state["imp"] = (key, occlusion(f["code"], f["score"], max_lines))
        imp = st.session_state["imp"][1] if st.session_state.get("imp", (None,))[0] == key else None
        rule_lines = {r["relLine"]: r["id"] for r in f["rules"]}
        st.markdown(render_code(f["code"], imp, rule_lines), unsafe_allow_html=True)
        st.caption("Red shading: the five lines whose removal lowers the model's risk score the most. "
                   "Tags in brackets: lines hit by the rule-based scanner." if imp is not None else
                   "Click Explain to shade the lines that push the score up. Tags in brackets: rule-based scanner hits.")
    with right:
        st.metric("Model risk score", f'{f["score"]:.3f}')
        if f["pct"] is not None:
            st.write(f'Riskier than **{100 * f["pct"]:.1f}%** of functions in the held-out test projects. **{band(f["pct"])}**.')
        m = run_metrics()
        if m:
            st.caption(f'On unseen test projects, the top 10% by score contained {100 * m["recall_top10"]:.0f}% of all vulnerable functions '
                       f'(precision {100 * m["precision_top10"]:.0f}%, base rate {100 * m["prevalence"]:.1f}%).')
        st.markdown("**Rule-based scanner (how it is usually done today)**")
        if f["rules"]:
            st.dataframe(pd.DataFrame([{"line": r["relLine"], "rule": r["id"], "severity": r["severity"], "CWE": r["cwe"],
                                        "why": r["message"]} for r in f["rules"]]), hide_index=True)
        else:
            st.write("No rule fired.")

with st.expander("Limits and responsible use"):
    st.markdown(
        "- Trained on DiverseVul (C/C++ functions from open-source projects, labels from security-fix commits). Labels are noisy: a fixed function is assumed to have been vulnerable.\n"
        "- It ranks risk; most high-ranked functions are still not vulnerable, and many vulnerable ones are ranked low. It supports human review, it never replaces it.\n"
        "- Only the start and end of long functions are visible to the model; other languages and unusual coding styles were not tested.\n"
        "- The scores are only meaningful against the held-out test distribution shown above.\n"
        "- Source code pasted here stays on this machine. The model is public data only; the same ideas could help attackers find weak code, but the dataset is already public.")
