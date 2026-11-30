"""
VulnLens final training run: fine-tune UniXcoder on DiverseVul functions (one run = one configuration).

Differences from the Review 2 script:
  --trunc headtail   keep first half + last half of long functions (Review 2 kept only the start)
  --max_len 1024     longer context (UniXcoder supports up to 1024 tokens)
  --abstract         rename project-specific identifiers (tests whether models rely on project names)
  --grad_ckpt        gradient checkpointing, trades speed for memory (needed for 1024 on 8 GB GPUs)
  --stop_after_min   hard time budget for training; the best checkpoint so far is still scored
  saves VALIDATION scores too (needed to tune the TF-IDF + UniXcoder ensemble without touching test)
  works on Windows (no dataloader worker processes)

Output folder (--out): best/ (model + tokenizer + vulnlens_config.json), metrics.json, history.json,
                       val_scores.csv, test_scores.csv, last.pt (resume checkpoint)

Smoke test (2-3 minutes, checks everything end to end):
  python vulnlens_final.py --data C:\\vulnlens\\data --out C:\\vulnlens\\runs\\smoke --smoke
"""
import argparse, json, os, random, time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from vulnlens_common import prepare_code, encode_ids, best_f1_threshold, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with train/val/test.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_name", default="microsoft/unixcoder-base")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--trunc", choices=["head", "headtail"], default="headtail")
    ap.add_argument("--abstract", action="store_true")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--eval_bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--neg_ratio", type=float, default=4.0)
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--val_max", type=int, default=10000, help="validation rows used to pick the best epoch")
    ap.add_argument("--stop_after_min", type=float, default=None)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score_only", action="store_true",
                    help="skip training; score val and test with OUT/best (use after an interrupted run)")
    a = ap.parse_args()
    if a.score_only:
        a.epochs, a.resume = 0, False

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    os.makedirs(a.out, exist_ok=True)
    best_dir, last_path = os.path.join(a.out, "best"), os.path.join(a.out, "last.pt")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "(NO GPU)")
    print("Config:", json.dumps(vars(a)))

    tr, va, te = (pd.read_parquet(os.path.join(a.data, f"{s}.parquet")) for s in ("train", "val", "test"))
    if a.smoke:
        a.epochs, a.max_train, a.val_max = 1, 1500, 500
        va, te = va.sample(500, random_state=1), te.sample(500, random_state=1)
    for df in (tr, va, te):
        df.reset_index(drop=True, inplace=True)

    pos, neg = tr[tr.target == 1], tr[tr.target == 0]
    neg = neg.sample(n=min(len(neg), int(a.neg_ratio * len(pos))), random_state=a.seed)
    trs = pd.concat([pos, neg]).sample(frac=1, random_state=a.seed)
    if a.max_train and len(trs) > a.max_train:
        trs = trs.sample(n=a.max_train, random_state=a.seed)
    n_pos, n_neg = int(trs.target.sum()), int((trs.target == 0).sum())
    print(f"Train sample: {len(trs)} rows ({n_pos} vulnerable / {n_neg} safe); full train = {len(tr)}")
    va_sel = va.sample(n=min(len(va), a.val_max), random_state=a.seed)

    tok = AutoTokenizer.from_pretrained(a.model_name)
    t0 = time.time()
    enc = lambda df: encode_ids(tok, [prepare_code(c, a.abstract) for c in df["func"]], a.max_len, a.trunc)
    if a.score_only:
        assert os.path.exists(best_dir), f"--score_only needs {best_dir} (the saved best model)"
        ids_tr, ids_vsel, ids_va, ids_te = [], [], enc(va), enc(te)
        print(f"Tokenised val/test in {time.time() - t0:.0f}s")
    else:
        ids_tr, ids_vsel, ids_va, ids_te = enc(trs), enc(va_sel), enc(va), enc(te)
        print(f"Tokenised in {time.time() - t0:.0f}s; train rows hitting the limit: "
              f"{np.mean([len(x) >= a.max_len for x in ids_tr]):.1%}")
    y_tr = trs["target"].tolist()

    model = AutoModelForSequenceClassification.from_pretrained(a.model_name, num_labels=2).to(device)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, n_neg / max(1, n_pos)], device=device))

    def pad(batch_ids):
        return tok.pad({"input_ids": batch_ids}, padding=True, return_tensors="pt")

    @torch.no_grad()
    def predict(m, all_ids):
        m.eval()
        order = np.argsort([len(x) for x in all_ids])
        probs = np.zeros(len(all_ids), dtype=np.float32)
        for i in range(0, len(all_ids), a.eval_bs):
            idx = order[i:i + a.eval_bs]
            b = pad([all_ids[j] for j in idx]).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits = m(**b).logits
            probs[idx] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        return probs

    n_batches = (len(ids_tr) + a.bs - 1) // a.bs
    steps = max(1, (n_batches // a.grad_accum) * a.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    start_epoch, best_pr, history = 0, -1.0, []
    if a.resume and os.path.exists(last_path):
        st = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start_epoch, best_pr, history = st["epoch"] + 1, st["best_pr"], st["history"]
        print(f"Resumed after epoch {start_epoch}; best val PR-AUC so far {best_pr:.4f}")

    if a.score_only and os.path.exists(os.path.join(a.out, "history.json")):
        history = json.load(open(os.path.join(a.out, "history.json")))
        print("History from the interrupted run:", history)

    t_start, stop = time.time(), False
    for ep in range(start_epoch, a.epochs):
        model.train(); run, nb = 0.0, 0
        perm = np.random.RandomState(a.seed + ep).permutation(len(ids_tr))
        opt.zero_grad()
        for step in range(n_batches):
            idx = perm[step * a.bs:(step + 1) * a.bs]
            b = pad([ids_tr[j] for j in idx]).to(device)
            labels = torch.tensor([y_tr[j] for j in idx], dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits = model(**b).logits
            loss = loss_fn(logits.float(), labels) / a.grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % a.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()
            run += loss.item() * a.grad_accum; nb += 1
            if step % 100 == 0:
                print(f"ep {ep + 1}/{a.epochs} step {step}/{n_batches} loss {run / nb:.4f} "
                      f"elapsed {(time.time() - t_start) / 60:.1f} min", flush=True)
            if a.stop_after_min and step % 50 == 0 and (time.time() - t_start) / 60 > a.stop_after_min:
                print(f"Time budget of {a.stop_after_min} min reached; stopping training early.")
                stop = True
                break

        pr = float(average_precision_score(va_sel["target"], predict(model, ids_vsel)))
        history.append({"epoch": ep + 1, "train_loss": run / max(1, nb), "val_pr_auc": pr,
                        "minutes": (time.time() - t_start) / 60, "partial": stop})
        print(f"== epoch {ep + 1}: train loss {run / max(1, nb):.4f} | val PR-AUC {pr:.4f}", flush=True)
        if pr > best_pr:
            best_pr = pr
            model.save_pretrained(best_dir); tok.save_pretrained(best_dir)
            json.dump({"max_len": a.max_len, "trunc": a.trunc, "abstract": a.abstract,
                       "model_name": a.model_name}, open(os.path.join(best_dir, "vulnlens_config.json"), "w"))
            print("   saved new best model", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best_pr": best_pr, "history": history}, last_path)
        json.dump(history, open(os.path.join(a.out, "history.json"), "w"), indent=2)
        if stop:
            break

    print("Scoring full validation and test sets with the best checkpoint ...", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    sva, ste = predict(model, ids_va), predict(model, ids_te)
    thr = best_f1_threshold(va["target"], sva)
    res = {"model": "UniXcoder fine-tuned", "config": vars(a), "train_rows": len(trs),
           "train_pos": n_pos, "train_neg": n_neg,
           "val": evaluate(va["target"], sva, thr), "test": evaluate(te["target"], ste, thr), "history": history}
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    pd.DataFrame({"uid": va["uid"], "target": va["target"], "score": sva}).to_csv(os.path.join(a.out, "val_scores.csv"), index=False)
    pd.DataFrame({"uid": te["uid"], "target": te["target"], "score": ste}).to_csv(os.path.join(a.out, "test_scores.csv"), index=False)
    print(json.dumps(res["test"], indent=2))
    print("DONE", a.out)


if __name__ == "__main__":
    main()
