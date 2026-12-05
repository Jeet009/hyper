"""E2: learned wrist encoder. Runs (one run folder each, IDs never reused):

  E2-R01  supervised from scratch on WESAD training subjects (no self-supervised pretraining)
  E2-R02  self-supervised pretraining on PPG-DaLiA + BIG IDEAs only, encoder frozen
  E2-R03  E2-R02's encoder fine-tuned on WESAD training subjects
  E2-R04  E2-R03 + hand-crafted-feature teacher during fine-tuning (features never used at inference)
  E2-R00  reference: E1 hand-crafted pipeline re-evaluated here on the intensity metric (not a new model)

Fine-tuning objective: condition cross-entropy + supervised contrastive (positives = same condition, other
person) + within-person intensity ranking against WESAD self-reports (PANAS 'Stressed' + STAI anxiety).
Evaluation per held-out subject (E1 splits): linear probe (E1 tasks), kNN-to-own-baseline (R09 protocol),
and intensity = Spearman between the per-session mean score and the person's self-report (5 sessions).

Usage: python run.py [--quick]   (--quick: 2 folds, tiny epochs, for a local smoke test)
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import data as D
from encoder import Heads, WristEncoder, augment, count_params, info_nce, rank_loss, sup_con
from features import BVP_COLS, EDA_COLS, window_features

QUICK = "--quick" in sys.argv
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
OUT = "/kaggle/working" if D.KAGGLE else os.path.join(os.path.dirname(__file__), "..", "experiments", "E2_encoder", "runs_local")
SEEDS = [0] if QUICK else [0, 1, 2]
PRE_STEPS = 60 if QUICK else 12000
FT_EPOCHS = 1 if QUICK else 25
BATCH = 256
TASKS = {"off_baseline": ((1, 2, 3, 4), lambda y: (y != 1).astype(int)),
         "stress": ((1, 2, 3, 4), lambda y: (y == 2).astype(int)),
         "three_class": ((1, 2, 3), lambda y: (y - 1).astype(int))}
FEAT_COLS = EDA_COLS + BVP_COLS
LOG = []


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.append(msg)


def T(x):
    return torch.as_tensor(np.asarray(x, np.float32), device=DEV)


# ----------------------------------------------------------------------------- metrics (same as E1 common.py)
def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(correct[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def aurc(conf, correct):
    err = 1 - correct[np.argsort(-conf)].astype(float)
    return float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))


def cls_metrics(y, p, base=None):
    pred, conf = p.argmax(1), p.max(1)
    c = pred == y
    out = {"macro_f1": float(f1_score(y, pred, average="macro")), "acc": float(c.mean()), "ece": ece(conf, c), "aurc": aurc(conf, c)}
    if p.shape[1] == 2:
        out["auroc"] = float(roc_auc_score(y, p[:, 1])) if len(set(y)) == 2 else np.nan
        if base is not None and base.any():
            out["false_alarm_rate"] = float((pred[base] == 1).mean())
    return out


def auc(neg, pos):
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


# ----------------------------------------------------------------------------- data loading
def load_wesad():
    subs = {}
    for sid in (D.WESAD_SUBJECTS[:3] if QUICK else D.WESAD_SUBJECTS):
        s = D.wesad_subject(sid, step_s=5)
        hc = window_features(s["raw"])
        hc = hc.set_index("t0")
        s["feat"] = hc.reindex(s["t0"])[FEAT_COLS].values.astype(np.float32)
        del s["raw"]
        subs[sid] = s
        log(f"WESAD {sid}: {len(s['t0'])} windows, sessions {sorted(set(s['session']) - {''})}, "
            f"self-report {[round(r['intensity'], 2) for r in s['selfreport']]}")
    return subs


def load_unlabelled(subs=None):
    if not D.KAGGLE:   # local smoke test only: WESAD signals stand in for the unlabelled corpora
        return [{"rec": k, "t0": v["t0"], "eda": v["eda"], "bvp": v["bvp"], "acc": v["acc"]} for k, v in subs.items()]
    recs = []
    dalia = [p for p in D.find("S*.pkl") if "PPG_FieldStudy" in p]
    for p in dalia[:2] if QUICK else dalia:
        recs.append(D.dalia_subject(p))
        log(f"DaLiA {recs[-1]['rec']}: {len(recs[-1]['t0'])} windows")
    big = sorted(set(os.path.dirname(p) for p in D.find("big-ideas*/0*/EDA_*.csv")))
    for f in big[:1] if QUICK else big:
        t = time.time()
        recs.append(D.bigideas_subject(f, hours=6 if QUICK else 48))
        log(f"BIG {recs[-1]['rec']}: {len(recs[-1]['t0'])} windows ({time.time() - t:.0f}s)")
    return recs


# ----------------------------------------------------------------------------- training
def batch_tensors(src, idx):
    return T(src["eda"][idx]), T(src["bvp"][idx]), T(src["acc"][idx])


def pretrain(recs, seed=0):
    """Self-supervised: InfoNCE between augmented views of temporally adjacent windows (<= 30 s apart)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    eda = np.concatenate([r["eda"] for r in recs]); bvp = np.concatenate([r["bvp"] for r in recs]); acc = np.concatenate([r["acc"] for r in recs])
    rec_id = np.concatenate([np.full(len(r["t0"]), i) for i, r in enumerate(recs)]); t0 = np.concatenate([r["t0"] for r in recs])
    nxt = np.arange(len(t0)) + 1
    ok = (nxt < len(t0))
    ok[ok] &= (rec_id[nxt[ok]] == rec_id[ok]) & (t0[nxt[ok]] - t0[ok] <= 30)
    partner = np.where(ok, np.minimum(nxt, len(t0) - 1), np.arange(len(t0)))
    src = {"eda": eda, "bvp": bvp, "acc": acc}
    enc, heads = WristEncoder().to(DEV), Heads().to(DEV)
    params = list(enc.parameters()) + list(heads.proj.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=PRE_STEPS, pct_start=0.05)
    log(f"pretrain on {len(t0)} unlabelled windows from {len(recs)} recordings, encoder {count_params(enc) / 1e6:.2f}M params")
    enc.train()
    for step in range(PRE_STEPS):
        i = np.random.randint(0, len(t0), BATCH)
        a = augment(*batch_tensors(src, i))
        b = augment(*batch_tensors(src, partner[i]))
        loss = info_nce(heads.proj(enc(*a)), heads.proj(enc(*b)))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if step % 1000 == 0 or step == PRE_STEPS - 1:
            log(f"  pretrain step {step} loss {loss.item():.3f}")
    return enc.state_dict()


def stack(subs, sids):
    keys = ["eda", "bvp", "acc", "label", "target", "feat", "is_eval", "t0", "session"]
    out = {k: np.concatenate([subs[s][k] for s in sids]) for k in keys}
    out["group"] = np.concatenate([np.full(len(subs[s]["t0"]), i) for i, s in enumerate(sids)])
    return out


def finetune(train, init_state, seed, teacher=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    enc = WristEncoder().to(DEV)
    if init_state is not None:
        enc.load_state_dict(init_state)
    feat = None
    if teacher:
        mu, sd = np.nanmean(train["feat"], 0), np.nanstd(train["feat"], 0) + 1e-6
        feat = np.nan_to_num((train["feat"] - mu) / sd)
    heads = Heads(n_cond=4, n_feat=len(FEAT_COLS) if teacher else 0).to(DEV)
    lr_enc = 3e-4 if init_state is not None else 1e-3
    opt = torch.optim.AdamW([{"params": enc.parameters(), "lr": lr_enc}, {"params": heads.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    n = len(train["label"])
    steps = max(1, FT_EPOCHS * n // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr_enc, 1e-3], total_steps=steps, pct_start=0.1)
    cls_w = T(len(train["label"]) / (4 * np.bincount(train["label"] - 1, minlength=4)))
    has_t = ~np.isnan(train["target"])
    enc.train(); heads.train()
    for step in range(steps):
        i = np.random.randint(0, n, BATCH)
        x = augment(*batch_tensors(train, i), strength=0.5)
        z = enc(*x)
        y = torch.as_tensor(train["label"][i] - 1, device=DEV)
        g = torch.as_tensor(train["group"][i], device=DEV)
        loss = F.cross_entropy(heads.cond(z), y, weight=cls_w) + 0.5 * sup_con(heads.proj(z), y, g)
        ht = has_t[i]
        if ht.any():
            s = heads.intensity(z).squeeze(-1)[torch.as_tensor(ht, device=DEV)]
            loss = loss + rank_loss(s, T(train["target"][i][ht]), g[torch.as_tensor(ht, device=DEV)])
        if teacher:
            loss = loss + 0.5 * F.mse_loss(heads.teacher(z), T(feat[i]))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(heads.parameters()), 1.0)
        opt.step(); sched.step()
    return enc, heads


@torch.no_grad()
def embed(enc, src, heads=None):
    enc.eval()
    Z, S, P = [], [], []
    for i in range(0, len(src["eda"]), 512):
        idx = np.arange(i, min(i + 512, len(src["eda"])))
        z = enc(*batch_tensors(src, idx))
        Z.append(z.float().cpu().numpy())
        if heads is not None:
            heads.eval()
            S.append(heads.intensity(z).squeeze(-1).float().cpu().numpy())
            P.append(torch.softmax(heads.cond(z), -1).float().cpu().numpy())
    return np.concatenate(Z), (np.concatenate(S) if S else None), (np.concatenate(P) if P else None)


# ----------------------------------------------------------------------------- evaluation (one held-out subject)
def knn_memory(Ztr, test, Zte):
    """R09 protocol: z-score dims with training subjects' stats; memory = first 70% of baseline; calib = after 60 s gap."""
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    Z = (Zte - mu) / sd
    t0, lab = test["t0"], test["label"]
    base = lab == 1
    tb0, tb1 = t0[base].min(), t0[base].max() + 60
    cut = tb0 + 0.7 * (tb1 - tb0)
    mem, cal = base & (t0 + 60 <= cut), base & (t0 >= cut + 60)
    nn = NearestNeighbors(n_neighbors=5).fit(Z[mem])
    score = nn.kneighbors(Z)[0].mean(1)
    tst = (~base) & test["is_eval"]
    return score, {"knn_auroc_off_baseline": auc(score[cal], score[tst]),
                   "knn_auroc_stress_vs_baseline": auc(score[cal], score[tst & (lab == 2)]),
                   "knn_auroc_stress_vs_other_departures": auc(score[tst & (lab != 2)], score[tst & (lab == 2)])}


def intensity_corr(test, score):
    """Spearman between per-session mean score and self-reported intensity (5 sessions per person)."""
    df = pd.DataFrame({"session": test["session"], "score": score, "target": test["target"]})
    df = df[df.session != ""]
    g = df.groupby("session").agg(score=("score", "mean"), target=("target", "first"))
    if len(g) < 3 or g.target.nunique() < 2:
        return np.nan
    return float(spearmanr(g.score, g.target).correlation)


def probe_tasks(Ztr, train, Zte, test):
    rows, stress_prob = [], None
    ev = test["is_eval"]
    for task, (keep, target) in TASKS.items():
        mtr, mte = np.isin(train["label"], keep), ev & np.isin(test["label"], keep)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
        clf.fit(Ztr[mtr], target(train["label"][mtr]))
        base = (test["label"][mte] == 1) if task != "three_class" else None
        rows.append({"task": task, **cls_metrics(target(test["label"][mte]), clf.predict_proba(Zte[mte]), base)})
        if task == "stress":
            stress_prob = clf.predict_proba(Zte)[:, 1]
    return rows, stress_prob


def evaluate(run_id, Ztr, train, Zte, test, sid, seed, head_score=None, extra=None):
    rows, stress_prob = probe_tasks(Ztr, train, Zte, test)
    knn_score, knn = knn_memory(Ztr, test, Zte)
    inten = {"intensity_rho_knn": intensity_corr(test, knn_score), "intensity_rho_probe": intensity_corr(test, stress_prob)}
    if head_score is not None:
        inten["intensity_rho_head"] = intensity_corr(test, head_score)
    for r in rows:
        r.update({"run": run_id, "subject": sid, "seed": seed, **knn, **inten, **(extra or {})})
    return rows


# ----------------------------------------------------------------------------- run bookkeeping
def save_run(run_id, slug, cfg, rows):
    d = os.path.join(OUT, f"{run_id}_{slug}")
    os.makedirs(d, exist_ok=True)
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(d, "per_subject.csv"), index=False)
    metrics = [c for c in per.columns if c not in ("task", "run", "subject", "seed")]
    by = per.groupby(["task", "subject"])[metrics].mean(numeric_only=True).reset_index()
    summary = {t: {m: {"mean": round(float(g[m].mean()), 4), "sd": round(float(g[m].std()), 4)} for m in metrics if g[m].notna().any()}
               for t, g in by.groupby("task")}
    with open(os.path.join(d, "metrics.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(d, "config.yaml"), "w") as fh:
        meta = {"run_id": run_id, "experiment": "E2", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "device": DEV, "torch": torch.__version__, "quick": QUICK, **cfg}
        fh.write("\n".join(f"{k}: {json.dumps(v)}" for k, v in meta.items()) + "\n")
    log(f"saved {run_id}: " + json.dumps({t: {m: v["mean"] for m, v in s.items()} for t, s in summary.items()}))


def main():
    t_start = time.time()
    common_cfg = {"window_s": 60, "train_step_s": 5, "eval_step_s": 30, "splits": "leave-one-subject-out, E1 subject list",
                  "embedding_dim": 256, "seeds": SEEDS, "finetune_epochs": FT_EPOCHS, "batch": BATCH,
                  "intensity_target": "per session mean of (PANAS Stressed-1)/4 and (STAI anxiety-6)/18"}
    subs = load_wesad()
    sids = list(subs)
    recs = load_unlabelled(subs)
    pre_state = pretrain(recs, seed=0)
    torch.save(pre_state, os.path.join(OUT, "E2_ssl_encoder_seed0.pt"))
    log(f"data + pretraining done in {(time.time() - t_start) / 60:.1f} min")

    results = {k: [] for k in ("R00", "R01", "R02", "R03", "R04")}
    folds = sids[:2] if QUICK else sids
    for fi, test_sid in enumerate(folds):
        tr_sids = [s for s in sids if s != test_sid]
        train, test = stack(subs, tr_sids), stack(subs, [test_sid])
        # R00: hand-crafted reference on the intensity metric (features z-scored by training subjects)
        mu, sd = np.nanmean(train["feat"], 0), np.nanstd(train["feat"], 0) + 1e-6
        Ftr, Fte = np.nan_to_num((train["feat"] - mu) / sd), np.nan_to_num((test["feat"] - mu) / sd)
        results["R00"] += evaluate("E2-R00", Ftr, train, Fte, test, test_sid, 0)
        # R02: frozen self-supervised encoder
        enc = WristEncoder().to(DEV); enc.load_state_dict(pre_state)
        Ztr, _, _ = embed(enc, train); Zte, _, _ = embed(enc, test)
        results["R02"] += evaluate("E2-R02", Ztr, train, Zte, test, test_sid, 0)
        for seed in SEEDS:
            for rid, init, teacher in (("R01", None, False), ("R03", pre_state, False), ("R04", pre_state, True)):
                enc, heads = finetune(train, init, seed, teacher)
                Ztr, _, _ = embed(enc, train)
                Zte, score, prob = embed(enc, test, heads)
                ev = test["is_eval"]
                head_stress = cls_metrics((test["label"][ev] == 2).astype(int), np.stack([1 - prob[ev, 1], prob[ev, 1]], 1),
                                          test["label"][ev] == 1)
                results[rid] += evaluate(f"E2-{rid}", Ztr, train, Zte, test, test_sid, seed, head_score=score,
                                         extra={"head_stress_auroc": head_stress.get("auroc"), "head_stress_ece": head_stress["ece"]})
        log(f"fold {fi} ({test_sid}) done at {(time.time() - t_start) / 60:.1f} min")

    save_run("E2-R00", "handcrafted_reference", {**common_cfg, "note": "E1 physio features, same eval code; not a new model"}, results["R00"])
    save_run("E2-R01", "supervised_scratch", {**common_cfg, "init": "random", "objective": "CE + supcon + rank"}, results["R01"])
    save_run("E2-R02", "ssl_frozen", {**common_cfg, "pretrain": "InfoNCE, adjacent windows, DaLiA + BIG IDEAs", "pretrain_steps": PRE_STEPS,
                                      "seeds": [0]}, results["R02"])
    save_run("E2-R03", "ssl_finetune", {**common_cfg, "init": "E2-R02 encoder", "objective": "CE + supcon + rank"}, results["R03"])
    save_run("E2-R04", "ssl_finetune_teacher", {**common_cfg, "init": "E2-R02 encoder", "objective": "CE + supcon + rank + 0.5 feature MSE"},
             results["R04"])
    with open(os.path.join(OUT, "E2_log.txt"), "w") as fh:
        fh.write("\n".join(LOG))
    log(f"all done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    main()
