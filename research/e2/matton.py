"""E7-R08: base paper (Matton et al., CHIL 2023) re-implemented on WESAD with the E7-R01 benchmark protocol.

EDA only, 60 s windows at 4 Hz (240 samples). Per held-out person (leave-one-subject-out, 15 folds):
  1. SimCLR pretraining of a 1-D CNN on UNLABELLED windows of the 14 training people (every 5 s over the
     whole recording, any label), as Matton et al. pretrain on the unlabelled WESAD training data.
     InfoNCE, cosine similarity, tau = 0.1; Adam lr 1e-3, batch 256, dropout 0.1, early stopping on the loss.
     Augmentations: their generic and EDA-specific set, including scaling of the whole signal and of the
     tonic part by 0.25-2.
  2. matton_ssl: encoder frozen.
     matton_ft: encoder + linear classifier, all weights fine-tuned for stress vs. non-stress on the training
     people's labelled 5 s windows (Adam lr 1e-4, weight decay 0.01, batch 32), as in the paper.
  3. Both are then evaluated exactly like every model in E7-R01: frozen 128-d embedding of the 30 s windows,
     logistic-regression probe (C = 0.1, class-balanced), 3-class probe and label-free kNN score.
Choices the paper does not fix (layer widths, kernel sizes, augmentation strengths, epochs) are in CFG.
Usage: python matton.py [--quick]
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import run as R
from encoder import info_nce

QUICK = "--quick" in sys.argv
DEV = R.DEV
CFG = dict(widths=[32, 64, 128], kernel=7, stride=2, emb_dim=128, dropout=0.1, tau=0.1,
           pre_lr=1e-3, pre_bs=256, pre_max_epochs=3 if QUICK else 60, pre_patience=10,
           ft_lr=1e-4, ft_wd=0.01, ft_bs=32, ft_epochs=1 if QUICK else 10, unlabelled_step_s=5, seed=0)
RUN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "E7_benchmark", "runs",
                       "E7-R08_matton_wesad" + ("_quick" if QUICK else ""))
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


# ----------------------------------------------------------------------------- model
class MattonEncoder(nn.Module):
    """Three blocks of Conv1D, BatchNorm, Dropout, ReLU, then one linear layer."""

    def __init__(self, c=CFG):
        super().__init__()
        layers, cin = [], 1
        for w in c["widths"]:
            layers += [nn.Conv1d(cin, w, c["kernel"], stride=c["stride"], padding=c["kernel"] // 2),
                       nn.BatchNorm1d(w), nn.Dropout(c["dropout"]), nn.ReLU()]
            cin = w
        self.conv = nn.Sequential(*layers)
        n = 240
        for _ in c["widths"]:
            n = (n + 2 * (c["kernel"] // 2) - c["kernel"]) // c["stride"] + 1
        self.fc = nn.Linear(cin * n, c["emb_dim"])

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


# ----------------------------------------------------------------------------- augmentations (batched, x: [B,1,240] in uS)
def _smooth(x, k):
    return F.avg_pool1d(F.pad(x, (k // 2, k - 1 - k // 2), mode="replicate"), k, stride=1)


def augment(x):
    B, _, T = x.shape
    dev = x.device
    sd = x.std(-1, keepdim=True) + 1e-3
    pick = lambda p=0.3: (torch.rand(B, 1, 1, device=dev) < p).float()
    tonic = _smooth(x, 41)
    # EDA-specific: tonic amplitude scale (0.25-2) and tonic warp
    m = pick(); x = x + m * tonic * (torch.empty(B, 1, 1, device=dev).uniform_(0.25, 2.0) - 1)
    m = pick(); x = x + m * tonic * 0.2 * torch.randn(B, 1, 1, device=dev) * torch.linspace(-1, 1, T, device=dev)
    # generic amplitude scale (0.25-2) and amplitude warp
    m = pick(); x = x * (1 + m * (torch.empty(B, 1, 1, device=dev).uniform_(0.25, 2.0) - 1))
    m = pick(); x = x * (1 + m * 0.2 * _smooth(torch.randn(B, 1, T, device=dev), 61) * 4)
    # filters: low-pass, high-pass, band-pass, band-stop
    m = pick(0.15); x = m * _smooth(x, 5) + (1 - m) * x
    m = pick(0.15); x = m * (x - _smooth(x, 61) + x.mean(-1, keepdim=True)) + (1 - m) * x
    m = pick(0.15); bp = _smooth(x, 5) - _smooth(x, 61) + x.mean(-1, keepdim=True); x = m * bp + (1 - m) * x
    m = pick(0.15); bs = x - (_smooth(x, 5) - _smooth(x, 61)); x = m * bs + (1 - m) * x
    # Gaussian noise and high-frequency noise
    m = pick(); x = x + m * 0.05 * sd * torch.randn_like(x)
    m = pick(0.2); x = x + m * 0.15 * sd * (torch.randn_like(x) - _smooth(torch.randn_like(x), 3))
    # jump artefact (step change) and loose-sensor artefact (signal drops towards zero for 2-8 s)
    idx = torch.arange(T, device=dev)[None, None, :]
    m = pick(0.2); s = torch.randint(0, T, (B, 1, 1), device=dev)
    x = x + m * (idx >= s).float() * 0.5 * sd * torch.randn(B, 1, 1, device=dev)
    m = pick(0.2); s = torch.randint(0, T - 32, (B, 1, 1), device=dev); L = torch.randint(8, 33, (B, 1, 1), device=dev)
    loose = ((idx >= s) & (idx < s + L)).float() * m
    x = x * (1 - loose) + loose * 0.05 * x.mean(-1, keepdim=True)
    # time shift, temporal cutout, time warp
    m = pick()
    if m.any():
        shift = int(torch.randint(-20, 21, (1,)).item())
        x = m * torch.roll(x, shift, -1) + (1 - m) * x
    m = pick(); s = torch.randint(0, T - 40, (B, 1, 1), device=dev)
    cut = ((idx >= s) & (idx < s + 40)).float() * m
    x = x * (1 - cut) + cut * x.mean(-1, keepdim=True)
    m = pick()
    speed = 1 + m.view(B) * torch.empty(B, device=dev).uniform_(-0.2, 0.2)
    grid = (torch.linspace(-1, 1, T, device=dev)[None, :] * speed[:, None]).clamp(-1, 1)
    g = torch.stack([grid, torch.zeros_like(grid)], -1)[:, None]                    # [B,1,T,2]
    x = F.grid_sample(x[:, :, None, :], g, align_corners=True)[:, :, 0, :]
    return x


# ----------------------------------------------------------------------------- data
def windows(eda, t0s):
    return np.stack([np.clip(eda[int(t * 4): int(t * 4) + 240], 0, None) for t in t0s]).astype(np.float32)[:, None, :]


def load():
    subs = {}
    for sid in (D.WESAD_SUBJECTS[:3] if QUICK else D.WESAD_SUBJECTS):
        r = D.wesad_raw(sid)
        eda = r["eda"].astype(np.float32)
        dur = len(eda) / 4
        t_unl = np.arange(0, dur - 60 + 1e-9, CFG["unlabelled_step_s"])
        t0, lab = D.label_windows(r["label"], 5)
        ev = np.isclose(np.mod(t0, 30), 0)
        subs[sid] = dict(unl=windows(eda, t_unl), X=windows(eda, t0), label=lab, t0=t0, ev=ev)
        log(f"{sid}: {len(t_unl)} unlabelled, {len(t0)} labelled (5 s), {ev.sum()} eval (30 s)")
    return subs


# ----------------------------------------------------------------------------- training
def pretrain(X, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    enc = MattonEncoder().to(DEV)
    head = nn.Linear(CFG["emb_dim"], CFG["emb_dim"]).to(DEV)        # projection g, dropped afterwards
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=CFG["pre_lr"])
    Xt = torch.from_numpy(X)
    best, wait, hist = np.inf, 0, []
    for ep in range(CFG["pre_max_epochs"]):
        enc.train(); head.train()
        perm = torch.randperm(len(Xt))
        tot = n = 0
        for i in range(0, len(perm) - CFG["pre_bs"] + 1, CFG["pre_bs"]):
            xb = Xt[perm[i: i + CFG["pre_bs"]]].to(DEV)
            loss = info_nce(head(enc(augment(xb))), head(enc(augment(xb))), CFG["tau"])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n += 1
        ep_loss = tot / max(n, 1)
        hist.append(ep_loss)
        if ep_loss < best - 1e-3:
            best, wait, state = ep_loss, 0, {k: v.detach().clone() for k, v in enc.state_dict().items()}
        else:
            wait += 1
            if wait >= CFG["pre_patience"]:
                break
    enc.load_state_dict(state)
    return enc, hist


def finetune(enc, X, y, seed):
    torch.manual_seed(seed)
    clf = nn.Linear(CFG["emb_dim"], 2).to(DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(clf.parameters()), lr=CFG["ft_lr"], weight_decay=CFG["ft_wd"])
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))
    for ep in range(CFG["ft_epochs"]):
        enc.train(); clf.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), CFG["ft_bs"]):
            b = perm[i: i + CFG["ft_bs"]]
            if len(b) < 2:
                continue
            loss = F.cross_entropy(clf(enc(Xt[b].to(DEV))), yt[b].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
    return enc


@torch.no_grad()
def embed(enc, X):
    enc.eval()
    return np.concatenate([enc(torch.from_numpy(X[i: i + 512]).to(DEV)).cpu().numpy() for i in range(0, len(X), 512)])


def main():
    import copy
    os.makedirs(RUN_DIR, exist_ok=True)
    subs = load()
    sids = list(subs)
    rows, pre_log = [], {}
    for sid in sids:
        tr = [s for s in sids if s != sid]
        unl = np.concatenate([subs[s]["unl"] for s in tr])
        enc, hist = pretrain(unl, CFG["seed"])
        pre_log[sid] = dict(epochs=len(hist), final_loss=hist[-1], n_windows=len(unl))
        mtr = pd.concat([pd.DataFrame(dict(person=s, label=subs[s]["label"][subs[s]["ev"]], t0=subs[s]["t0"][subs[s]["ev"]])) for s in tr], ignore_index=True)
        mte = pd.DataFrame(dict(person=sid, label=subs[sid]["label"][subs[sid]["ev"]], t0=subs[sid]["t0"][subs[sid]["ev"]]))
        Xtr_ev = np.concatenate([subs[s]["X"][subs[s]["ev"]] for s in tr])
        Xte_ev = subs[sid]["X"][subs[sid]["ev"]]
        rows.append({"model": "matton_ssl", "subject": sid, **R_metrics(embed(enc, Xtr_ev), mtr, embed(enc, Xte_ev), mte)})
        Xft = np.concatenate([subs[s]["X"] for s in tr])
        yft = (np.concatenate([subs[s]["label"] for s in tr]) == 2).astype(int)
        enc_ft = finetune(copy.deepcopy(enc), Xft, yft, CFG["seed"])
        rows.append({"model": "matton_ft", "subject": sid, **R_metrics(embed(enc_ft, Xtr_ev), mtr, embed(enc_ft, Xte_ev), mte)})
        log(sid, f"pretrain {len(hist)} ep (loss {hist[-1]:.3f})",
            *[f"{r['model']}: AUROC {r['stress_auroc']:.3f} acc {r['stress_acc']:.3f}" for r in rows[-2:]])
        pd.DataFrame(rows).to_csv(os.path.join(RUN_DIR, "per_subject.csv"), index=False)
    df = pd.DataFrame(rows)
    summary = df.drop(columns="subject").groupby("model").agg(["mean", "std"]).round(4)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    json.dump({"run": "E7-R08", "finished": datetime.now(timezone.utc).isoformat(), "device": DEV,
               "minutes": round((time.time() - T0) / 60, 1), "params": sum(p.numel() for p in MattonEncoder().parameters()),
               "pretraining": pre_log, "summary": summary.reset_index().to_dict(orient="records")},
              open(os.path.join(RUN_DIR, "metrics.json"), "w"), indent=1)
    json.dump(CFG, open(os.path.join(RUN_DIR, "config.json"), "w"), indent=1)
    print(summary.T)


def R_metrics(Ztr, mtr, Zte, mte):
    """E7-R01 metrics (bench.wesad_fold_metrics), copied so the Kaggle model downloads in bench.py are not imported."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    probe = lambda Z, y: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                       LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")).fit(Z, y)
    out = {}
    ytr, yte = (mtr.label.values == 2).astype(int), (mte.label.values == 2).astype(int)
    p = probe(Ztr, ytr).predict_proba(Zte)
    m = R.cls_metrics(yte, p, mte.label.values == 1)
    out.update({"stress_auroc": m["auroc"], "stress_acc": m["acc"], "stress_f1": m["macro_f1"], "false_alarm_rate": m["false_alarm_rate"]})
    k3tr, k3te = mtr.label.isin([1, 2, 3]).values, mte.label.isin([1, 2, 3]).values
    p3 = probe(Ztr[k3tr], mtr.label.values[k3tr] - 1).predict_proba(Zte[k3te])
    y3 = mte.label.values[k3te] - 1
    out.update({"three_class_acc": float((p3.argmax(1) == y3).mean()), "three_class_f1": float(f1_score(y3, p3.argmax(1), average="macro"))})
    test = {"t0": mte.t0.values, "label": mte.label.values, "is_eval": np.ones(len(mte), bool)}
    _, knn = R.knn_memory(Ztr, test, Zte)
    out["labelfree_stress_vs_baseline"] = knn["knn_auroc_stress_vs_baseline"]
    return out


if __name__ == "__main__":
    main()
