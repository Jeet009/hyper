"""E1-R03: frozen pretrained embeddings + linear probe (leave-one-subject-out), plus a subject-ID probe.

Inputs: data/embeddings/S*.npz from embed.py (windows every 5 s; eval windows = 30 s step).
Feature sets:
  papagei        BVP -> PaPaGei-S, 512-d
  moment_level   EDA -> MOMENT-1-large, 1024-d, + raw EDA mean/SD (MOMENT normalises away the level)
  both           the two above concatenated
  handcrafted    R01's physio features on the same 5 s windows (reference at equal window density)
Probe: standardise -> logistic regression, C=0.1 (fixed a priori, not tuned), class_weight=balanced.
Subject-ID probe: train on the first half of every subject's windows, test on the second half
(chance = 1/15). High accuracy = embeddings carry identity, which hurts cross-person transfer.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import FEAT_DIR, ROOT, TASKS, classification_metrics, finish_run, folds, start_run, summarise
from features import BVP_COLS, EDA_COLS

RUN_ID, SLUG = "E1-R03", "encoder_linear_probe"
EMB = ROOT / "data" / "embeddings"
C = 0.1


def load():
    parts = []
    for f in sorted(EMB.glob("S*.npz"), key=lambda p: int(p.stem[1:])):
        e = np.load(f)
        hc = pd.read_pickle(FEAT_DIR / f"{f.stem}.pkl").set_index("t0").loc[e["t0"], EDA_COLS + BVP_COLS]
        parts.append(dict(subject=np.full(len(e["t0"]), f.stem), t0=e["t0"], label=e["label"], is_eval=e["is_eval"],
                          papagei=e["bvp_papagei"], moment_level=np.hstack([e["eda_moment"], e["eda_level"]]),
                          handcrafted=hc.values))
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    d["both"] = np.hstack([d["papagei"], d["moment_level"]])
    return d


def probe():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def main():
    d = load()
    sets = ["papagei", "moment_level", "both", "handcrafted"]
    fl = folds(np.unique(d["subject"]))
    cfg = {"feature_sets": sets, "probe": f"standardise + logistic regression C={C}, balanced",
           "train_windows": "5 s step (encoder runs; R01 used 0.25 s)", "test_windows": "eval (30 s step)",
           "encoders": {"bvp": "PaPaGei-S papagei_s.pt (Zenodo 13983110)", "eda": "AutonLab/MOMENT-1-large"}}
    run_dir = start_run(RUN_ID, SLUG, cfg, __file__)
    rows = []
    for f in fl:
        tr = np.isin(d["subject"], f["train"])
        te = np.isin(d["subject"], f["test"]) & d["is_eval"]
        for task, (keep, target) in TASKS.items():
            mtr, mte = tr & np.isin(d["label"], keep), te & np.isin(d["label"], keep)
            ytr, yte = target(d["label"][mtr]), target(d["label"][mte])
            base = (d["label"][mte] == 1) if task != "three_class" else None
            for s in sets:
                m = probe().fit(d[s][mtr], ytr)
                rows.append({"task": task, "features": s, "model": "linear_probe", "seed": 0, "subject": f["test"][0],
                             **classification_metrics(yte, m.predict_proba(d[s][mte]), base)})
        print(f"fold {f['fold']} done", flush=True)
    per = pd.DataFrame(rows)
    summary = summarise(per, ["task", "features", "model"])

    # subject-identity probe
    first = np.zeros(len(d["t0"]), bool)
    for sid in np.unique(d["subject"]):
        m = d["subject"] == sid
        first[m] = d["t0"][m] < np.median(d["t0"][m])
    ident = {}
    for s in sets:
        m = probe().fit(d[s][first], d["subject"][first])
        ident[s] = round(float((m.predict(d[s][~first]) == d["subject"][~first]).mean()), 4)
    summary["subject_id_probe_acc"] = ident
    notes = ("# E1-R03 notes\n\nFrozen encoders, linear probe only. subject_id_probe_acc: accuracy of predicting "
             "WHO the window belongs to (first half of each recording -> second half; chance 0.067). "
             "Encoder runs use 5 s training windows instead of R01's 0.25 s for compute; the handcrafted row "
             "here is the equal-density reference.\n")
    finish_run(run_dir, per, summary, notes)
    print(run_dir)


if __name__ == "__main__":
    main()
