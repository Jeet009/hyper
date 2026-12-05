"""E1-R01: hand-crafted wrist features + logistic regression / random forest, leave-one-subject-out.

Population classifiers (no per-person normalisation). Train on every 0.25 s window of the 14 training
subjects; test on the held-out subject's evaluation windows (30 s step).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import TASKS, classification_metrics, finish_run, folds, load_features, start_run, summarise
from features import ACC_COLS, BVP_COLS, EDA_COLS

RUN_ID, SLUG = "E1-R01", "features_lr_rf"
FEATURE_SETS = {"physio": EDA_COLS + BVP_COLS, "physio_acc": EDA_COLS + BVP_COLS + ACC_COLS}
SEEDS = [0, 1, 2]


def models(seed):
    yield "lr", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=2000, class_weight="balanced"))
    yield "rf", make_pipeline(SimpleImputer(strategy="median"),
                              RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_samples=20000,
                                                     class_weight="balanced", n_jobs=-1, random_state=seed))


def main():
    df = load_features()
    fl = folds(df.subject.unique())
    cfg = {"feature_sets": FEATURE_SETS, "models": ["lr", "rf"], "seeds": SEEDS, "tasks": list(TASKS),
           "train_windows": "all 0.25 s-step windows of training subjects", "test_windows": "eval (30 s step)",
           "rf": "200 trees, min_samples_leaf=20, max_samples=20000, class_weight=balanced",
           "lr": "class_weight=balanced, standardised", "note": "lr is deterministic: seed 0 only"}
    d = start_run(RUN_ID, SLUG, cfg, __file__)
    rows = []
    for f in fl:
        tr = df[df.subject.isin(f["train"])]
        te = df[df.subject.isin(f["test"]) & df.is_eval]
        for task, (keep, target) in TASKS.items():
            trk, tek = tr[tr.label.isin(keep)], te[te.label.isin(keep)]
            ytr, yte = target(trk.label.values), target(tek.label.values)
            base = (tek.label.values == 1) if task != "three_class" else None
            for fs, cols in FEATURE_SETS.items():
                for seed in SEEDS:
                    for name, m in models(seed):
                        if name == "lr" and seed != SEEDS[0]:
                            continue
                        m.fit(trk[cols].values, ytr)
                        p = m.predict_proba(tek[cols].values)
                        rows.append({"task": task, "features": fs, "model": name, "seed": seed,
                                     "subject": f["test"][0], **classification_metrics(yte, p, base)})
        print(f"fold {f['fold']} ({f['test'][0]}) done", flush=True)
    per = pd.DataFrame(rows)
    summary = summarise(per, ["task", "features", "model"])
    notes = ("# E1-R01 notes\n\nPopulation baseline, no per-person normalisation. AUROC/F1 per held-out subject, "
             "then mean +- SD over 15 subjects (RF averaged over seeds 0-2 first). false_alarm_rate = share of the "
             "subject's baseline windows predicted positive at p >= 0.5.\n")
    finish_run(d, per, summary, notes)
    print(d)


if __name__ == "__main__":
    main()
