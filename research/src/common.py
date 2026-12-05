"""Shared pieces for E1 runs: data loading, folds, metrics, and the run-folder convention.

Run folder: experiments/E1_wesad/runs/<RUN_ID>_<slug>/ with config.yaml, metrics.json,
per_subject.csv, notes.md. Run IDs are never reused.
"""
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
FEAT_DIR = ROOT / "data" / "features"
EXP_DIR = ROOT / "experiments" / "E1_wesad"
FOLD_FILE = EXP_DIR / "folds.json"

TASKS = {
    # name: (labels kept, function label -> target)
    "off_baseline": ((1, 2, 3, 4), lambda y: (y != 1).astype(int)),
    "stress": ((1, 2, 3, 4), lambda y: (y == 2).astype(int)),
    "three_class": ((1, 2, 3), lambda y: (y - 1).astype(int)),
}


def load_features() -> pd.DataFrame:
    files = sorted(FEAT_DIR.glob("S*.pkl"), key=lambda p: int(p.stem[1:]))
    return pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)


def folds(subjects) -> list:
    """Leave-one-subject-out; written once, then always read back so every run uses the same file."""
    if not FOLD_FILE.exists():
        FOLD_FILE.parent.mkdir(parents=True, exist_ok=True)
        subs = sorted(subjects, key=lambda s: int(s[1:]))
        FOLD_FILE.write_text(json.dumps([{"fold": i, "test": [s], "train": [t for t in subs if t != s]}
                                         for i, s in enumerate(subs)], indent=1))
    return json.loads(FOLD_FILE.read_text())


def fold_hash() -> str:
    return hashlib.sha256(FOLD_FILE.read_bytes()).hexdigest()[:12]


# ----------------------------------------------------------------------------- metrics
def ece(conf, correct, bins=15):
    conf, correct = np.asarray(conf), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(correct[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def aurc(conf, correct):
    """Area under the risk-coverage curve (lower is better)."""
    order = np.argsort(-np.asarray(conf))
    err = 1 - np.asarray(correct, float)[order]
    return float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))


def classification_metrics(y, proba, base_mask=None):
    """proba: [n, K]. base_mask marks baseline windows, for the false-alarm rate on binary tasks."""
    pred = proba.argmax(1)
    conf = proba.max(1)
    correct = pred == y
    out = {"n": int(len(y)), "macro_f1": float(f1_score(y, pred, average="macro")),
           "acc": float(correct.mean()), "ece": ece(conf, correct), "aurc": aurc(conf, correct)}
    if proba.shape[1] == 2:
        out["auroc"] = float(roc_auc_score(y, proba[:, 1])) if len(set(y)) == 2 else float("nan")
        if base_mask is not None and base_mask.any():
            out["false_alarm_rate"] = float((pred[base_mask] == 1).mean())
    return out


def summarise(per_subject: pd.DataFrame, group_cols) -> dict:
    metrics = [c for c in per_subject.columns if c not in group_cols + ["subject", "seed", "n"]]
    # average seeds within subject first, then mean +- SD over subjects
    by_subj = per_subject.groupby(group_cols + ["subject"])[metrics].mean().reset_index()
    out = {}
    for key, g in by_subj.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        out["/".join(map(str, key))] = {m: {"mean": round(float(g[m].mean()), 4), "sd": round(float(g[m].std()), 4)}
                                        for m in metrics if g[m].notna().any()}
    return out


# ----------------------------------------------------------------------------- run folder
def start_run(run_id: str, slug: str, config: dict, script: str) -> Path:
    d = EXP_DIR / "runs" / f"{run_id}_{slug}"
    if (d / "metrics.json").exists():
        raise SystemExit(f"{run_id} already has results; run IDs are never reused -- pick a new ID")
    d.mkdir(parents=True, exist_ok=True)
    src = Path(script).read_bytes()
    meta = {"run_id": run_id, "experiment": "E1", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "script": Path(script).name, "script_sha256": hashlib.sha256(src).hexdigest()[:12],
            "fold_file_sha256": fold_hash(), "python": sys.version.split()[0], "platform": platform.platform()}
    lines = [f"{k}: {json.dumps(v)}" for k, v in {**meta, **config}.items()]
    (d / "config.yaml").write_text("\n".join(lines) + "\n")
    return d


def finish_run(d: Path, per_subject: pd.DataFrame, summary: dict, notes: str):
    per_subject.to_csv(d / "per_subject.csv", index=False)
    (d / "metrics.json").write_text(json.dumps(summary, indent=1))
    (d / "notes.md").write_text(notes)
