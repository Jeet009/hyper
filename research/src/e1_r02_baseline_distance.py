"""E1-R02: per-person off-baseline scores on hand-crafted features (no training, no labels from others).

For each subject alone:
  memory      = baseline windows fully inside the first 70% of the baseline block (0.25 s step)
  calibration = baseline windows starting >= 60 s after the memory region ends (5 s step), split
                into two time halves for cross-fitted conformal thresholds
  test        = evaluation windows (30 s step) of stress / amusement / meditation
Features are z-scored with memory mean/SD. Scores: Mahalanobis (Ledoit-Wolf) and mean distance to
the k=5 nearest memory windows.
"""
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from common import finish_run, folds, load_features, start_run, summarise
from features import ACC_COLS, BVP_COLS, EDA_COLS

RUN_ID, SLUG = "E1-R02", "baseline_distance"
FEATURE_SETS = {"physio": EDA_COLS + BVP_COLS, "physio_acc": EDA_COLS + BVP_COLS + ACC_COLS}
MEM_FRAC, GAP_S, WIN_S, CAL_STEP_S, K, ALPHA = 0.7, 60, 60, 5, 5, 0.05


def conformal_far(cal_a, cal_b, pos_scores):
    """Threshold at the (1-alpha) conformal quantile of one calibration half, measured on the other; swapped."""
    fars, tprs = [], []
    for fit, held in ((cal_a, cal_b), (cal_b, cal_a)):
        n = len(fit)
        q = np.quantile(fit, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method="higher")
        fars.append((held > q).mean())
        tprs.append({k: (v > q).mean() for k, v in pos_scores.items()})
    return float(np.mean(fars)), {k: float(np.mean([t[k] for t in tprs])) for k in pos_scores}


def subject_scores(s: pd.DataFrame, cols):
    base = s[s.label == 1]
    tb0, tb1 = base.t0.min(), base.t0.max() + WIN_S
    mem_end = tb0 + MEM_FRAC * (tb1 - tb0)
    mem = base[base.t0 + WIN_S <= mem_end]
    cal = base[(base.t0 >= mem_end + GAP_S) & np.isclose(np.mod(base.t0, CAL_STEP_S), 0)]
    test = s[(s.label != 1) & s.is_eval]

    med = mem[cols].median()
    def z(x):
        x = x[cols].fillna(med)
        return ((x - mu) / sd).values
    mu, sd = mem[cols].fillna(med).mean(), mem[cols].fillna(med).std().replace(0, 1)
    zm, zc, zt = z(mem), z(cal), z(test)

    lw = LedoitWolf().fit(zm)
    nn = NearestNeighbors(n_neighbors=K).fit(zm)
    scorers = {"mahalanobis": lambda x: np.sqrt(lw.mahalanobis(x)),
               "knn": lambda x: nn.kneighbors(x)[0].mean(1)}
    half = cal.t0.values < np.median(cal.t0.values)
    out = []
    for name, f in scorers.items():
        sc, st = f(zc), f(zt)
        lab = test.label.values
        def auc(neg, pos):
            return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))
        far, tpr = conformal_far(sc[half], sc[~half], {"stress": st[lab == 2], "amusement": st[lab == 3],
                                                       "meditation": st[lab == 4]})
        out.append({"score": name,
                    "auroc_off_baseline": auc(sc, st),
                    "auroc_stress_vs_baseline": auc(sc, st[lab == 2]),
                    "auroc_stress_vs_other_departures": auc(st[lab != 2], st[lab == 2]),
                    "false_alarm_rate": far, **{f"detect_rate_{k}": v for k, v in tpr.items()},
                    "n_memory": len(mem), "n_calib": len(cal), "baseline_min": round((tb1 - tb0) / 60, 1)})
    return out


def main():
    df = load_features()
    fl = folds(df.subject.unique())  # R02 trains nothing; the fold file just fixes the subject list
    cfg = {"feature_sets": FEATURE_SETS, "memory_fraction": MEM_FRAC, "gap_s": GAP_S, "calib_step_s": CAL_STEP_S,
           "k": K, "alpha": ALPHA, "scores": ["mahalanobis (Ledoit-Wolf)", "knn mean distance"]}
    d = start_run(RUN_ID, SLUG, cfg, __file__)
    rows = []
    for f in fl:
        sid = f["test"][0]
        s = df[df.subject == sid]
        for fs, cols in FEATURE_SETS.items():
            for r in subject_scores(s, cols):
                rows.append({"features": fs, "subject": sid, "seed": 0, **r})
    per = pd.DataFrame(rows)
    per_m = per.drop(columns=["n_memory", "n_calib", "baseline_min"])
    summary = summarise(per_m, ["features", "score"])
    notes = ("# E1-R02 notes\n\nPer-person, label-free off-baseline detector. auroc_off_baseline: held-out late "
             "baseline windows vs every stress/amusement/meditation eval window. auroc_stress_vs_other_departures "
             "asks whether the score ranks stress above amusement/meditation (0.5 = not stress-specific). "
             f"false_alarm_rate: conformal threshold at alpha={ALPHA}, cross-fitted on two halves of the "
             "calibration windows; detect_rate_* uses the same threshold.\n\nCaveat: only the late part of the "
             "baseline is available as held-out negatives (~5 min per person), so FAR estimates are coarse.\n")
    finish_run(d, per, summary, notes)
    print(d)


if __name__ == "__main__":
    main()
