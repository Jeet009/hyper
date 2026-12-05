"""E1-R04: per-person baseline memory in embedding space (idea #2) + calibration-length sweep.

Per subject, no training and no labels from anyone:
  memory      = the first L minutes of the baseline block, L in {1, 2, 5, 10} min and "full" (first 70%)
  calibration = baseline windows starting >= 60 s after the 70% point (same for every L, so the sweep
                compares like with like); split in two time halves for cross-fitted conformal thresholds
  test        = eval windows (30 s step) of stress / amusement / meditation
Spaces: papagei, moment (each L2-normalised), both (concatenation of the normalised halves), and
handcrafted (R01 physio features z-scored with the memory). Score = mean distance to the k nearest
memory windows, k = min(5, memory size). Windows every 5 s.
"""
import numpy as np
import pandas as pd

from common import FEAT_DIR, ROOT, finish_run, folds, start_run, summarise
from e1_r02_baseline_distance import ALPHA, conformal_far
from features import BVP_COLS, EDA_COLS
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

RUN_ID, SLUG = "E1-R04", "memory_knn_calib_sweep"
EMB = ROOT / "data" / "embeddings"
MEM_FRAC, GAP_S, WIN_S, K = 0.7, 60, 60, 5
LENGTHS = [1, 2, 5, 10, "full"]


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def spaces(e, hc):
    p, m = l2(e["bvp_papagei"]), l2(e["eda_moment"])
    return {"papagei": p, "moment": m, "both": np.hstack([p, m]) / np.sqrt(2), "handcrafted": hc}


def auc(neg, pos):
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def main():
    subs = sorted([f.stem for f in EMB.glob("S*.npz")], key=lambda s: int(s[1:]))
    folds(subs)
    cfg = {"memory_lengths_min": LENGTHS, "memory_fraction_full": MEM_FRAC, "gap_s": GAP_S, "k": K, "alpha": ALPHA,
           "spaces": ["papagei", "moment", "both", "handcrafted"], "window_step_s": 5}
    run_dir = start_run(RUN_ID, SLUG, cfg, __file__)
    rows = []
    for sid in subs:
        e = np.load(EMB / f"{sid}.npz")
        t0, lab, ev = e["t0"], e["label"], e["is_eval"]
        hc_df = pd.read_pickle(FEAT_DIR / f"{sid}.pkl").set_index("t0").loc[t0, EDA_COLS + BVP_COLS]
        base = lab == 1
        tb0, tb1 = t0[base].min(), t0[base].max() + WIN_S
        cut = tb0 + MEM_FRAC * (tb1 - tb0)
        cal = base & (t0 >= cut + GAP_S)
        half = t0[cal] < np.median(t0[cal])
        test = (~base) & ev
        for L in LENGTHS:
            mem_end = cut if L == "full" else min(cut, tb0 + 60 * L)
            mem = base & (t0 + WIN_S <= mem_end)   # 1 min of memory = a single 60 s window
            hc = hc_df.fillna(hc_df[mem].median()).values
            hc = (hc - hc[mem].mean(0)) / (np.nan_to_num(hc[mem].std(0)) + 1e-3)
            for name, X in spaces(e, hc).items():
                k = int(min(K, mem.sum()))
                nn = NearestNeighbors(n_neighbors=k).fit(X[mem])
                sc, st = nn.kneighbors(X[cal])[0].mean(1), nn.kneighbors(X[test])[0].mean(1)
                lt = lab[test]
                far, tpr = conformal_far(sc[half], sc[~half], {"stress": st[lt == 2]})
                rows.append({"space": name, "memory": str(L), "subject": sid, "seed": 0, "n_memory": int(mem.sum()),
                             "auroc_off_baseline": auc(sc, st), "auroc_stress_vs_baseline": auc(sc, st[lt == 2]),
                             "auroc_stress_vs_other_departures": auc(st[lt != 2], st[lt == 2]),
                             "false_alarm_rate": far, "detect_rate_stress": tpr["stress"]})
        print(sid, flush=True)
    per = pd.DataFrame(rows)
    summary = summarise(per.drop(columns=["n_memory"]), ["space", "memory"])
    summary["memory_windows_median"] = per.groupby("memory").n_memory.median().to_dict()
    notes = ("# E1-R04 notes\n\nLabel-free per-person detector in pretrained-embedding space; compare with R02 "
             "(handcrafted, full memory). The 'handcrafted' space here repeats R02's kNN at 5 s windows so the "
             "calibration-length sweep has a like-for-like reference. MOMENT embeddings lack the EDA level "
             "(RevIN), so moment-only results understate what EDA can do.\n")
    finish_run(run_dir, per, summary, notes)
    print(run_dir)


if __name__ == "__main__":
    main()
