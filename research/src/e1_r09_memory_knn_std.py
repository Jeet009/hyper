"""E1-R09 (supersedes E1-R04): baseline-memory kNN with standardised embedding dimensions.

R04 compared L2-normalised raw embeddings. Pretrained embeddings are nearly parallel (mean |cos| between
random windows 0.84 for PaPaGei, 0.91 for MOMENT), so those distances were dominated by noise and
stress-vs-baseline AUROC fell below 0.5. Here every embedding dimension is z-scored with the mean/SD of
the OTHER 14 subjects (no test-subject statistics), then the same kNN-to-memory score is used.
Everything else (memory lengths, calibration windows, k, alpha) is identical to R04.
"""
import numpy as np
import pandas as pd

import e1_r04_memory_knn as r04
from common import FEAT_DIR, finish_run, folds, start_run, summarise
from e1_r02_baseline_distance import ALPHA, conformal_far
from features import BVP_COLS, EDA_COLS
from sklearn.neighbors import NearestNeighbors

RUN_ID, SLUG = "E1-R09", "memory_knn_std_supersedes_R04"


def main():
    subs = sorted([f.stem for f in r04.EMB.glob("S*.npz")], key=lambda s: int(s[1:]))
    folds(subs)
    E = {s: np.load(r04.EMB / f"{s}.npz") for s in subs}
    cfg = {"supersedes": "E1-R04", "change": "embedding dims z-scored with other subjects' mean/SD instead of L2-normalised",
           "memory_lengths_min": r04.LENGTHS, "gap_s": r04.GAP_S, "k": r04.K, "alpha": ALPHA,
           "spaces": ["papagei", "moment", "both", "handcrafted"], "window_step_s": 5}
    run_dir = start_run(RUN_ID, SLUG, cfg, __file__)
    rows = []
    for sid in subs:
        e = E[sid]
        z = {}
        for key, name in (("bvp_papagei", "papagei"), ("eda_moment", "moment")):
            others = np.vstack([E[o][key] for o in subs if o != sid])
            z[name] = (e[key] - others.mean(0)) / (others.std(0) + 1e-6)
        z["both"] = np.hstack([z["papagei"] / np.sqrt(z["papagei"].shape[1]), z["moment"] / np.sqrt(z["moment"].shape[1])])
        t0, lab, ev = e["t0"], e["label"], e["is_eval"]
        hc_df = pd.read_pickle(FEAT_DIR / f"{sid}.pkl").set_index("t0").loc[t0, EDA_COLS + BVP_COLS]
        base = lab == 1
        tb0, tb1 = t0[base].min(), t0[base].max() + r04.WIN_S
        cut = tb0 + r04.MEM_FRAC * (tb1 - tb0)
        cal = base & (t0 >= cut + r04.GAP_S)
        half = t0[cal] < np.median(t0[cal])
        test = (~base) & ev
        for L in r04.LENGTHS:
            mem_end = cut if L == "full" else min(cut, tb0 + 60 * L)
            mem = base & (t0 + r04.WIN_S <= mem_end)
            hc = hc_df.fillna(hc_df[mem].median()).values
            hc = (hc - hc[mem].mean(0)) / (np.nan_to_num(hc[mem].std(0)) + 1e-3)
            for name, X in {**z, "handcrafted": hc}.items():
                nn = NearestNeighbors(n_neighbors=int(min(r04.K, mem.sum()))).fit(X[mem])
                sc, st = nn.kneighbors(X[cal])[0].mean(1), nn.kneighbors(X[test])[0].mean(1)
                lt = lab[test]
                far, tpr = conformal_far(sc[half], sc[~half], {"stress": st[lt == 2]})
                rows.append({"space": name, "memory": str(L), "subject": sid, "seed": 0, "n_memory": int(mem.sum()),
                             "auroc_off_baseline": r04.auc(sc, st), "auroc_stress_vs_baseline": r04.auc(sc, st[lt == 2]),
                             "auroc_stress_vs_other_departures": r04.auc(st[lt != 2], st[lt == 2]),
                             "false_alarm_rate": far, "detect_rate_stress": tpr["stress"]})
    per = pd.DataFrame(rows)
    summary = summarise(per.drop(columns=["n_memory"]), ["space", "memory"])
    notes = ("# E1-R09 notes\n\nSupersedes E1-R04 (distance on raw L2-normalised embeddings was dominated by "
             "shared directions; see R04 stress-vs-baseline AUROC < 0.5). Per-dimension standardisation uses "
             "only the other 14 subjects. MOMENT still lacks the EDA level (RevIN).\n")
    finish_run(run_dir, per, summary, notes)
    print(run_dir)


if __name__ == "__main__":
    main()
