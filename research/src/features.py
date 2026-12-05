"""Hand-crafted wrist features on 60 s windows (E1 fixed settings).

One table per subject, windows every 0.25 s (training step). Evaluation windows are the subset whose
start is a multiple of 30 s (50% overlap). A window is kept only if its label is constant over all
60 s and is one of 1 baseline, 2 stress, 3 amusement, 4 meditation.

Usage: python src/features.py data/wesad_wrist data/features
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

WIN_S = 60
STEP_S = 0.25
EVAL_STEP_S = 30
KEEP = (1, 2, 3, 4)


def eda_parts(eda, fs=4):
    """Tonic = 0.05 Hz low-pass of a 1 Hz-smoothed signal; phasic = the rest; SCR peaks on phasic."""
    b, a = butter(2, 1.0 / (fs / 2), "low")
    smooth = filtfilt(b, a, eda)
    b, a = butter(2, 0.05 / (fs / 2), "low")
    tonic = filtfilt(b, a, smooth)
    phasic = smooth - tonic
    pk, props = find_peaks(phasic, prominence=0.01, distance=fs)  # >= 1 s apart
    return smooth, tonic, phasic, pk / fs, props["prominences"]


def bvp_beats(bvp, fs=64):
    """Beat times from band-passed BVP; IBIs outside 0.33-1.5 s (40-180 bpm) are dropped later."""
    b, a = butter(2, [0.5 / (fs / 2), 8.0 / (fs / 2)], "band")
    x = filtfilt(b, a, bvp)
    pk, _ = find_peaks(x, distance=int(0.33 * fs), prominence=np.std(x) * 0.3)
    return pk / fs


def window_features(s, starts=None):
    """starts=None: every 0.25 s window with a constant label (E1 behaviour).
    starts given: exactly those window starts (s), labels ignored (label column = 0)."""
    eda, bvp, acc = s["eda"].astype(np.float64), s["bvp"].astype(np.float64), s["acc"]
    given = starts is not None
    label = s["label"] if not given else np.zeros(len(eda), np.int8)
    smooth, tonic, phasic, scr_t, scr_amp = eda_parts(eda)
    beats = bvp_beats(bvp)
    accm = np.linalg.norm(acc.astype(np.float64), axis=1) / 64.0  # E4 ACC units: 1/64 g
    dur = len(label) / 4
    rows = []
    if not given:
        starts = np.arange(0, dur - WIN_S + 1e-9, STEP_S)
    lab_cum = {k: np.concatenate([[0], np.cumsum(label == k)]) for k in KEEP}
    t4 = np.arange(WIN_S * 4) / 4.0
    for t0 in starts:
        i0, i1 = int(round(t0 * 4)), int(round(t0 * 4)) + WIN_S * 4
        lab = 0 if given else None
        for k in (() if given else KEEP):
            if lab_cum[k][i1] - lab_cum[k][i0] == WIN_S * 4:
                lab = k
                break
        if lab is None:
            continue
        e, tn, ph = smooth[i0:i1], tonic[i0:i1], phasic[i0:i1]
        j0, j1 = np.searchsorted(scr_t, [t0, t0 + WIN_S])
        amps = scr_amp[j0:j1]
        b0, b1 = np.searchsorted(beats, [t0, t0 + WIN_S])
        ibi = np.diff(beats[b0:b1])
        ibi = ibi[(ibi > 0.33) & (ibi < 1.5)]
        dibi = np.diff(ibi)
        a = accm[int(t0 * 32): int(t0 * 32) + WIN_S * 32]
        rows.append({
            "t0": t0, "label": lab,
            "eda_mean": e.mean(), "eda_std": e.std(), "eda_min": e.min(), "eda_max": e.max(),
            "eda_slope": np.polyfit(t4, e, 1)[0],
            "scl_mean": tn.mean(), "scl_slope": np.polyfit(t4, tn, 1)[0],
            "scr_std": ph.std(), "scr_n": len(amps),
            "scr_amp_mean": amps.mean() if len(amps) else 0.0, "scr_amp_sum": amps.sum(),
            "hr_mean": 60 / ibi.mean() if len(ibi) > 5 else np.nan,
            "hr_std": np.std(60 / ibi) if len(ibi) > 5 else np.nan,
            "sdnn": ibi.std() if len(ibi) > 5 else np.nan,
            "rmssd": np.sqrt(np.mean(dibi ** 2)) if len(dibi) > 5 else np.nan,
            "pnn50": np.mean(np.abs(dibi) > 0.05) if len(dibi) > 5 else np.nan,
            "n_beats": len(ibi),
            "acc_mean": a.mean(), "acc_std": a.std(),
        })
    df = pd.DataFrame(rows)
    df["is_eval"] = np.isclose(np.mod(df["t0"], EVAL_STEP_S), 0)
    return df


EDA_COLS = ["eda_mean", "eda_std", "eda_min", "eda_max", "eda_slope", "scl_mean", "scl_slope",
            "scr_std", "scr_n", "scr_amp_mean", "scr_amp_sum"]
BVP_COLS = ["hr_mean", "hr_std", "sdnn", "rmssd", "pnn50", "n_beats"]
ACC_COLS = ["acc_mean", "acc_std"]


def main(in_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(in_dir).glob("S*.npz"), key=lambda p: int(p.stem[1:])):
        dest = out / f"{f.stem}.pkl"
        if dest.exists():
            continue
        df = window_features(np.load(f))
        df.insert(0, "subject", f.stem)
        df.to_pickle(dest)
        print(f"{f.stem}: {len(df)} windows ({df.is_eval.sum()} eval); labels {df.label.value_counts().sort_index().to_dict()}; "
              f"HR NaN {df.hr_mean.isna().mean():.1%}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
