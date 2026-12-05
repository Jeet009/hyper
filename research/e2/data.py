"""E2 data: WESAD (labelled), PPG-DaLiA and BIG IDEAs (unlabelled), all Empatica E4 wrist.

Every window is 60 s and becomes three raw tensors (see encoder.py): eda [2, 240], bvp [1, 1920], acc [4, 1920].
The only per-person step is the EDA reference used for the relative-EDA channel:
  WESAD     median EDA over the person's baseline block (available for a new person at deployment)
  DaLiA     median EDA over the first 10 min of the recording (participants start seated)
  BIG IDEAs median EDA over the person's valid windows (free-living, no protocol)
"""
import glob
import os
import pickle

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

WIN_S = 60
KAGGLE = os.path.exists("/kaggle/input")


def find(pattern):
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))


# ----------------------------------------------------------------------------- raw signals -> window tensors
def to_tensors(eda, bvp, acc, t0s, eda_ref):
    """eda 4 Hz uS, bvp 64 Hz, acc 32 Hz raw E4 units (1/64 g). Returns float16 arrays."""
    bvp32 = resample_poly(bvp.astype(np.float64), 1, 2)
    accg = acc.astype(np.float32) / 64.0
    accm = np.linalg.norm(accg, axis=1, keepdims=True)
    acc4 = np.concatenate([accg, accm], 1).T                                  # [4, T]
    n = len(t0s)
    E = np.zeros((n, 2, 240), np.float32)
    B = np.zeros((n, 1, 1920), np.float32)
    A = np.zeros((n, 4, 1920), np.float32)
    ref = max(float(eda_ref), 0.05)
    for i, t in enumerate(t0s):
        e = np.clip(eda[int(t * 4): int(t * 4) + 240].astype(np.float32), 0, None)
        E[i, 0] = np.log1p(e)
        E[i, 1] = np.clip(e / ref - 1.0, -1.0, 20.0)
        b = bvp32[int(t * 32): int(t * 32) + 1920]
        B[i, 0] = (b - b.mean()) / (b.std() + 1e-6)
        A[i] = acc4[:, int(t * 32): int(t * 32) + 1920]
    return E.astype(np.float16), B.astype(np.float16), A.astype(np.float16)


def label_windows(label4, step_s):
    """Windows whose 4 Hz label is constant and in {1,2,3,4}; returns t0 (s), label."""
    dur = len(label4) / 4
    t0s, labs = [], []
    cum = {k: np.r_[0, np.cumsum(label4 == k)] for k in (1, 2, 3, 4)}
    for t in np.arange(0, dur - WIN_S + 1e-9, step_s):
        i0 = int(round(t * 4))
        for k in (1, 2, 3, 4):
            if cum[k][i0 + 240] - cum[k][i0] == 240:
                t0s.append(t)
                labs.append(k)
                break
    return np.array(t0s), np.array(labs)


# ----------------------------------------------------------------------------- WESAD
def wesad_raw(sid):
    if KAGGLE:
        with open(find(f"WESAD/{sid}/{sid}.pkl")[0], "rb") as fh:
            d = pickle.load(fh, encoding="latin1")
        w = d["signal"]["wrist"]
        label4 = np.asarray(d["label"])[::175].astype(np.int8)
        eda, bvp, acc = np.ravel(w["EDA"]), np.ravel(w["BVP"]), np.asarray(w["ACC"])
        n = min(len(label4), len(eda))
        return dict(eda=eda[:n], bvp=bvp[: n * 16], acc=acc[: n * 8], label=label4[:n])
    s = np.load(os.path.join(os.path.dirname(__file__), "..", "data", "wesad_wrist", f"{sid}.npz"))
    return {k: s[k] for k in ("eda", "bvp", "acc", "label")}


def _mmss(x):
    m, s = str(x).split(".") if "." in str(x) else (str(x), "0")
    return int(m) * 60 + int(s.ljust(2, "0")[:2])


def wesad_selfreport(sid):
    """Per condition session: intensity = mean of (PANAS 'Stressed' - 1) / 4 and (STAI anxiety - 6) / 18.
    Returns list of dicts {session, label, start_s, end_s, stressed, stai, intensity}."""
    path = find(f"WESAD/{sid}/{sid}_quest.csv")[0] if KAGGLE else None
    lines = [l.strip().split(";") for l in open(path)] if path else []
    rows = {}
    for l in lines:
        if l[0].startswith("# "):
            rows.setdefault(l[0][2:].strip(), []).append([v for v in l[1:] if v != ""])
    order = rows["ORDER"][0]
    start, end = rows["START"][0], rows["END"][0]
    lab = {"Base": 1, "TSST": 2, "Fun": 3, "Medi 1": 4, "Medi 2": 4}
    out, q = [], 0
    for i, name in enumerate(order):
        if name not in lab:
            continue
        panas = [float(v) for v in rows["PANAS"][q]]
        stai = [float(v) for v in rows["STAI"][q]]
        stressed = panas[20]
        anx = stai[1] + stai[2] + stai[4] + (5 - stai[0]) + (5 - stai[3]) + (5 - stai[5])
        out.append(dict(session=name, label=lab[name], start_s=_mmss(start[i]), end_s=_mmss(end[i]),
                        stressed=stressed, stai=anx, intensity=0.5 * ((stressed - 1) / 4 + (anx - 6) / 18)))
        q += 1
    return out


def wesad_subject(sid, step_s=5):
    r = wesad_raw(sid)
    t0, lab = label_windows(r["label"], step_s)
    base = lab == 1
    ref = np.median(r["eda"][int(t0[base].min() * 4): int((t0[base].max() + WIN_S) * 4)])
    E, B, A = to_tensors(r["eda"], r["bvp"], r["acc"], t0, ref)
    sr = wesad_selfreport(sid) if KAGGLE else []
    session = np.array([""] * len(t0), dtype=object)
    target = np.full(len(t0), np.nan, np.float32)
    for s in sr:   # assign each window to the questionnaire session whose interval contains its midpoint
        m = (lab == s["label"]) & (t0 + WIN_S / 2 >= s["start_s"] - 120) & (t0 + WIN_S / 2 <= s["end_s"] + 120)
        session[m], target[m] = s["session"], s["intensity"]
    return dict(subject=sid, t0=t0, label=lab, is_eval=np.isclose(np.mod(t0, 30), 0), eda=E, bvp=B, acc=A,
                session=session, target=target, selfreport=sr, raw=r)


WESAD_SUBJECTS = [f"S{i}" for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17)]


# ----------------------------------------------------------------------------- unlabelled: PPG-DaLiA
def dalia_subject(path, step_s=10):
    with open(path, "rb") as fh:
        d = pickle.load(fh, encoding="latin1")
    w = d["signal"]["wrist"]
    eda, bvp, acc = np.ravel(w["EDA"]), np.ravel(w["BVP"]), np.asarray(w["ACC"])
    dur = min(len(eda) / 4, len(bvp) / 64, len(acc) / 32)
    t0 = np.arange(0, dur - WIN_S, step_s)
    ref = np.median(eda[: 4 * 600])
    E, B, A = to_tensors(eda, bvp, acc, t0, ref)
    return dict(rec=os.path.basename(path)[:-4], t0=t0, eda=E, bvp=B, acc=A)


# ----------------------------------------------------------------------------- unlabelled: BIG IDEAs
def _read_ts(path, cols, nrows):
    df = pd.read_csv(path, nrows=nrows)
    df.columns = [c.strip() for c in df.columns]
    t = pd.to_datetime(df["datetime"], format="ISO8601").values.astype("datetime64[ns]").astype(np.int64)
    return t, df[cols].values.astype(np.float32)


def bigideas_subject(folder, hours=48, step_s=30, max_windows=3000, seed=0):
    sid = os.path.basename(folder)
    te, eda = _read_ts(f"{folder}/EDA_{sid}.csv", ["eda"], int(4 * 3600 * hours))
    tb, bvp = _read_ts(f"{folder}/BVP_{sid}.csv", ["bvp"], int(64 * 3600 * hours))
    ta, acc = _read_ts(f"{folder}/ACC_{sid}.csv", ["acc_x", "acc_y", "acc_z"], int(32 * 3600 * hours))
    eda, bvp = eda[:, 0], bvp[:, 0]
    ns = 1_000_000_000
    starts = np.arange(te[0], te[-1] - WIN_S * ns, step_s * ns)
    keep_e, keep_b, keep_a = [], [], []
    for s in starts:   # contiguous 60 s in all three streams, worn (EDA > 0.03 uS, BVP not flat)
        ie, ib, ia = np.searchsorted(te, s), np.searchsorted(tb, s), np.searchsorted(ta, s)
        if ie + 240 > len(te) or ib + 3840 > len(tb) or ia + 1920 > len(ta):
            break
        if (te[ie + 239] - te[ie]) > 61 * ns or (tb[ib + 3839] - tb[ib]) > 61 * ns or (ta[ia + 1919] - ta[ia]) > 61 * ns:
            continue
        if np.median(eda[ie: ie + 240]) < 0.03 or bvp[ib: ib + 3840].std() < 1e-3:
            continue
        keep_e.append(ie), keep_b.append(ib), keep_a.append(ia)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(keep_e), min(max_windows, len(keep_e)), replace=False)) if keep_e else []
    ke, kb, ka = (np.array(keep_e)[idx], np.array(keep_b)[idx], np.array(keep_a)[idx]) if len(idx) else ([], [], [])
    ref = np.median(np.concatenate([eda[i: i + 240] for i in ke])) if len(ke) else 1.0
    # build tensors window by window (streams are not on one shared clock)
    Es, Bs, As = [], [], []
    for ie, ib, ia in zip(ke, kb, ka):
        e, b, a = to_tensors(eda[ie: ie + 240], bvp[ib: ib + 3840], acc[ia: ia + 1920], [0.0], ref)
        Es.append(e), Bs.append(b), As.append(a)
    t0 = (te[ke] - te[0]) / ns if len(ke) else np.zeros(0)
    cat = (lambda x, shape: np.concatenate(x) if x else np.zeros((0,) + shape, np.float16))
    return dict(rec=f"big{sid}", t0=t0, eda=cat(Es, (2, 240)), bvp=cat(Bs, (1, 1920)), acc=cat(As, (4, 1920)))
