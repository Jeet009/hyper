"""Turn raw wrist signals into HYPER's input tensors (identical to the preprocessing used in training).

Expected raw signals (Empatica E4 conventions):
  eda  electrodermal activity in microsiemens at 4 Hz, shape [T_eda]
  bvp  blood-volume pulse at 64 Hz (any units; it is standardised per window), shape [T_bvp]
  acc  3-axis acceleration at 32 Hz in E4 raw units (1/64 g), shape [T_acc, 3]. If your device reports g,
       multiply by 64 first.
A window is 60 s. `eda_ref` is the person's calm EDA median (e.g. from a 5-10 min seated recording); it feeds the
person-relative EDA channel.
"""
import numpy as np
from scipy.signal import resample_poly

WIN_S = 60
EDA_HZ, BVP_HZ, ACC_HZ = 4, 64, 32


def windows(eda, bvp, acc, eda_ref, step_s=30.0, t0s=None):
    """Cut aligned signals into 60 s windows starting every `step_s` seconds (or at the given `t0s`).

    Returns (eda [N,2,240], bvp [N,1,1920], acc [N,4,1920], t0s) as float32 arrays.
    """
    eda, bvp, acc = np.asarray(eda, float), np.asarray(bvp, float), np.asarray(acc, float)
    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError("acc must have shape [T, 3]")
    dur = min(len(eda) / EDA_HZ, len(bvp) / BVP_HZ, len(acc) / ACC_HZ)
    if dur < WIN_S:
        raise ValueError(f"need at least {WIN_S} s of every signal, got {dur:.1f} s")
    if t0s is None:
        t0s = np.arange(0, dur - WIN_S + 1e-9, step_s)
    t0s = np.asarray(t0s, float)

    bvp32 = resample_poly(bvp, 1, 2)                                   # 64 Hz -> 32 Hz
    accg = acc.astype(np.float32) / 64.0
    acc4 = np.concatenate([accg, np.linalg.norm(accg, axis=1, keepdims=True)], 1).T
    ref = max(float(eda_ref), 0.05)
    n = len(t0s)
    E = np.zeros((n, 2, 240), np.float32)
    B = np.zeros((n, 1, 1920), np.float32)
    A = np.zeros((n, 4, 1920), np.float32)
    for i, t in enumerate(t0s):
        e = np.clip(eda[int(t * 4): int(t * 4) + 240].astype(np.float32), 0, None)
        E[i, 0] = np.log1p(e)                                         # absolute level
        E[i, 1] = np.clip(e / ref - 1.0, -1.0, 20.0)                  # level relative to this person's calm
        b = bvp32[int(t * 32): int(t * 32) + 1920]
        B[i, 0] = (b - b.mean()) / (b.std() + 1e-6)
        A[i] = acc4[:, int(t * 32): int(t * 32) + 1920]
    # training stored inputs as float16; round the same way so inference matches training exactly
    return E.astype(np.float16).astype(np.float32), B.astype(np.float16).astype(np.float32), \
        A.astype(np.float16).astype(np.float32), t0s
