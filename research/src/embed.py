"""Frozen pretrained embeddings for E1 windows (60 s), run with the project venv (.venv/bin/python).

Windows: every labelled window whose start is a multiple of 5 s (includes all 30 s eval windows).
  BVP -> PaPaGei-S (Nokia Bell Labs, Zenodo 13983110): Chebyshev-II band-pass 0.5-12 Hz on the whole
         recording, resample 64 -> 125 Hz, cut the window into 6 x 10 s segments, z-score each segment,
         embed (512-d), average the 6 segments.
  EDA -> MOMENT-1-large (AutonLab), embedding mode: 240 samples (60 s at 4 Hz) left-padded to 512 with
         input_mask = 0 on the padding. MOMENT instance-normalises its input (RevIN), which removes the
         EDA level, so the window's raw EDA mean and SD are stored alongside (eda_level).

Usage: .venv/bin/python src/embed.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import cheby2, resample_poly, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "papagei"))
from models.resnet import ResNet1DMoE  # noqa: E402

RAW, FEAT, OUT = ROOT / "data" / "wesad_wrist", ROOT / "data" / "features", ROOT / "data" / "embeddings"
PAPAGEI_W = ROOT / "third_party" / "weights" / "papagei_s.pt"
MOMENT_ID = "AutonLab/MOMENT-1-large"
STEP_S, WIN_S = 5, 60
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def load_papagei():
    m = ResNet1DMoE(in_channels=1, base_filters=32, kernel_size=3, stride=2, groups=1, n_block=18,
                    n_classes=512, n_experts=3)
    sd = torch.load(PAPAGEI_W, map_location="cpu", weights_only=True)
    m.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()})
    return m.to(DEV).eval()


def load_moment():
    from momentfm import MOMENTPipeline
    m = MOMENTPipeline.from_pretrained(MOMENT_ID, model_kwargs={"task_name": "embedding"})
    m.init()
    return m.to(DEV).eval()


@torch.inference_mode()
def bvp_embed(model, bvp, t0s):
    sos = cheby2(4, 20, [0.5, 12], btype="band", fs=64, output="sos")
    x = resample_poly(sosfiltfilt(sos, bvp.astype(np.float64)), 125, 64)
    segs = np.stack([x[int(t * 125): int(t * 125) + WIN_S * 125].reshape(6, 1250) for t in t0s])  # [n, 6, 1250]
    segs = (segs - segs.mean(-1, keepdims=True)) / (segs.std(-1, keepdims=True) + 1e-8)
    out = []
    for i in range(0, len(segs), 64):
        b = torch.tensor(segs[i:i + 64].reshape(-1, 1, 1250), dtype=torch.float32, device=DEV)
        e = model(b)[0].float().cpu().numpy().reshape(-1, 6, 512).mean(1)
        out.append(e)
    return np.concatenate(out)


@torch.inference_mode()
def eda_embed(model, eda, t0s):
    w = np.stack([eda[int(t * 4): int(t * 4) + WIN_S * 4] for t in t0s]).astype(np.float32)  # [n, 240]
    level = np.stack([w.mean(1), w.std(1)], 1)
    x = np.zeros((len(w), 512), np.float32)
    x[:, -240:] = w
    mask = np.zeros((len(w), 512), np.float32)
    mask[:, -240:] = 1
    out = []
    for i in range(0, len(x), 32):
        xb = torch.tensor(x[i:i + 32, None, :], device=DEV)
        mb = torch.tensor(mask[i:i + 32], device=DEV)
        out.append(model(x_enc=xb, input_mask=mb).embeddings.float().cpu().numpy())
    return np.concatenate(out), level


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pap, mom = load_papagei(), load_moment()
    for f in sorted(FEAT.glob("S*.pkl"), key=lambda p: int(p.stem[1:])):
        dest = OUT / f"{f.stem}.npz"
        if dest.exists():
            continue
        df = pd.read_pickle(f)
        df = df[np.isclose(np.mod(df.t0, STEP_S), 0)].reset_index(drop=True)
        s = np.load(RAW / f"{f.stem}.npz")
        eb = bvp_embed(pap, s["bvp"], df.t0.values)
        ee, lvl = eda_embed(mom, s["eda"], df.t0.values)
        np.savez_compressed(dest, t0=df.t0.values, label=df.label.values, is_eval=df.is_eval.values,
                            bvp_papagei=eb.astype(np.float32), eda_moment=ee.astype(np.float32),
                            eda_level=lvl.astype(np.float32))
        print(f"{f.stem}: {len(df)} windows, papagei {eb.shape}, moment {ee.shape}", flush=True)


if __name__ == "__main__":
    main()
