"""Run HYPER on an Empatica E4 export folder (EDA.csv, BVP.csv, ACC.csv).

  python examples/e4_folder_inference.py path/to/E4_folder [--calm-minutes 5] [--repo HF_USERNAME/hyper | --local-dir weights/]

E4 CSVs: first row = session start (unix seconds or a UTC date), second row = sample rate, then samples.
The first --calm-minutes of the recording are used as the person's calm EDA reference.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyper import Hyper  # noqa: E402


def read_e4(path, ncol=1):
    with open(path, encoding="latin-1") as fh:
        first, rate = fh.readline().split(",")[0].strip(), float(fh.readline().split(",")[0])
    try:
        start = pd.Timestamp(float(first), unit="s")
    except ValueError:
        start = pd.Timestamp(first)
    return start, rate, np.loadtxt(path, delimiter=",", skiprows=2, ndmin=2)[:, :ncol]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--calm-minutes", type=float, default=5)
    ap.add_argument("--repo", default=None, help="Hugging Face repo id (default: the published HYPER repo)")
    ap.add_argument("--local-dir", default=None, help="folder with already-downloaded weights instead of the Hub")
    a = ap.parse_args()
    f = Path(a.folder)
    se, _, eda = read_e4(f / "EDA.csv")
    sb, _, bvp = read_e4(f / "BVP.csv")
    sa, _, acc = read_e4(f / "ACC.csv", 3)
    t = max(se, sb, sa)                                   # align the three streams on a common start
    eda = eda[int((t - se).total_seconds() * 4):, 0]
    bvp = bvp[int((t - sb).total_seconds() * 64):, 0]
    acc = acc[int((t - sa).total_seconds() * 32):]
    ref = float(np.median(eda[: int(a.calm_minutes * 60 * 4)]))
    if a.local_dir:
        model = Hyper.from_pretrained(local_dir=a.local_dir)
    else:
        model = Hyper.from_pretrained(a.repo) if a.repo else Hyper.from_pretrained()
    p = model.stress_probability(eda, bvp, acc, eda_ref=ref, step_s=30)
    out = pd.DataFrame({"window_start": [t + pd.Timedelta(seconds=float(s)) for s in model.last_t0s], "p_stress": p.round(3)})
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
