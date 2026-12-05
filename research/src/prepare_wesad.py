"""Extract WESAD wrist (Empatica E4) signals + labels into compact per-subject .npz files.

Reads each S*/S*.pkl straight out of WESAD.zip (no full extraction), keeps only:
  EDA 4 Hz, BVP 64 Hz, ACC 32 Hz (x, y, z), label resampled to 4 Hz.
WESAD labels: 0 transient, 1 baseline, 2 stress (TSST), 3 amusement, 4 meditation, 5-7 ignore.

Usage: python src/prepare_wesad.py data/raw/WESAD.zip data/wesad_wrist
"""
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

LABEL_HZ = 700
OUT_LABEL_HZ = 4


def main(zip_path: str, out_dir: str):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        pkls = sorted(n for n in zf.namelist() if n.endswith(".pkl"))
        print(f"{len(pkls)} subject files in archive")
        for name in pkls:
            sid = Path(name).stem
            dest = out / f"{sid}.npz"
            if dest.exists():
                print(f"{sid}: exists, skipping")
                continue
            with zf.open(name) as fh:
                d = pickle.load(fh, encoding="latin1")
            w = d["signal"]["wrist"]
            label = np.asarray(d["label"]).astype(np.int8)
            # 700 Hz -> 4 Hz: every 175th sample (labels are piecewise constant over minutes)
            label4 = label[:: LABEL_HZ // OUT_LABEL_HZ]
            eda = np.asarray(w["EDA"], dtype=np.float32).ravel()
            bvp = np.asarray(w["BVP"], dtype=np.float32).ravel()
            acc = np.asarray(w["ACC"], dtype=np.float32)
            n = min(len(label4), len(eda))
            label4, eda = label4[:n], eda[:n]
            dur = n / 4
            bvp = bvp[: int(dur * 64)]
            acc = acc[: int(dur * 32)]
            np.savez_compressed(dest, eda=eda, bvp=bvp, acc=acc, label=label4)
            counts = {k: int((label4 == k).sum() / 4 / 60 * 10) / 10 for k in (1, 2, 3, 4)}
            print(f"{sid}: {dur/60:.1f} min total; minutes per label {counts}")
            del d


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
