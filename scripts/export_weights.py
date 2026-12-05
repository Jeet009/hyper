"""Export HYPER weights for the Hugging Face Hub.

  python scripts/export_weights.py --ssl E2_ssl_encoder_seed0.pt --ft hyper_ft_all_wesad_seed0.pt \
      --wesad-dir data/wesad_wrist --out hf_release

Writes hyper_ssl.safetensors, hyper_finetuned.safetensors, stress_head.safetensors and config.json.
The stress head is a standardised logistic regression (C=0.1, class-balanced, as in the benchmark) fitted on the
fine-tuned encoder's embeddings of all 15 WESAD people: stress (TSST) vs. baseline/amusement/meditation, 60 s windows
every 5 s. --wesad-dir holds S*.npz files with eda (4 Hz), bvp (64 Hz), acc (32 Hz, 1/64 g) and label (4 Hz),
as produced by research/src/prepare_wesad.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyper import Hyper, WristEncoder, windows  # noqa: E402


def label_windows(label4, step_s=5.0):
    cum = {k: np.r_[0, np.cumsum(label4 == k)] for k in (1, 2, 3, 4)}
    t0s, labs = [], []
    for t in np.arange(0, len(label4) / 4 - 60 + 1e-9, step_s):
        i0 = int(round(t * 4))
        for k in (1, 2, 3, 4):
            if cum[k][i0 + 240] - cum[k][i0] == 240:
                t0s.append(t), labs.append(k)
                break
    return np.array(t0s), np.array(labs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssl", required=True)
    ap.add_argument("--ft", required=True)
    ap.add_argument("--wesad-dir", required=True)
    ap.add_argument("--out", default="hf_release")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for src, name in ((a.ssl, "hyper_ssl"), (a.ft, "hyper_finetuned")):
        sd = torch.load(src, map_location="cpu", weights_only=True)
        WristEncoder().load_state_dict(sd)                       # fails loudly if the file is not a HYPER encoder
        save_file({k: v.contiguous() for k, v in sd.items()}, out / f"{name}.safetensors")

    m = Hyper.from_pretrained(local_dir=str(out), variant="finetuned", device="cpu")
    Z, Y = [], []
    for f in sorted(Path(a.wesad_dir).glob("S*.npz"), key=lambda p: int(p.stem[1:])):
        s = np.load(f)
        t0s, lab = label_windows(s["label"])
        base = lab == 1
        ref = np.median(s["eda"][int(t0s[base].min() * 4): int((t0s[base].max() + 60) * 4)])
        e, b, ac, _ = windows(s["eda"], s["bvp"], s["acc"], ref, t0s=t0s)
        Z.append(m.embed_windows(e, b, ac))
        Y.append((lab == 2).astype(int))
        print(f.stem, len(lab), "windows")
    Z, Y = np.concatenate(Z), np.concatenate(Y)
    sc = StandardScaler().fit(Z)
    clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(sc.transform(Z), Y)
    head = {"mean": torch.tensor(sc.mean_, dtype=torch.float32), "scale": torch.tensor(sc.scale_, dtype=torch.float32),
            "coef": torch.tensor(clf.coef_[0], dtype=torch.float32), "intercept": torch.tensor(clf.intercept_[0], dtype=torch.float32)}
    save_file(head, out / "stress_head.safetensors")
    auc = roc_auc_score(Y, clf.predict_proba(sc.transform(Z))[:, 1])
    cfg = {"model": "HYPER", "embedding_dim": 256, "parameters": sum(p.numel() for p in WristEncoder().parameters()),
           "window_s": 60, "inputs": {"eda": "4 Hz, microsiemens", "bvp": "64 Hz", "acc": "32 Hz, 3-axis, E4 units (1/64 g)"},
           "stress_head": {"trained_on": "WESAD, all 15 people, 60 s windows every 5 s", "n_windows": int(len(Y)),
                           "positive_class": "TSST stress", "training_auroc_in_sample": round(float(auc), 4)}}
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    print("stress head in-sample AUROC", round(auc, 4), "->", out)


if __name__ == "__main__":
    main()
