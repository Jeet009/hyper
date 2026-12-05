"""E7: small-scale benchmark of HYPER against open foundation models (target < 45 GPU-minutes on Kaggle).

Runs (IDs never reused):
  E7-R01  WESAD, leave-one-subject-out, frozen embeddings + linear probe, plus label-free personal-baseline score
  E7-R02  transfer: probe trained on all 15 WESAD people, applied unchanged to the induced-stress + exercise dataset
  E7-R03 / E7-R04  same protocols as R01 / R02 for models added after v1 (Pulse-PPG, NormWear; v1 failed to load them)
Usage on Kaggle: bench.py [--models a,b] [--ids E7-R0x,E7-R0y]

Protocol (identical for every model):
  * 60 s windows every 30 s (WESAD: the E1/E2 evaluation windows). Probes train on the 30 s windows of the
    training people, so this is a lighter protocol than E2 (which trained on 5 s windows).
  * Probe = standardise + logistic regression, C = 0.1, class-balanced (as in E1/E2).
  * HYPER-FT is fine-tuned per fold (one seed, feature teacher on), exactly as E2-R04, then frozen for the probe.
Models: hand-crafted features, HYPER (SSL frozen), HYPER-FT, PaPaGei-S, Pulse-PPG, Mantis-8M, MOMENT-1-large, NormWear.
A model that fails to load is skipped and logged; heavy models are skipped if the time budget runs out.
"""
import glob
import json
import os
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from datetime import datetime, timezone

T_START = time.time()
BUDGET_MIN = 40
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.signal import cheby2, resample, resample_poly, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data as D
import run as R
from encoder import WristEncoder
from features import BVP_COLS, EDA_COLS, window_features

OUT = "/kaggle/working"
TMP = "/kaggle/tmp" if D.KAGGLE else os.path.join(os.environ.get("TMPDIR", "/tmp"), "hyper_bench")   # weights and repos stay out of the output
os.makedirs(TMP, exist_ok=True)
DEV = R.DEV
FEAT_COLS = EDA_COLS + BVP_COLS
LOG = []


def mins():
    return (time.time() - T_START) / 60


def log(*a):
    m = f"[{mins():5.1f} min] " + " ".join(str(x) for x in a)
    print(m, flush=True)
    LOG.append(m)


def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode:
        log("cmd failed:", cmd, (r.stdout + r.stderr)[-600:])
    return r.returncode == 0


# ============================================================================ window bank
class Bank:
    """Raw 60 s windows plus metadata. eda [N,240] uS @4 Hz, bvp [N,3840] @64 Hz, acc [N,1920,3] raw 1/64 g @32 Hz."""

    def __init__(self):
        self.eda, self.bvp, self.acc, self.feat, self.meta = [], [], [], [], []
        self.h_eda, self.h_bvp, self.h_acc = [], [], []

    def add(self, eda, bvp, acc, t0s, ref, meta_rows):
        n = len(t0s)
        if n == 0:
            return
        E = np.stack([eda[int(t * 4): int(t * 4) + 240] for t in t0s]).astype(np.float32)
        B = np.stack([bvp[int(t * 64): int(t * 64) + 3840] for t in t0s]).astype(np.float32)
        A = np.stack([acc[int(t * 32): int(t * 32) + 1920] for t in t0s]).astype(np.float32)
        he, hb, ha = D.to_tensors(eda, bvp, acc, t0s, ref)
        f = window_features({"eda": eda, "bvp": bvp, "acc": acc}, starts=list(t0s)).set_index("t0")
        self.eda.append(E), self.bvp.append(B), self.acc.append(A)
        self.h_eda.append(he), self.h_bvp.append(hb), self.h_acc.append(ha)
        self.feat.append(f.reindex(list(t0s))[FEAT_COLS].values.astype(np.float32))
        self.meta.append(pd.DataFrame(meta_rows))

    def finish(self):
        for k in ("eda", "bvp", "acc", "feat", "h_eda", "h_bvp", "h_acc"):
            setattr(self, k, np.concatenate(getattr(self, k)))
        self.meta = pd.concat(self.meta, ignore_index=True)
        return self

    def hyper_src(self, idx=None):
        idx = np.arange(len(self.meta)) if idx is None else idx
        return {"eda": self.h_eda[idx], "bvp": self.h_bvp[idx], "acc": self.h_acc[idx]}


def load_wesad(bank):
    subs = {}
    for sid in D.WESAD_SUBJECTS:
        s = D.wesad_subject(sid, step_s=5)          # 5 s windows: HYPER fine-tuning (as E2)
        raw = s.pop("raw")
        s["feat"] = window_features(raw, starts=list(s["t0"])).set_index("t0").reindex(list(s["t0"]))[FEAT_COLS].values.astype(np.float32)
        subs[sid] = s
        base = s["label"] == 1
        ref = np.median(raw["eda"][int(s["t0"][base].min() * 4): int((s["t0"][base].max() + 60) * 4)])
        ev = s["is_eval"]
        t0s = s["t0"][ev]
        bank.add(raw["eda"], raw["bvp"], raw["acc"], t0s, ref,
                 [{"dataset": "WESAD", "person": sid, "phase": "", "label": int(l), "t0": float(t)} for t, l in zip(t0s, s["label"][ev])])
        log(f"WESAD {sid}: {len(t0s)} bench windows")
    return subs


def _e4(path, ncol=1):
    with open(path, encoding="latin-1") as fh:
        head = [fh.readline(), fh.readline()]
    first = head[0].split(",")[0].strip()
    try:
        start = pd.Timestamp(float(first), unit="s")     # Empatica export: unix seconds (UTC)
    except ValueError:
        start = pd.Timestamp(first)                       # some releases convert it to a UTC date string
    fs = float(head[1].split(",")[0])
    x = np.loadtxt(path, delimiter=",", skiprows=2, ndmin=2, encoding="latin-1")[:, :ncol]
    return start, fs, x


def _tags(path):
    try:
        with open(path, encoding="latin-1") as fh:
            return [pd.Timestamp(l.strip().split(",")[0]) for l in fh if l.strip()]
    except FileNotFoundError:
        return []


def load_exercise(bank):
    root = glob.glob("/kaggle/input/**/Wearable_Dataset", recursive=True)[0]
    sessions = []
    for kind in ("STRESS", "AEROBIC", "ANAEROBIC"):
        for folder in sorted(glob.glob(f"{root}/{kind}/*")):
            try:
                se, _, eda = _e4(f"{folder}/EDA.csv")
                sb, _, bvp = _e4(f"{folder}/BVP.csv")
                sa, _, acc = _e4(f"{folder}/ACC.csv", 3)
            except Exception as e:
                log("skip", folder, e)
                continue
            t_common = max(se, sb, sa)
            eda = eda[int((t_common - se).total_seconds() * 4):, 0]
            bvp = bvp[int((t_common - sb).total_seconds() * 64):, 0]
            acc = acc[int((t_common - sa).total_seconds() * 32):]
            dur = min(len(eda) / 4, len(bvp) / 64, len(acc) / 32)
            tags = [(t - t_common).total_seconds() for t in _tags(f"{folder}/tags.csv")]
            person = os.path.basename(folder).split("_")[0]
            sessions.append(dict(kind=kind, person=person, folder=os.path.basename(folder), eda=eda, bvp=bvp, acc=acc, dur=dur, tags=tags))
    # person's calm reference: median EDA before the first tag of their stress session
    refs = {}
    for s in sessions:
        if s["kind"] == "STRESS" and s["tags"] and s["tags"][0] > 60:
            refs[s["person"]] = float(np.median(s["eda"][: int(s["tags"][0] * 4)]))
    for s in sessions:
        t0s = np.arange(0, s["dur"] - 60, 30.0)
        tags = s["tags"]
        phases = []
        for t in t0s:
            if s["kind"] == "STRESS":
                if tags and t + 60 <= tags[0]:
                    phases.append("rest_pre")
                elif tags and t >= tags[0] and t + 60 <= tags[-1]:
                    phases.append("stress_protocol")
                else:
                    phases.append(None)
            else:
                ok = (not tags) or (t >= tags[0] and t + 60 <= tags[-1])
                phases.append(("aerobic" if s["kind"] == "AEROBIC" else "anaerobic") if ok else None)
        keep = [i for i, p in enumerate(phases) if p is not None and np.median(s["eda"][int(t0s[i] * 4): int(t0s[i] * 4) + 240]) > 0.02]
        t0k = t0s[keep]
        ref = refs.get(s["person"], float(np.median(s["eda"][: 4 * 180])) if len(s["eda"]) else 1.0)
        bank.add(s["eda"], s["bvp"], s["acc"], t0k, ref,
                 [{"dataset": "EXERCISE", "person": s["person"], "phase": phases[i], "label": -1, "t0": float(t0s[i])} for i in keep])
    log(f"exercise: {len(sessions)} sessions; people with calm reference: {len(refs)}")


# ============================================================================ embedding functions (all frozen)
def resample_to(x, n):
    return F.interpolate(torch.tensor(x, dtype=torch.float32)[:, None, :], size=n, mode="linear", align_corners=False)[:, 0].numpy()


def zscore(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-6)


@torch.no_grad()
def batched(fn, X, bs=128):
    return np.concatenate([fn(X[i:i + bs]) for i in range(0, len(X), bs)])


def emb_handcrafted(bank):
    return bank.feat


def emb_hyper_ssl(bank):
    enc = WristEncoder().to(DEV)
    enc.load_state_dict(torch.load(glob.glob("/kaggle/input/**/E2_ssl_encoder_seed0.pt", recursive=True)[0], map_location=DEV, weights_only=True))
    return R.embed(enc, bank.hyper_src())[0]


def emb_papagei(bank):
    if not os.path.exists(f"{TMP}/papagei"):
        sh(f"git clone -q --depth 1 https://github.com/Nokia-Bell-Labs/papagei-foundation-model {TMP}/papagei")
    w = f"{TMP}/papagei_s.pt"
    if not os.path.exists(w):
        urllib.request.urlretrieve("https://zenodo.org/api/records/13983110/files/papagei_s.pt/content", w)
    sys.path.insert(0, f"{TMP}/papagei")
    from models.resnet import ResNet1DMoE
    m = ResNet1DMoE(in_channels=1, base_filters=32, kernel_size=3, stride=2, groups=1, n_block=18, n_classes=512, n_experts=3)
    sd = torch.load(w, map_location="cpu", weights_only=True)
    m.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()})
    m = m.to(DEV).eval()
    sos = cheby2(4, 20, [0.5, 12], btype="band", fs=64, output="sos")
    x = resample_poly(sosfiltfilt(sos, bank.bvp.astype(np.float64), axis=1), 125, 64, axis=1)[:, :7500]
    segs = zscore(x.reshape(-1, 6, 1250)).astype(np.float32)
    f = lambda b: m(torch.tensor(b.reshape(-1, 1, 1250), device=DEV))[0].float().cpu().numpy().reshape(-1, 6, 512).mean(1)
    return batched(f, segs, 64)


def emb_pulseppg(bank):
    d = f"{TMP}/pulseppg"
    if not os.path.exists(d):
        sh(f"git clone -q --depth 1 https://github.com/maxxu05/pulseppg {d}")
    z = f"{TMP}/pulseppg_w.zip"
    if not os.path.exists(f"{TMP}/pulseppg_w"):
        urllib.request.urlretrieve("https://zenodo.org/records/17345536/files/pulseppg_model_weights.zip?download=1", z)
        zipfile.ZipFile(z).extractall(f"{TMP}/pulseppg_w")
        os.remove(z)
    # the release holds two checkpoints: out/motifdist (the teacher) and out/pulseppg (the model); use the latter
    cks = [p for p in glob.glob(f"{TMP}/pulseppg_w/**/out/pulseppg/checkpoint_best.pkl", recursive=True)]
    log("pulse-ppg checkpoints:", cks[:4])
    sys.path.insert(0, d)
    from pulseppg.nets.ResNet1D.ResNet1D_Net import Net
    net = Net(in_channels=1, base_filters=128, kernel_size=11, stride=2, groups=1, n_block=12, finalpool="max")
    try:
        st = torch.load(cks[0], map_location="cpu", weights_only=True)
    except Exception:
        st = torch.load(cks[0], map_location="cpu", weights_only=False)   # official Zenodo release, run inside the sandbox
    sd = st["net"] if "net" in st else st
    res = net.load_state_dict({k.split("net.", 1)[-1] if k.startswith("net.") else k: v for k, v in sd.items()}, strict=False)
    log("pulse-ppg load: missing", len(res.missing_keys), "unexpected", len(res.unexpected_keys))
    if len(res.missing_keys) > 5:
        raise RuntimeError("Pulse-PPG weights did not match the network")
    net = net.to(DEV).eval()
    x = zscore(resample_to(bank.bvp, 3000)).astype(np.float32)          # 64 Hz -> 50 Hz
    return batched(lambda b: net(torch.tensor(b[:, None, :], device=DEV)).float().cpu().numpy(), x, 64)


def emb_mantis(bank):
    sh(f"{sys.executable} -m pip install -q mantis-tsfm")
    from mantis.architecture import MantisV1
    from mantis.trainer import MantisTrainer
    net = MantisV1(device=DEV).from_pretrained("paris-noah/Mantis-8M")
    model = MantisTrainer(device=DEV, network=net)
    accm = np.linalg.norm(bank.acc, axis=2) / 64.0
    X = np.stack([resample_to(bank.eda, 512), resample_to(bank.bvp, 512), resample_to(accm, 512)], 1).astype(np.float32)
    return np.asarray(model.transform(X))


def emb_moment(bank):
    sh(f"{sys.executable} -m pip install -q --no-deps momentfm==0.1.4")
    from momentfm import MOMENTPipeline
    m = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-large", model_kwargs={"task_name": "embedding"})
    m.init()
    m = m.to(DEV).eval()
    x = np.zeros((len(bank.eda), 512), np.float32); x[:, -240:] = bank.eda
    mask = np.zeros_like(x); mask[:, -240:] = 1
    def f(i):
        xb, mb = torch.tensor(x[i:i + 64, None, :], device=DEV), torch.tensor(mask[i:i + 64], device=DEV)
        return m(x_enc=xb, input_mask=mb).embeddings.float().cpu().numpy()
    with torch.no_grad():
        Z = np.concatenate([f(i) for i in range(0, len(x), 64)])
    return np.hstack([Z, np.stack([bank.eda.mean(1), bank.eda.std(1)], 1)])    # + EDA level, as in E1


def emb_normwear(bank):
    """transformers' meta-device initialisation breaks NormWear's constructor (it runs a forward pass), so the
    network is built from the released code and the released weights are loaded directly."""
    torch.uint64, torch.uint32, torch.uint16 = torch.int64, torch.int32, torch.int16
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    import shutil
    src = snapshot_download("mosaic-laboratory/normwear", allow_patterns=["*.py", "config.json", "model.safetensors"], cache_dir=f"{TMP}/hf")
    pkg = f"{TMP}/nwpkg/normwear_pkg"
    if not os.path.exists(pkg):
        shutil.copytree(src, pkg, ignore=shutil.ignore_patterns("model.safetensors"))
        open(f"{pkg}/__init__.py", "w").write("")
    sys.path.insert(0, f"{TMP}/nwpkg")
    from normwear_pkg.normwear import NormWear
    cfg = json.load(open(f"{src}/config.json"))
    keys = ["img_size", "patch_size", "in_chans", "target_len", "nvar", "embed_dim", "decoder_embed_dim", "depth", "num_heads",
            "decoder_depth", "mlp_ratio", "fuse_freq", "is_pretrain", "mask_t_prob", "mask_f_prob", "mask_prob", "mask_scheme",
            "use_cwt", "attn_score", "comb_freq", "no_fusion", "mean_fuse", "include_msitf", "query_size"]
    m = NormWear(norm_layer=torch.nn.LayerNorm, **{k: (tuple(cfg[k]) if isinstance(cfg[k], list) else cfg[k]) for k in keys if k in cfg})
    sd = load_file(f"{src}/model.safetensors")
    res = m.load_state_dict({(k[len("normwear."):] if k.startswith("normwear.") else k): v for k, v in sd.items()}, strict=False)
    log("normwear load: missing", len(res.missing_keys), "unexpected", len(res.unexpected_keys), res.missing_keys[:3])
    if len(res.missing_keys) > 5:
        raise RuntimeError("NormWear weights did not match the network")
    m = m.to(DEV).eval()
    accm = np.linalg.norm(bank.acc, axis=2) / 64.0
    sig = np.stack([resample_to(bank.eda, 3840), bank.bvp, resample_to(accm, 3840)], 1)   # 3 x 64 Hz
    # compute budget: one 4 s chunk (the middle of the minute) per window; [CLS] token per channel, concatenated
    c = zscore(sig[:, :, 1792:2048]).astype(np.float32)
    def f(b):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            return m(torch.tensor(b, device=DEV), return_spec=False, return_enc_out=True)["enc_out"][:, :, 0, :].float().cpu().numpy()
    return batched(f, c, 64).reshape(len(sig), -1)


# ============================================================================ evaluation
def probe(Ztr, ytr):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")).fit(Ztr, ytr)


def wesad_fold_metrics(Ztr, mtr, Zte, mte):
    out = {}
    ytr, yte = (mtr.label.values == 2).astype(int), (mte.label.values == 2).astype(int)
    p = probe(Ztr, ytr).predict_proba(Zte)
    m = R.cls_metrics(yte, p, mte.label.values == 1)
    out.update({"stress_auroc": m["auroc"], "stress_acc": m["acc"], "stress_f1": m["macro_f1"], "false_alarm_rate": m["false_alarm_rate"]})
    k3tr, k3te = mtr.label.isin([1, 2, 3]).values, mte.label.isin([1, 2, 3]).values
    p3 = probe(Ztr[k3tr], mtr.label.values[k3tr] - 1).predict_proba(Zte[k3te])
    y3 = mte.label.values[k3te] - 1
    out.update({"three_class_acc": float((p3.argmax(1) == y3).mean()), "three_class_f1": float(f1_score(y3, p3.argmax(1), average="macro"))})
    test = {"t0": mte.t0.values, "label": mte.label.values, "is_eval": np.ones(len(mte), bool)}
    med = np.nan_to_num(np.nanmedian(Ztr, 0))
    fill = lambda Z: np.where(np.isnan(Z), med, Z)
    _, knn = R.knn_memory(fill(Ztr), test, fill(Zte))
    out["labelfree_stress_vs_baseline"] = knn["knn_auroc_stress_vs_baseline"]
    return out


def transfer_metrics(p_ex, mex):
    """p_ex: P(stress) from a probe trained on all of WESAD. Per person, then averaged."""
    rows = []
    for person, g in mex.assign(p=p_ex).groupby("person"):
        r = {"person": person}
        for ph in ("rest_pre", "stress_protocol", "aerobic", "anaerobic"):
            v = g.p[g.phase == ph]
            r[f"flag_rate_{ph}"] = float((v >= 0.5).mean()) if len(v) else np.nan
        rest, st = g.p[g.phase == "rest_pre"], g.p[g.phase == "stress_protocol"]
        ex = g.p[g.phase.isin(["aerobic", "anaerobic"])]
        r["auroc_stress_vs_rest"] = R.auc(rest, st) if len(rest) and len(st) else np.nan
        r["auroc_stress_vs_exercise"] = R.auc(ex, st) if len(ex) and len(st) else np.nan
        rows.append(r)
    return rows


# ============================================================================ main
def main():
    os.makedirs(OUT, exist_ok=True)
    bank = Bank()
    subs = load_wesad(bank)
    load_exercise(bank)
    bank.finish()
    meta = bank.meta
    wes, exm = (meta.dataset == "WESAD").values, (meta.dataset == "EXERCISE").values
    log(f"bank: {wes.sum()} WESAD + {exm.sum()} exercise windows; phases {meta[exm].phase.value_counts().to_dict()}")

    sids = D.WESAD_SUBJECTS
    pre_state = torch.load(glob.glob("/kaggle/input/**/E2_ssl_encoder_seed0.pt", recursive=True)[0], map_location=DEV, weights_only=True)
    models = [("handcrafted", emb_handcrafted, 0), ("hyper_ssl", emb_hyper_ssl, 0), ("papagei", emb_papagei, 0),
              ("pulseppg", emb_pulseppg, 0), ("mantis", emb_mantis, 0), ("hyper_ft", None, 0),
              ("moment", emb_moment, 30), ("normwear", emb_normwear, 30)]
    r01, r02, status = [], [], {}
    only = sys.argv[sys.argv.index("--models") + 1].split(",") if "--models" in sys.argv else None
    for name, fn, latest_start in models:
        if only and name not in only:
            continue
        if latest_start and mins() > latest_start:
            status[name] = f"skipped: time budget ({mins():.0f} min elapsed)"
            log(name, status[name]); continue
        t = time.time()
        try:
            if name == "hyper_ft":
                for sid in sids:
                    tr = [s for s in sids if s != sid]
                    enc, _ = R.finetune(R.stack(subs, tr), pre_state, seed=0, teacher=True)
                    itr = np.where(wes & meta.person.isin(tr).values)[0]
                    ite = np.where(wes & (meta.person == sid).values)[0]
                    Ztr, Zte = R.embed(enc, bank.hyper_src(itr))[0], R.embed(enc, bank.hyper_src(ite))[0]
                    r01.append({"model": name, "subject": sid, **wesad_fold_metrics(Ztr, meta.iloc[itr], Zte, meta.iloc[ite])})
                enc, _ = R.finetune(R.stack(subs, sids), pre_state, seed=0, teacher=True)
                Z = R.embed(enc, bank.hyper_src())[0]
            else:
                Z = fn(bank)
                for sid in sids:
                    itr = np.where(wes & (meta.person != sid).values)[0]
                    ite = np.where(wes & (meta.person == sid).values)[0]
                    r01.append({"model": name, "subject": sid, **wesad_fold_metrics(Z[itr], meta.iloc[itr], Z[ite], meta.iloc[ite])})
            clf = probe(Z[wes], (meta.label.values[wes] == 2).astype(int))
            p_ex = clf.predict_proba(Z[exm])[:, 1]
            r02 += [{"model": name, **r} for r in transfer_metrics(p_ex, meta[exm].reset_index(drop=True))]
            status[name] = f"ok, dim {Z.shape[1]}, {(time.time() - t) / 60:.1f} min"
        except Exception as e:
            status[name] = f"failed: {type(e).__name__}: {e}"
            log(traceback.format_exc()[-1500:])
        log(name, status[name])
        save(r01, r02, status, bank)
    log("all done")


def save(r01, r02, status, bank):
    ids = sys.argv[sys.argv.index("--ids") + 1].split(",") if "--ids" in sys.argv else ["E7-R01", "E7-R02"]
    for rid, slug, rows, key in ((ids[0], "wesad_benchmark", r01, "subject"), (ids[1], "exercise_transfer", r02, "person")):
        if not rows:
            continue
        d = f"{OUT}/{rid}_{slug}"
        os.makedirs(d, exist_ok=True)
        per = pd.DataFrame(rows)
        per.to_csv(f"{d}/per_subject.csv", index=False)
        summ = {m: {c: {"mean": round(float(g[c].mean()), 4), "sd": round(float(g[c].std()), 4), "n": int(g[c].notna().sum())}
                    for c in per.columns if c not in ("model", key) and g[c].notna().any()} for m, g in per.groupby("model")}
        json.dump(summ, open(f"{d}/metrics.json", "w"), indent=1)
        cfg = {"run_id": rid, "experiment": "E7", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "window_s": 60, "step_s": 30, "probe": "standardise + logistic regression C=0.1 balanced", "model_status": status,
               "n_windows": bank.meta.dataset.value_counts().to_dict(), "device": DEV}
        open(f"{d}/config.yaml", "w").write("\n".join(f"{k}: {json.dumps(v)}" for k, v in cfg.items()) + "\n")
    open(f"{OUT}/E7_log.txt", "w").write("\n".join(LOG))


if __name__ == "__main__":
    main()
