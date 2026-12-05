"""E7 part 2: two more datasets for the benchmark (same models, windows and probe as bench.py).

Runs (IDs never reused):
  E7-R05  Stress-Predict (35 people, Empatica E4), within-dataset leave-one-subject-out: frozen embeddings + linear
          probe for stress (Stroop, interview, hyperventilation) vs. rest; plus a label-free personal-baseline score
  E7-R06  transfer: probe trained on all of WESAD, applied unchanged to Stress-Predict
  E7-R07  transfer to Wearable Exam Stress (10 students, 3 exams): share of exam minutes flagged as stress. The dataset
          has no stress labels and no rest periods, so only this flag rate can be reported.
HYPER-FT here is a single encoder fine-tuned on all 15 WESAD people (as E2-R04, one seed), then frozen.

Stress-Predict labels come from its Time_logs.xlsx (Irish local time = UTC for all sessions, Feb-Mar 2022):
stress = Stroop, Interview, Hyperventilation; rest = Baseline/Questionnaire, the three Relax periods and the final
Relax/Baseline. A window is kept only if it lies fully inside one interval. The log uses a 12-hour clock without
AM/PM (e.g. "01:23" = 13:23); hours below 8 are shifted by 12 h, which matches every recording's start time.
"""
import glob
import json
import os
import sys
import time
import traceback
import urllib.request
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors

import bench as B
from bench import D, R, Bank, log, mins, sh, probe

SP_REPO = f"{B.TMP}/stresspredict"
SP_PHASES = [("baseline", 6, 7, 0), ("stroop", 8, 9, 1), ("relax1", 10, 11, 0), ("interview", 12, 13, 1),
             ("relax2", 14, 15, 0), ("hyperventilation", 16, 17, 1), ("relax3", 18, 19, 0), ("relax_end", 22, 23, 0)]


def _read_session(folder):
    se, _, eda = B._e4(f"{folder}/EDA.csv")
    sb, _, bvp = B._e4(f"{folder}/BVP.csv")
    sa, _, acc = B._e4(f"{folder}/ACC.csv", 3)
    t_common = max(se, sb, sa)
    eda = eda[int((t_common - se).total_seconds() * 4):, 0]
    bvp = bvp[int((t_common - sb).total_seconds() * 64):, 0]
    acc = acc[int((t_common - sa).total_seconds() * 32):]
    dur = min(len(eda) / 4, len(bvp) / 64, len(acc) / 32)
    return t_common, eda, bvp, acc, dur


def load_stresspredict(bank):
    if not os.path.exists(SP_REPO):
        sh(f"git clone -q --depth 1 https://github.com/italha-d/Stress-Predict-Dataset {SP_REPO}")
    logs = pd.read_excel(f"{SP_REPO}/Processed_data/Time_logs.xlsx", header=None).iloc[2:]
    n_ok = 0
    for _, row in logs.iterrows():
        sid = str(row[0]).strip()
        folder = f"{SP_REPO}/Raw_data/{sid}"
        if not os.path.exists(f"{folder}/EDA.csv"):
            log("stress-predict: no raw data for", sid)
            continue
        day = pd.Timestamp(row[25]).date()
        def at(v):
            # Time_logs.xlsx uses a 12-hour clock without AM/PM; sessions ran 09:00-16:30, so hours < 8 are afternoon
            ts = pd.Timestamp(f"{day} {v}")
            return ts + pd.Timedelta(hours=12) if ts.hour < 8 else ts
        iv = []
        for name, a, b, lab in SP_PHASES:
            try:
                iv.append((name, at(row[a]), at(row[b]), lab))
            except Exception:
                pass
        t_common, eda, bvp, acc, dur = _read_session(folder)
        t0s, rows = [], []
        for t in np.arange(0, dur - 60, 30.0):
            ws = t_common + pd.Timedelta(seconds=float(t))
            we = ws + pd.Timedelta(seconds=60)
            hit = [(n, l) for n, s0, s1, l in iv if ws >= s0 and we <= s1]
            if len(hit) != 1 or np.median(eda[int(t * 4): int(t * 4) + 240]) <= 0.02:
                continue
            t0s.append(t)
            rows.append({"dataset": "SP", "person": sid, "phase": hit[0][0], "label": hit[0][1], "t0": float(t)})
        if not t0s:
            continue
        base = [r["t0"] for r in rows if r["phase"] == "baseline"]
        ref = float(np.median(np.concatenate([eda[int(t * 4): int(t * 4) + 240] for t in base]))) if base else float(np.median(eda[: 4 * 180]))
        bank.add(eda, bvp, acc, np.array(t0s), ref, rows)
        n_ok += 1
    log(f"stress-predict: {n_ok} people loaded")


def load_exam(bank):
    root = f"{B.TMP}/exam"
    if not os.path.exists(root):
        z = f"{B.TMP}/exam.zip"
        urllib.request.urlretrieve("https://physionet.org/content/wearable-exam-stress/get-zip/1.0.0/", z)
        zipfile.ZipFile(z).extractall(root)
        os.remove(z)
        for inner in glob.glob(f"{root}/**/*.zip", recursive=True):
            zipfile.ZipFile(inner).extractall(os.path.dirname(inner))
    n = 0
    for eda_path in sorted(glob.glob(f"{root}/**/EDA.csv", recursive=True)):
        folder = os.path.dirname(eda_path)
        exam, person = os.path.basename(folder), os.path.basename(os.path.dirname(folder))
        try:
            _, eda, bvp, acc, dur = _read_session(folder)
        except Exception as e:
            log("exam skip", folder, e)
            continue
        t0s = np.array([t for t in np.arange(0, dur - 60, 60.0) if np.median(eda[int(t * 4): int(t * 4) + 240]) > 0.02])
        if len(t0s) == 0:
            continue
        ref = float(np.median(eda[: 4 * 300]))    # no calm recording exists; first 5 min of the session
        bank.add(eda, bvp, acc, t0s, ref, [{"dataset": "EXAM", "person": person, "phase": exam, "label": -1, "t0": float(t)} for t in t0s])
        n += 1
    log(f"exam: {n} exam sessions loaded")


# ============================================================================ evaluation
def sp_lofo(Z, meta):
    """Stress-Predict leave-one-subject-out on frozen embeddings, plus the label-free personal-baseline score."""
    sp = (meta.dataset == "SP").values
    rows = []
    for person in sorted(meta[sp].person.unique()):
        te = sp & (meta.person == person).values
        tr = sp & ~te
        mte = meta[te]
        y = mte.label.values
        r = {"person": person}
        if len(set(y)) == 2:
            p = probe(Z[tr], meta.label.values[tr]).predict_proba(Z[te])
            m = R.cls_metrics(y, p, y == 0)
            r.update({"stress_auroc": m["auroc"], "stress_acc": m["acc"], "stress_f1": m["macro_f1"], "false_alarm_rate": m["false_alarm_rate"]})
            # label-free: memory = this person's baseline-phase windows; negatives = their relax windows
            mu, sd = np.nanmean(Z[tr], 0), np.nanstd(Z[tr], 0) + 1e-6
            Zp = np.nan_to_num((Z[te] - mu) / sd)
            mem = (mte.phase == "baseline").values
            neg = mte.phase.str.startswith("relax").values
            if mem.sum() >= 2 and neg.any() and (y == 1).any():
                nn = NearestNeighbors(n_neighbors=int(min(3, mem.sum()))).fit(Zp[mem])
                s = nn.kneighbors(Zp)[0].mean(1)
                r["labelfree_stress_vs_rest"] = R.auc(s[neg], s[y == 1])
        rows.append(r)
    return rows


def transfer_sp(p, meta):
    rows = []
    for person, g in meta.assign(p=p).groupby("person"):
        rest, st = g.p[g.label == 0], g.p[g.label == 1]
        rows.append({"person": person, "flag_rate_rest": float((rest >= 0.5).mean()) if len(rest) else np.nan,
                     "flag_rate_stress": float((st >= 0.5).mean()) if len(st) else np.nan,
                     "auroc_stress_vs_rest": R.auc(rest, st) if len(rest) and len(st) else np.nan})
    return rows


def transfer_exam(p, meta):
    return [{"person": person, "flag_rate_exam": float((g.p >= 0.5).mean()), "mean_p_stress": float(g.p.mean())}
            for person, g in meta.assign(p=p).groupby("person")]


def save(results, status, bank):
    spec = {"E7-R05": ("stresspredict_within", "person"), "E7-R06": ("stresspredict_transfer", "person"), "E7-R07": ("exam_transfer", "person")}
    for rid, rows in results.items():
        if not rows:
            continue
        slug, key = spec[rid]
        d = f"{B.OUT}/{rid}_{slug}"
        os.makedirs(d, exist_ok=True)
        per = pd.DataFrame(rows)
        per.to_csv(f"{d}/per_subject.csv", index=False)
        summ = {m: {c: {"mean": round(float(g[c].mean()), 4), "sd": round(float(g[c].std()), 4), "n": int(g[c].notna().sum())}
                    for c in per.columns if c not in ("model", key) and g[c].notna().any()} for m, g in per.groupby("model")}
        json.dump(summ, open(f"{d}/metrics.json", "w"), indent=1)
        cfg = {"run_id": rid, "experiment": "E7", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "window_s": 60, "step_s": {"E7-R05": 30, "E7-R06": 30, "E7-R07": 60}[rid],
               "probe": "standardise + logistic regression C=0.1 balanced", "hyper_ft": "one encoder fine-tuned on all 15 WESAD people, seed 0",
               "model_status": status, "n_windows": bank.meta.dataset.value_counts().to_dict()}
        open(f"{d}/config.yaml", "w").write("\n".join(f"{k}: {json.dumps(v)}" for k, v in cfg.items()) + "\n")
    open(f"{B.OUT}/E7_part2_log.txt", "w").write("\n".join(B.LOG))


LATE = (28, 30) if torch.cuda.is_available() else (70, 80)   # latest start (min) for the two heaviest models; CPU is slower


def main():
    log("device:", B.DEV)
    bank = Bank()
    subs = B.load_wesad(bank)
    load_stresspredict(bank)
    try:
        load_exam(bank)
    except Exception as e:                      # the exam check is optional; never lose the main benchmark over it
        log("exam dataset failed to load:", type(e).__name__, e)
    bank.finish()
    meta = bank.meta
    wes, spm, exm = [(meta.dataset == k).values for k in ("WESAD", "SP", "EXAM")]
    has_exam = exm.any()
    log(f"bank: WESAD {wes.sum()}, Stress-Predict {spm.sum()} (stress {int((meta.label[spm] == 1).sum())}), exam {exm.sum()}")
    pre_state = torch.load(glob.glob("/kaggle/input/**/E2_ssl_encoder_seed0.pt", recursive=True)[0], map_location=B.DEV, weights_only=True)
    models = [("handcrafted", B.emb_handcrafted, 0), ("hyper_ssl", B.emb_hyper_ssl, 0), ("hyper_ft", None, 0), ("mantis", B.emb_mantis, 0),
              ("papagei", B.emb_papagei, 0), ("pulseppg", B.emb_pulseppg, 0), ("moment", B.emb_moment, LATE[0]), ("normwear", B.emb_normwear, LATE[1])]
    results, status = {"E7-R05": [], "E7-R06": [], "E7-R07": []}, {}
    skip = sys.argv[sys.argv.index("--skip") + 1].split(",") if "--skip" in sys.argv else []
    for name, fn, latest in models:
        if name in skip:
            status[name] = "skipped: --skip"
            continue
        if latest and mins() > latest:
            status[name] = f"skipped: time budget ({mins():.0f} min)"
            log(name, status[name]); continue
        t = time.time()
        try:
            if name == "hyper_ft":
                enc, _ = R.finetune(R.stack(subs, D.WESAD_SUBJECTS), pre_state, seed=0, teacher=True)
                Z = R.embed(enc, bank.hyper_src())[0]
            else:
                Z = fn(bank)
            results["E7-R05"] += [{"model": name, **r} for r in sp_lofo(Z, meta)]
            clf = probe(Z[wes], (meta.label.values[wes] == 2).astype(int))
            results["E7-R06"] += [{"model": name, **r} for r in transfer_sp(clf.predict_proba(Z[spm])[:, 1], meta[spm].reset_index(drop=True))]
            if has_exam:
                results["E7-R07"] += [{"model": name, **r} for r in transfer_exam(clf.predict_proba(Z[exm])[:, 1], meta[exm].reset_index(drop=True))]
            status[name] = f"ok, dim {Z.shape[1]}, {(time.time() - t) / 60:.1f} min"
        except Exception as e:
            status[name] = f"failed: {type(e).__name__}: {e}"
            log(traceback.format_exc()[-1500:])
        log(name, status[name])
        save(results, status, bank)
    log("all done")


if __name__ == "__main__":
    main()
