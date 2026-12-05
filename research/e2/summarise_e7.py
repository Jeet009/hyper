"""Summarise all E7 benchmark runs (R01-R07) into one set of tables, with paired tests of HYPER-FT vs. each model.

Usage: python e2/summarise_e7.py   (reads experiments/E7_benchmark/runs)
"""
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

RUNS = Path(__file__).resolve().parents[1] / "experiments" / "E7_benchmark" / "runs"
NAME = {"hyper_ft": "HYPER (fine-tuned)", "hyper_ssl": "HYPER (frozen SSL)", "mantis": "Mantis-8M", "handcrafted": "Hand-crafted",
        "papagei": "PaPaGei-S", "moment": "MOMENT-large", "pulseppg": "Pulse-PPG", "normwear": "NormWear"}


def load(*rids):
    parts = [pd.read_csv(p) for rid in rids for p in RUNS.glob(f"{rid}_*/per_subject.csv")]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def table(df, cols, sort):
    g = df.groupby("model")[cols].mean().sort_values(sort, ascending=False)
    return g.rename(index=NAME).round(3)


def paired(df, metric, key, ref="hyper_ft"):
    out = {}
    a = df[df.model == ref].set_index(key)[metric]
    for m in df.model.unique():
        if m == ref:
            continue
        d = (a - df[df.model == m].set_index(key)[metric].reindex(a.index)).dropna()
        if len(d) > 5 and (d != 0).any():
            out[NAME.get(m, m)] = f"{d.mean():+.3f} (p={wilcoxon(d).pvalue:.3g}, n={len(d)})"
    return out


if __name__ == "__main__":
    w = load("E7-R01", "E7-R03")
    print("== WESAD, leave-one-subject-out\n", table(w, ["stress_auroc", "stress_acc", "false_alarm_rate", "three_class_f1",
                                                          "labelfree_stress_vs_baseline"], "stress_auroc").to_string())
    sp = load("E7-R05")
    if len(sp):
        print("\n== Stress-Predict, leave-one-subject-out\n", table(sp, ["stress_auroc", "stress_acc", "stress_f1", "false_alarm_rate",
                                                                       "labelfree_stress_vs_rest"], "stress_auroc").to_string())
        print("HYPER-FT minus X, stress AUROC:", paired(sp, "stress_auroc", "person"))
        print("HYPER-FT minus X, false alarms:", paired(sp, "false_alarm_rate", "person"))
    ex = load("E7-R02", "E7-R04")
    print("\n== Transfer WESAD -> stress + exercise\n", table(ex, ["flag_rate_rest_pre", "flag_rate_stress_protocol", "flag_rate_aerobic",
                                                                 "flag_rate_anaerobic", "auroc_stress_vs_rest", "auroc_stress_vs_exercise"],
                                                             "auroc_stress_vs_rest").to_string())
    st = load("E7-R06")
    if len(st):
        print("\n== Transfer WESAD -> Stress-Predict\n", table(st, ["flag_rate_rest", "flag_rate_stress", "auroc_stress_vs_rest"],
                                                              "auroc_stress_vs_rest").to_string())
        print("HYPER-FT minus X, AUROC:", paired(st, "auroc_stress_vs_rest", "person"))
    exam = load("E7-R07")
    if len(exam):
        print("\n== Transfer WESAD -> exams (share of exam minutes flagged; no ground truth)\n",
              table(exam, ["flag_rate_exam", "mean_p_stress"], "flag_rate_exam").to_string())
