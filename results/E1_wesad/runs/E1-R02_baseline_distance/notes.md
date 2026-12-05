# E1-R02 notes

Per-person, label-free off-baseline detector. auroc_off_baseline: held-out late baseline windows vs every stress/amusement/meditation eval window. auroc_stress_vs_other_departures asks whether the score ranks stress above amusement/meditation (0.5 = not stress-specific). false_alarm_rate: conformal threshold at alpha=0.05, cross-fitted on two halves of the calibration windows; detect_rate_* uses the same threshold.

Caveat: only the late part of the baseline is available as held-out negatives (~5 min per person), so FAR estimates are coarse.
