# E7: small-scale benchmark (Kaggle GPU notebook, about 42 GPU-min across 3 versions)

Code: `e2/bench.py`, bundled by `kaggle/e7/build.py`. Protocol:
- 60 s windows every 30 s.
- Frozen embeddings with a linear probe (logistic regression, C = 0.1, class-balanced).
- HYPER-FT is fine-tuned per fold as in E2-R04, with one seed.

| Run | What | Models |
|---|---|---|
| E7-R01 | WESAD, leave-one-subject-out (15 people) | hand-crafted, HYPER frozen, HYPER-FT, PaPaGei-S, Mantis-8M, MOMENT-large |
| E7-R02 | Transfer: probe trained on all of WESAD, applied unchanged to the induced-stress + exercise dataset (36 people) | same as R01 |
| E7-R03 | Same protocol as R01, for models that failed to load in v1 | Pulse-PPG, NormWear |
| E7-R04 | Same protocol as R02 | Pulse-PPG, NormWear |

Notes:
- NormWear embeds only the middle 4 s of each minute (compute budget) and uses the [CLS] token per channel.
- MOMENT gets the raw EDA mean and SD appended, as in E1.
- Exercise-dataset phases:
  - `rest_pre`: before the first button tag of the stress session;
  - `stress_protocol`: between the first and last tags (Stroop, arithmetic and opinion tasks, with short rests in between);
  - `aerobic` / `anaerobic`: exercise sessions between their first and last tags.

## WESAD (mean over 15 held-out people)

| Model | Stress AUROC | Accuracy | False-alarm rate | 3-class F1 | Label-free AUROC |
|---|---|---|---|---|---|
| HYPER (fine-tuned) | **0.989** | 90.7% | **4.7%** | 0.514 | 0.958 |
| Mantis-8M | 0.983 | **91.9%** | 5.7% | **0.663** | 0.965 |
| Hand-crafted | 0.965 | 89.3% | 15.2% | 0.545 | **0.987** |
| HYPER (frozen SSL) | 0.960 | 84.9% | 8.9% | 0.516 | 0.925 |
| Pulse-PPG | 0.931 | 87.3% | 13.4% | 0.622 | 0.708 |
| NormWear | 0.925 | 85.5% | 15.5% | 0.521 | 0.645 |
| PaPaGei-S | 0.920 | 84.7% | 17.1% | 0.530 | 0.804 |
| MOMENT-large | 0.908 | 85.7% | 12.0% | 0.559 | 0.583 |

Paired Wilcoxon tests of HYPER-FT against each model:

| vs. | Stress AUROC | False-alarm rate |
|---|---|---|
| Hand-crafted | p = 0.034 | p = 0.010 |
| NormWear | p < 0.001 | p = 0.003 |
| Pulse-PPG | p = 0.008 | p = 0.059 |
| Mantis | p = 0.10 | p = 0.67 (no difference) |

## Transfer to the stress + exercise dataset (share of windows flagged as stress)

| Model | Rest | Stress tasks | Aerobic | Anaerobic | AUROC stress vs. rest | AUROC stress vs. exercise |
|---|---|---|---|---|---|---|
| HYPER (fine-tuned) | **9%** | 9% | **59%** | **70%** | 0.56 | 0.09 |
| HYPER (frozen SSL) | 9% | 14% | 72% | 89% | **0.62** | 0.05 |
| Pulse-PPG | 21% | 16% | 84% | 94% | 0.45 | 0.09 |
| Mantis-8M | 35% | 29% | 93% | 93% | 0.45 | 0.07 |
| NormWear | 36% | 32% | 82% | 90% | 0.49 | 0.14 |
| Hand-crafted | 37% | 26% | 93% | 98% | 0.37 | 0.05 |
| PaPaGei-S | 32% | 17% | 83% | 89% | 0.39 | 0.09 |
| MOMENT-large | 40% | 39% | 75% | 76% | 0.50 | 0.25 |

HYPER-FT flags fewer rest windows than every other model (p ≤ 0.006) and fewer aerobic windows (p < 0.001).

Takeaways:
- **On WESAD, HYPER-FT and Mantis lead.** HYPER-FT beats hand-crafted features, NormWear, Pulse-PPG, PaPaGei and MOMENT on AUROC. It is level with Mantis, which is better on the 3-class task.
- **Transfer exposes the exercise confound for every model.** All models flag exercise as stress more often than the stress tasks themselves (stress-vs-exercise AUROC 0.05–0.25). A WESAD-trained probe learns "arousal", and WESAD contains no exercise. HYPER is the least affected (59–70% vs. 75–98%) and has the fewest false alarms on rest (9% vs. 21–40%).
- **Stress-task detection barely transfers** (best stress-vs-rest AUROC 0.62). Stroop, arithmetic and opinion tasks differ from the WESAD speech stress test. Training on more than one stressor type, with exercise as a negative class, is the obvious next step.

## Part 2: Stress-Predict and Wearable Exam Stress (E7-R05 to R07)

Code: `e2/bench2.py`, run as a Kaggle GPU notebook.
- HYPER-FT is one encoder fine-tuned on all 15 WESAD people, with one seed.
- MOMENT and NormWear are missing from part 2. The GPU notebook stopped after Pulse-PPG (the log could not be downloaded). A CPU copy of the run may still add them.
- Stress-Predict's time log uses a 12-hour clock without AM/PM. Hours below 8 are read as afternoon, which matches every recording's start time.

### Stress-Predict, leave-one-subject-out (35 people; stress = Stroop, interview, hyperventilation; rest = baseline and relax periods)

| Model | Stress AUROC | Accuracy | Macro-F1 | False-alarm rate | Label-free AUROC |
|---|---|---|---|---|---|
| HYPER (fine-tuned) | **0.773** | **70.2%** | **0.674** | 29.6% | 0.565 |
| Mantis-8M | 0.756 | 69.4% | 0.668 | **28.4%** | 0.469 |
| HYPER (frozen SSL) | 0.742 | 67.7% | 0.653 | 34.8% | 0.477 |
| Hand-crafted | 0.704 | 65.1% | 0.613 | 32.3% | 0.541 |
| PaPaGei-S | 0.614 | 59.2% | 0.566 | 36.2% | **0.577** |
| Pulse-PPG | 0.595 | 58.3% | 0.559 | 39.1% | 0.500 |

Stress AUROC, HYPER-FT against each model (paired Wilcoxon):

| vs. | Difference | p |
|---|---|---|
| Hand-crafted | +0.070 | 0.034 |
| HYPER frozen | +0.031 | 0.031 |
| Mantis | +0.017 | 0.55 (not significant) |
| PaPaGei | +0.159 | < 0.001 |
| Pulse-PPG | +0.178 | < 0.001 |

The label-free personal-baseline score is near chance for every model. The baseline period is short (about 5 min) and the stress response is mild.

### Transfer: probe trained on WESAD only, applied to Stress-Predict

| Model | Rest flagged | Stress flagged | AUROC stress vs. rest |
|---|---|---|---|
| Mantis-8M | 25% | 49% | **0.700** |
| HYPER (fine-tuned) | 25% | 40% | 0.653 |
| Hand-crafted | 43% | 55% | 0.617 |
| HYPER (frozen SSL) | 25% | 38% | 0.609 |
| Pulse-PPG | 45% | 53% | 0.580 |
| PaPaGei-S | 45% | 53% | 0.574 |

AUROC, HYPER-FT against each model:
- worse than Mantis (−0.047, p = 0.040);
- better than PaPaGei (p = 0.022), Pulse-PPG (p = 0.010) and frozen HYPER (p = 0.023);
- no significant difference from hand-crafted features (p = 0.16).

### Transfer to Wearable Exam Stress (10 students, 3 exams; no ground truth)

The dataset has only exam periods and grades, with no stress labels and no rest periods. Only the share of exam minutes flagged as stress can be reported, and it cannot say which model is right.

| Model | Exam minutes flagged |
|---|---|
| Hand-crafted | 78% |
| Pulse-PPG | 71% |
| PaPaGei-S | 71% |
| HYPER (fine-tuned) | 67% |
| HYPER (frozen SSL) | 60% |
| Mantis-8M | 45% |

### Overall picture (4 datasets)

- **Within a dataset, HYPER-FT is first or tied first on both labelled datasets.** It beats hand-crafted features and every PPG foundation model significantly on WESAD and Stress-Predict. It is tied with Mantis on both.
- **Under transfer, Mantis leads on Stress-Predict** (0.70 vs. 0.65), and **HYPER leads on robustness to exercise and calm periods** (stress + exercise dataset).
- **No model transfers well.** The best transfer AUROC is 0.70, and every model flags exercise as stress.
