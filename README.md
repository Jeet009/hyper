# HYPER — Higher-dimensional Physiological Embedding Representation

HYPER is a small encoder (0.43M parameters) for wrist-based stress detection. It turns **one minute of raw wrist
signals** into a **256-dimensional embedding**, with no hand-crafted features at inference time:

- electrodermal activity (EDA), 4 Hz
- blood-volume pulse (BVP), 64 Hz
- 3-axis acceleration, 32 Hz

A linear head on top of the embedding gives a stress probability. Distance from a person's own calm minutes gives
a label-free "unusual for you" score.

- **Weights:** [huggingface.co/HF_USERNAME/hyper](https://huggingface.co/HF_USERNAME/hyper)
- **Paper:** in preparation.

## Results

All numbers are leave-one-subject-out: each person is tested by a model that never saw them. Every model gets the
same linear probe on frozen embeddings, except HYPER fine-tuned, whose encoder was also fine-tuned on the training
people of each fold.

### WESAD (15 people, wrist only)

| Model | Parameters | Stress AUROC | Accuracy | False alarms on calm minutes |
|---|---|---|---|---|
| **HYPER (fine-tuned)** | **0.43M** | **0.989** | 90.7% | **4.7%** |
| Mantis-8M | 8M | 0.983 | **91.9%** | 5.7% |
| Hand-crafted features (17) | — | 0.965 | 89.3% | 15.2% |
| HYPER (self-supervised only) | 0.43M | 0.960 | 84.9% | 8.9% |
| Matton et al. 2023 (re-implemented) | — | 0.945 | 89.9% | 11.0% |
| Pulse-PPG | ~28M | 0.931 | 87.3% | 13.4% |
| NormWear | ~194M | 0.925 | 85.5% | 15.5% |
| PaPaGei-S | ~6M | 0.920 | 84.7% | 17.1% |
| MOMENT-1-large | ~385M | 0.908 | 85.7% | 12.0% |

### Stress-Predict (35 people; Stroop, interview, hyperventilation vs. rest)

| Model | Stress AUROC | Accuracy |
|---|---|---|
| **HYPER (fine-tuned on WESAD, frozen)** | **0.773** | **70.2%** |
| Mantis-8M | 0.756 | 69.4% |
| HYPER (self-supervised only) | 0.742 | 67.7% |
| Hand-crafted features | 0.704 | 65.1% |
| PaPaGei-S | 0.614 | 59.2% |
| Pulse-PPG | 0.595 | 58.3% |

### What the results say

- **HYPER is first or tied first** on both labelled datasets. It significantly beats hand-crafted features and the
  PPG foundation models, and is statistically tied with Mantis (p = 0.10 on WESAD, p = 0.55 on Stress-Predict).
- **It has the fewest false alarms:** 4.7% of calm minutes on WESAD, against 15.2% for hand-crafted features
  (p = 0.010).
- **Transfer is the open problem, for every model.** When a classifier trained on WESAD is applied unchanged to
  other datasets, the best AUROC is about 0.70. Every model rates exercise as more stressful than the stress tasks
  themselves. HYPER is the least affected: it flags 59–70% of exercise minutes against 75–98% for the others, and
  9% of rest minutes against 21–40%.

Full tables, per-subject results and run configurations are in [`results/`](results/).

## Install

```bash
git clone https://github.com/Jeet009/hyper.git
cd hyper
pip install -r requirements.txt
```

## Usage

```python
import numpy as np
from hyper import Hyper

model = Hyper.from_pretrained("HF_USERNAME/hyper")   # downloads weights from the Hugging Face Hub

# eda: [T] microsiemens at 4 Hz; bvp: [T] at 64 Hz; acc: [T, 3] at 32 Hz in Empatica E4 units (1/64 g)
emb = model.embed(eda, bvp, acc, eda_ref=calm_eda_median)                 # [N, 256], one row per 60 s window
p = model.stress_probability(eda, bvp, acc, eda_ref=calm_eda_median)      # [N] P(stress)
print(model.last_t0s)                                                     # window start times (s)
```

- **`eda_ref`** is the person's calm EDA median, for example from a 5–10 minute seated recording. If you leave it
  out, the median of the first 5 minutes is used.
- **Acceleration in g:** multiply by 64 first.
- **Empatica E4 exports:** see [`examples/e4_folder_inference.py`](examples/e4_folder_inference.py).

Two weight variants are available:
- `variant="finetuned"` (default): pretrained, then fine-tuned on WESAD. It ships with the stress head.
- `variant="ssl"`: self-supervised only, never saw stress labels. Use it for your own probes, or for label-free
  personal-baseline scores.

**Read the stress probability with care.** The head was trained on WESAD's public-speaking stressor. On other
stressors and devices the scores are lower and less reliable. Compare a person's minutes with each other rather
than relying on the 0.5 threshold, and do not use it for medical decisions.

## How it works

```
EDA  2 x 240  -> CNN (3 conv) -+
BVP  1 x 1920 -> CNN (4 conv) -+-> fuse per 2 s step (30 x 128) -> transformer (2 layers) -> attention pool -> 256-d
ACC  4 x 1920 -> CNN (4 conv) -+
```

- **Inputs:**
  - EDA as two channels: `log(1 + EDA)` (the absolute level) and EDA relative to the person's calm median.
  - BVP standardised within the window.
  - Acceleration as three axes plus magnitude.
- **Stage 1, self-supervised pretraining:** about 58,000 unlabelled minutes from 30 people (PPG-DaLiA, BIG IDEAs).
  InfoNCE between augmented views of windows recorded within 30 s of each other.
- **Stage 2, fine-tuning on WESAD:**
  - condition classification;
  - a supervised contrastive loss whose positives are the same condition from a *different* person;
  - within-person ranking against self-reported stress;
  - a feature teacher that predicts 17 hand-crafted features. It is used only during training.

The benchmark numbers come from models trained with all four objectives. The released `finetuned` weights were
retrained on all 15 WESAD people in a run where the self-reports were not available, so they use every objective
except the ranking term.

## Repository layout

```
hyper/                  installable inference package (encoder, preprocessing, Hub loader)
scripts/                export_weights.py: .pt -> safetensors + stress head
examples/               e4_folder_inference.py
research/src/           Experiment 1: hand-crafted features and off-the-shelf encoders
research/e2/            Experiment 2 (HYPER training) and the benchmark (bench.py, bench2.py, matton.py)
research/kaggle/        bundlers that run the research code as Kaggle notebooks
results/                metrics.json, per_subject.csv and config.yaml for every run
```

## Reproducing

The research code expects the datasets locally or on Kaggle; none are included here.
- [WESAD](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html)
- [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia)
- [BIG IDEAs Lab](https://physionet.org/content/big-ideas-glycemic-wearable/)
- [Stress-Predict](https://github.com/italha-d/Stress-Predict-Dataset)
- [Induced stress + exercise](https://physionet.org/content/wearable-device-dataset/)
- [Wearable Exam Stress](https://physionet.org/content/wearable-exam-stress/)

Steps:
1. Convert WESAD with `research/src/prepare_wesad.py`.
2. Build hand-crafted features with `research/src/features.py`.
3. Train and evaluate HYPER with `research/e2/run.py`. It runs on a single GPU in about 2 hours.

## Licence

- **Code:** MIT (see [LICENSE](LICENSE)).
- **Model weights:** CC BY-NC 4.0, because the fine-tuned weights and stress head are trained on WESAD, which is
  released for non-commercial research only.
- **Each dataset** keeps its own licence; please cite the dataset authors.

## Citation

```bibtex
@misc{hyper2026,
  title  = {HYPER: Higher-dimensional Physiological Embedding Representations for Wrist-Based Stress Detection},
  author = {Mukherjee, Jeet},
  year   = {2026},
  url    = {https://github.com/Jeet009/hyper}
}
```
