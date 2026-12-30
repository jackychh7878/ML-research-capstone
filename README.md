# Machine Learning Research Capstone

Four experiments in supervised learning, optimization, unsupervised learning and reinforcement learning, each run as a small research study: explore the data, state a hypothesis **before** tuning, test it under a fixed protocol, and report what held and what did not.

## The short version

| Study | Question | Headline result |
|---|---|---|
| [Supervised learning](sl-report/README.md) | Which model family fits a noisy, imbalanced five-class label? | Neural network best at **0.448 Macro-F1** (majority-class baseline 0.104). Linear SVM had near-top accuracy but never predicted one of the five classes. |
| [Optimization and regularization](ol-report/README.md) | With the network fixed, which training choice matters? | **Early stopping** mattered most: 0.449 vs 0.401 test Macro-F1, in about 70% less training time. Extra search and stacked penalties added nothing. |
| [Unsupervised learning](ul-report/README.md) | Is there structure in the features that helps prediction? | Clusters found a **two-group** health-burden split, not the five grades. Compression and cluster features moved Macro-F1 by about 0.01 at most. |
| [Reinforcement learning](rl-report/README.md) | When does planning with a model beat learning from samples? | Planning reached **306 steps** on CartPole. Tabular learners mostly stayed below 134 under their budget, and one lucky seed distorted the best average. |

## How the work was run

- **Hypothesis first.** Each study states expected results, the reason for them, and what would count as wrong, before the main runs.
- **Leakage control.** Scalers, reductions and clusterings used in a predictive model are fit on training rows only. Model choices are made on validation data, and the test set is scored once per locked setup.
- **Metrics that fit the data.** Macro-F1 and balanced accuracy lead, because accuracy rewards always guessing the common classes.
- **Baselines.** Every result is compared with a majority-class or random-policy floor.
- **Seeds and cost.** Fixed seeds, five-seed runs in the optimization and reinforcement learning studies, and wall-clock time reported next to quality.
- **Misses are reported.** Several hypotheses were only partly right. Those results are kept and explained.

## What did not work

These are often more useful than the wins:

- A kernel SVM was expected to tie the neural networks. It finished about 0.04 Macro-F1 behind.
- Searching the last network layer lowered validation loss but did **not** improve test Macro-F1.
- Adam was expected to reach a target loss twice as fast as plain SGD. It did not.
- A sparser CartPole state table was expected to hurt sample-based learners. It did not.
- The best average in the reinforcement learning study came from one seed that hit the 500-step cap every time.

## Data

The first three studies use the 2015 BRFSS health indicators file (253,680 survey responses, 21 predictors), with self-reported general health (`GenHlth`, five grades) as the target. It is public domain (CC0). See [`data/`](data/README.md). The reinforcement learning study uses Gymnasium's `Blackjack-v1` and `CartPole-v1`.

## Repository layout

```
data/        dataset and data dictionary
sl-report/   write-up and figures: supervised learning
ol-report/   write-up and figures: optimization and regularization
ul-report/   write-up and figures: unsupervised learning
rl-report/   write-up and figures: reinforcement learning
```

## Code and academic integrity

This repository contains **write-ups only**, to respect academic-integrity rules for coursework. The original experiment notebooks and submitted reports are not published. To see them, please contact the author.

Main tools: Python, PyTorch, scikit-learn, NumPy, pandas, Gymnasium, UMAP. Package versions are in [`requirements.txt`](requirements.txt). All timings are CPU-only on an Apple M2 Max.
