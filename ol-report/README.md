# Optimization and regularization: what moves a fixed network?

[Back to overview](../README.md)

**Result:** knowing when to stop training mattered more than any optimizer, penalty or extra search.

**Contents:** [Question](#question) · [Data](#data-and-starting-point) · [Hypotheses](#hypotheses) · [Design](#experiment-design) · [Search](#1-last-layer-search) · [Optimizers](#2-optimizers) · [Regularizers](#3-regularizers) · [Combined](#4-combined-setup) · [Verdict](#verdict-on-the-hypotheses) · [Limitations](#limitations)

## Question

Take the PyTorch network from the [supervised study](../sl-report/README.md) (two hidden layers of 30, 1,745 weights). Keep the data and architecture fixed. Which training choices change validation loss, test Macro-F1, stability and compute?

## Data and starting point

Same 20,000-row sample and test set, with the training part split into 12,800 rows for fitting and 3,200 for validation. The data review that matters here: grades 1 to 3 overlap, and "Poor" is rare. The starting model scores validation loss 1.1230 and test Macro-F1 0.448.

## Hypotheses

1. Randomized search on the last layer will lower validation loss slightly **without** changing test metrics, with hill climbing ≈ annealing ahead of a genetic algorithm.
2. Adam will reach the starting loss in at most half the gradient steps of plain SGD, while all optimizers end with similar test Macro-F1.
3. Early stopping will be the best single regularizer, and stacking every penalty will not help.
4. Combining the best parts will not clearly beat the best single part.

## Experiment design

- **Last-layer search:** randomized hill climbing, simulated annealing and a genetic algorithm, written in NumPy, on 155 weights with 500 function evaluations each.
- **Optimizers:** SGD, momentum, Nesterov, Adam, Adam without bias correction, Adam with β1 = 0, and AdamW, at 10,000 gradient evaluations each.
- **Regularizers:** L2, early stopping, dropout, label smoothing and input noise, alone and combined.
- **Stability:** five seeds for optimizer and regularizer runs.
- **Accounting:** gradient evaluations, function evaluations and wall-clock time are reported separately.

## Findings

### 1. Last-layer search

![Best validation loss against function evaluations for the three search methods](figures/fig_random_optimzation_curve.png)

All three start at 1.1230 and find little: the largest drop is about 0.004. Simulated annealing ends lowest and is still falling at the budget limit. The genetic algorithm spends evaluations building a population and trails throughout.

| Method | Best validation loss | Test Macro-F1 |
|---|---|---|
| Starting network | 1.1230 | 0.448 |
| Simulated annealing | **1.1188** | 0.438 |
| Hill climbing | 1.1198 | 0.442 |
| Genetic algorithm | 1.1216 | 0.441 |

The method with the best loss had the **worst** test score. Lower cross-entropy did not transfer to the metric that matters.

### 2. Optimizers

![Validation loss against gradient evaluations for seven optimizers](figures/fig_optimizer_bands.png)

Every optimizer drops quickly, then validation loss turns upward. Momentum and Nesterov climb far more than the rest. On the seed where both crossed the target, Adam took 1,390 steps and SGD 1,660, far from the expected halving.

![Median wall-clock time per optimizer](figures/fig_optimizer_wall_clock_median.png)

Cost per 10,000 steps is similar for all seven, so faster early progress did not mean a faster full run. Timings vary between runs; the table below gives the reported figures.

| Optimizer | Median validation loss at 10,000 steps | Test Macro-F1 | Median time (s) |
|---|---|---|---|
| SGD | 1.143 | 0.450 | 7.82 |
| SGD + momentum | 1.227 | 0.419 | 7.78 |
| Nesterov | 1.227 | 0.441 | 8.06 |
| Adam | 1.155 | 0.452 | 8.66 |
| Adam, no bias correction | 1.156 | 0.453 | 8.05 |
| Adam, β1 = 0 | 1.148 | 0.448 | 8.71 |
| AdamW | 1.152 | 0.449 | 8.74 |

Test scores use the best-validation checkpoint from seed 202609.

#### How sensitive is Adam to its settings?

![Adam validation loss by learning rate and beta1](figures/fig_adam_heatmap_b1.png)

![Adam validation loss by learning rate and beta2](figures/fig_adam_heatmap_b2.png)

The learning rate matters most: 0.1 is clearly worse, while 0.0001 to 0.01 stay within about 0.01 of the chosen cell (red box). Once the learning rate is sensible, β1 and β2 move the loss by less than 0.01. These grids use one seed.

### 3. Regularizers

![Median validation Macro-F1 by regularizer](figures/fig_regularization_val_median.png)

Early stopping (red) leads with the tightest spread. Adding L2 (orange) is within that spread. Heavy dropout (0.5) and strong L2 (0.01) underfit badly.

![Validation Macro-F1 and loss along training for the main setups](figures/fig_regularization_training_path.png)

Stars mark where early stopping restored the model. Without it, loss climbs again after the early minimum. Dropout 0.1 holds the lowest loss to the end but still ranks behind early stopping on Macro-F1.

![Test scores and per-grade recall for the leading setups](figures/fig_regularization_winner_metrics.png)

Against training to a fixed budget, early stopping lifts all three test scores. Per grade, it trades: recall rises for grades 1, 3 and 5 and falls for grade 2.

| Setup | Median validation Macro-F1 | Test Macro-F1 | Steps | Time (s) |
|---|---|---|---|---|
| Adam, no extra control | 0.448 | 0.401 | 10,000 | 10.58 |
| **Early stopping** | **0.464** | **0.449** | 3,100 | **3.18** |
| Early stopping + L2 | 0.462 | 0.448 | 2,500 | 2.53 |
| Four penalties stacked | 0.453 | 0.429 | 10,000 | 11.12 |

### 4. Combined setup

The best regularized setup, followed by a short annealing search on the last layer.

![Best validation loss during the final search stage, one line per seed](figures/fig_integrated_across_seed_function_eval.png)

The final stage lowers loss by at most 0.002 on any seed, in 50 evaluations. Test Macro-F1 moved by less than 0.0001. Differences between seeds are larger than anything the search added.

## Verdict on the hypotheses

| Claim | Outcome |
|---|---|
| Search lowers loss only slightly, with annealing and hill climbing ahead of the genetic algorithm | Held |
| Search leaves test metrics unchanged | **Missed**: they slipped by about 0.01 |
| Adam needs at most half the steps of SGD | **Missed** (1,390 vs 1,660) |
| Every optimizer ends within 0.02 Macro-F1 of the start | **Missed** for momentum |
| Early stopping is the best single regularizer | Held |
| Stacking and combining add nothing clear | Held |

Two expectations about spread across seeds were also wrong: removing momentum from Adam (β1 = 0) narrowed it, and so did the final search stage.

## Limitations

- Early stopping's 0.449 is level with the starting network, which already stopped early. The gain is over training to a fixed budget.
- Early stopping picks checkpoints on validation Macro-F1 and is also ranked on it. The test column is the fairer check, and it is one seed.
- Momentum reused SGD's learning rate of 0.1. With momentum 0.9 the effective step is much larger, so its poor result may reflect tuning more than the method.
- One run per search algorithm, and one data split throughout.
