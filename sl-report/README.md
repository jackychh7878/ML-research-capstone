# Supervised learning: which model family fits a noisy health label?

[Back to overview](../README.md)

**Result:** a small neural network ranked first at 0.448 test Macro-F1. The pre-stated ranking was only partly right.

**Contents:** [Question](#question) · [Data](#exploring-the-data) · [Hypothesis](#hypothesis) · [Design](#experiment-design) · [Findings by model](#findings-by-model) · [Results](#results) · [Verdict](#verdict-on-the-hypothesis) · [Limitations](#limitations-and-next-step)

## Question

How do decision trees, k-nearest neighbours, support vector machines and neural networks behave on the same imbalanced five-class task, and why? The aim is to explain the differences, not only to find the highest score.

## Exploring the data

The target is self-reported general health: 1 Excellent to 5 Poor. There are no missing values. The predictors are mostly yes/no flags, plus a few counts and ordered bands.

**Imbalance.** "Very good" is 35.1% of rows and "Poor" is 4.8%. Accuracy alone would reward ignoring the rare grade.

**The signal is concentrated at the unhealthy end.** The top three grades look alike; the bottom two separate.

| Grade | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Median days of poor physical health (past 30) | 0 | 0 | 0 | 6 | 30 |
| Share reporting difficulty walking | 2.5% | 5.8% | 16.9% | 46.7% | 74.1% |

**Non-linearity.** Average grade against BMI is U-shaped: both underweight and obese respondents report worse health than the normal range.

**Label noise.** 10,726 distinct feature patterns appear with more than one grade. Even a perfect lookup on these 21 features would be wrong on 7.21% of the full file.

![Rank correlation of each predictor with general health](figures/fig_spearman_target.png)

Physical-health days (0.46) and walking difficulty (0.42) carry the most signal, followed by income in the opposite direction (-0.36). Sex, heavy drinking and health coverage are close to zero.

![Rank correlation between predictors](figures/fig_spearman_features.png)

Predictors overlap only moderately. The strongest pairs are education with income (0.45) and physical-health days with walking difficulty (0.43), which adds some redundancy for distance-based models.

## Hypothesis

Written after the data review and before any tuned score, on Macro-F1:

> RBF SVM ≈ neural network ≥ pruned tree > scaled kNN > linear SVM

- The U-shaped BMI effect and overlapping top grades call for a non-linear model.
- Sharp jumps at grades 4 and 5 suit a tree's threshold splits.
- Mixed scales and weak features should hurt distance-based kNN.

It would be wrong if the linear SVM matched the RBF SVM, if kNN won, or if the tree fell far behind the non-linear models.

## Experiment design

- Stratified sample of 20,000 rows. The largest standardised mean difference against the full file is 0.011.
- 80/20 train and test split; stratified 5-fold cross-validation on the training part only.
- Scalers fit inside each training fold.
- Selection on validation Macro-F1; test set scored once per locked model.
- For each family: a complexity curve, a learning curve, a test confusion matrix, and fit and prediction time.
- Both neural networks (scikit-learn and PyTorch) use plain SGD, so optimizer tricks do not confound the comparison.

A split check found 5.75% of test rows share an identical feature vector with a training row, many with a different label. This reflects the data's low cardinality, not a broken split.

## Findings by model

In every confusion matrix, rows are the true grade and columns the predicted grade.

### Decision tree

![Decision tree complexity curve](figures/fig_dt_complexity_curve.png)

Depth 8 is the validation peak. Deeper trees memorise: the unpruned tree scores 0.988 on training and only 0.357 on validation.

![Decision tree learning curve](figures/fig_dt_learning_curve.png)

As data grows, training score falls towards a slowly rising validation score. The remaining gap is moderate.

![Decision tree test confusion matrix](figures/fig_dt_confusion_matrix.png)

The tree does well on "Poor" (recall 0.42) but badly on "Excellent" (recall 0.16): 502 of 714 are called "Very good".

### k-nearest neighbours

![kNN complexity curve](figures/fig_knn_complexity_curve.png)

Small neighbourhoods overfit and large ones over-smooth. Validation peaks at k = 31.

![kNN learning curve](figures/fig_knn_learning_curve.png)

Both scores improve with more data and then flatten, with a steady gap of about 0.04.

![kNN test confusion matrix](figures/fig_knn_confusion_matrix.png)

Better than the tree on "Excellent", much worse on "Poor" (recall 0.25), where neighbours from grades 3 and 4 outvote the rare class.

### Linear SVM

![Linear SVM complexity curve](figures/fig_linear_svm_complexity_curve.png)

Changing the regularisation strength a hundredfold moves the score by about 0.002. The model is limited by its straight boundary, not by tuning.

![Linear SVM learning curve](figures/fig_linear_svm_learning_curve.png)

More data does not help: both curves sit near 0.35 to 0.38. This is underfitting.

![Linear SVM test confusion matrix](figures/fig_linear_svm_confusion_matrix.png)

The first column is empty: the model **never predicts "Excellent"**, yet its 0.454 accuracy looks competitive.

### RBF SVM

![RBF SVM complexity curve](figures/fig_rbf_svm_complexity_curve.png)

Validation peaks at C = 1 (with gamma 0.1). Pushing further raises training score only.

![RBF SVM learning curve](figures/fig_rbf_svm_learning_curve.png)

The gap between training and validation is large (about 0.22) but closing as data grows, so this model would benefit from more rows.

![RBF SVM test confusion matrix](figures/fig_rbf_svm_confusion_matrix.png)

It recovers some "Excellent" rows that the linear model misses, but its "Poor" recall (0.27) is well below the tree's.

### Neural network, scikit-learn

![scikit-learn network complexity curve](figures/fig_sk_mlp_complexity_curve.png)

With plain SGD the learning rate is decisive. Validation peaks at 1, degrades at 3 to 5 and collapses at 10.

![scikit-learn network score by epoch](figures/fig_sk_mlp_epoch_curve.png)

Training score keeps rising while validation peaks near epoch 45 and then drifts down, which supports early stopping.

![scikit-learn network learning curve](figures/fig_sk_mlp_learning_curve.png)

Validation climbs from about 0.36 to 0.43 as data grows, closing most of the gap.

![scikit-learn network test confusion matrix](figures/fig_sk_mlp_confusion_matrix.png)

Much more even across grades than the models above, including both ends of the scale.

### Neural network, PyTorch

![PyTorch network complexity curve](figures/fig_pytorch_mlp_complexity_curve.png)

The best learning rate is 0.1, ten times smaller than for scikit-learn. The same nominal algorithm can need different settings in two libraries.

![PyTorch network depth against width](figures/fig_pytorch_mlp_depth_vs_width.png)

At about 1,730 parameters, one, two or three hidden layers differ by only about 0.005. Size budget mattered more than shape.

![PyTorch network score by epoch](figures/fig_pytorch_mlp_epoch_curve.png)

Validation peaks around epoch 19. Training longer adds training score and loses about 0.025 on validation.

![PyTorch network learning curve](figures/fig_pytorch_mlp_learning_curve.png)

The gap shrinks from 0.042 to 0.012, but the path is not monotone, so the case for more data is weak.

![PyTorch network test confusion matrix](figures/fig_pytorch_mlp_confusion_matrix.png)

The best overall model and the one that leans least on the majority class. Most errors are between neighbouring grades.

## Results

Test set, 4,000 rows.

| Model | Accuracy | Balanced accuracy | Macro-F1 | Fit (s) | Predict (s) |
|---|---|---|---|---|---|
| Majority-class baseline | 0.351 | 0.200 | 0.104 | | |
| Linear SVM | 0.454 | 0.373 | 0.353 | 6.35 | 0.802 |
| k-nearest neighbours (k=31) | 0.432 | 0.362 | 0.383 | 0.008 | 0.121 |
| Decision tree (depth 8) | 0.441 | 0.391 | 0.394 | 0.028 | 0.001 |
| RBF SVM | 0.453 | 0.377 | 0.397 | 5.83 | 2.276 |
| Neural network, scikit-learn | 0.458 | 0.427 | 0.438 | 0.27 | 0.002 |
| **Neural network, PyTorch** | **0.468** | **0.440** | **0.448** | 1.95 | 0.001 |

F1 by grade:

| Model | 1 Excellent | 2 Very good | 3 Good | 4 Fair | 5 Poor |
|---|---|---|---|---|---|
| Linear SVM | 0.000 | 0.589 | 0.412 | 0.297 | 0.465 |
| kNN | 0.362 | 0.519 | 0.400 | 0.292 | 0.343 |
| Decision tree | 0.233 | 0.549 | 0.392 | 0.353 | 0.440 |
| RBF SVM | 0.297 | 0.549 | 0.434 | 0.341 | 0.365 |
| Neural network, scikit-learn | 0.371 | 0.530 | 0.430 | 0.392 | 0.466 |
| Neural network, PyTorch | 0.378 | 0.528 | 0.465 | 0.390 | 0.480 |

## Verdict on the hypothesis

| Claim | Outcome |
|---|---|
| RBF SVM beats linear SVM | Held (0.397 vs 0.353) |
| Tree > kNN > linear SVM | Held, though the tree's lead over kNN is small |
| RBF SVM beats the pruned tree | Not a clear win (a 0.003 gap) |
| RBF SVM ties the neural networks | **Missed**: both networks were about 0.04 higher |

## Limitations and next step

- One train/test split. Gaps of a few thousandths should be read as ties.
- Only 191 "Poor" rows are in the test set, so its recall is noisy.
- Next: class weighting for kNN and RBF SVM, to see whether rare-class recall improves without losing the "Excellent" class.
