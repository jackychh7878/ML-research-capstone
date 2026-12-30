# Supervised learning: which model family fits a noisy health label?

[Back to overview](../README.md)

**Result:** a small neural network ranked first at 0.448 test Macro-F1. The pre-stated ranking was only partly right.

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

![Rank correlation of each predictor with general health](figures/feature_target_correlation.png)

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
- Learning curves and complexity curves for each family, plus fit and prediction time.
- Both neural networks (scikit-learn and PyTorch) use plain SGD, so optimizer tricks do not confound the comparison.

A split check found 5.75% of test rows share an identical feature vector with a training row, many with a different label. This reflects the data's low cardinality, not a broken split.

## Findings

**Capacity helps only up to a point.** An unpruned tree scored 0.988 on training and 0.357 on validation. An RBF kernel that was too local showed the same pattern (0.882 vs 0.250). More data did not rescue the linear SVM, which was underfitting.

![RBF SVM training and validation score against C](figures/rbf_svm_complexity.png)

**Accuracy can mislead badly.** The linear SVM reached 0.454 accuracy, close to the best, while **never predicting "Excellent"**. Its Macro-F1 was the lowest of all six models.

**Most errors are between neighbouring grades**, which is expected for an ordered, self-reported label.

![PyTorch network test confusion matrix](figures/mlp_confusion_matrix.png)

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
