# Unsupervised learning: does hidden structure help prediction?

[Back to overview](../README.md)

**Result:** the features hold a clear two-group health-burden split, not the five health grades. Using that structure changed predictive performance very little.

**Contents:** [Question](#question) · [Data](#data-review) · [Hypotheses](#hypotheses) · [Design](#experiment-design) · [Clustering](#1-clustering) · [Reduction](#2-dimensionality-reduction) · [Clustering after reduction](#3-clustering-after-reduction) · [Network inputs](#4-network-on-reduced-inputs) · [Cluster features](#5-network-with-cluster-features) · [Nonlinear view](#6-a-nonlinear-view) · [Verdict](#verdict-on-the-hypotheses)

## Question

Without seeing the target, what groups and directions exist in the 21 predictors? And do compressed or cluster-derived inputs improve the network locked in the [optimization study](../ol-report/README.md)?

## Data review

Same data and splits as the earlier studies.

![Rank and linear correlation between predictors](figures/fig_p0_feature_correlation_matrix.png)

Rank (Spearman) and linear (Pearson) correlation tell the same story: no pair of predictors exceeds 0.5. Variance is spread widely, so dramatic compression was not expected.

## Hypotheses

1. Clustering will not recover the five grades. The cluster with most poor-health days will also have most walking difficulty.
2. Keeping 90% of variance will need at least 15 components and keep test Macro-F1 within 0.01. ICA and random projection will not beat it by more than 0.01.
3. Adding cluster distances or probabilities as features will move test Macro-F1 by no more than 0.01.

## Experiment design

- **Clustering:** K-Means (chosen by silhouette) and Gaussian mixtures (chosen by BIC).
- **Reduction:** PCA (retained variance), ICA (kurtosis across seeds) and random projection (distance distortion across seeds).
- **Selection rules fixed in advance**, none of which looks at the target.
- **Two tracks:** descriptive analysis uses the 20,000-row sample; for prediction, every scaler, reduction and clustering is refit on training rows only.

## Findings

### 1. Clustering

![K-Means silhouette and inertia against number of clusters](figures/fig_p1_km_silouette_inertia_scores.png)

Silhouette is about 0.18 to 0.19 at two or three clusters and falls to about 0.09 beyond. The rule, fixed in advance, takes the smallest near-best value: **two**.

![Gaussian mixture BIC and AIC against number of components](figures/fig_p1_gmm_bic_aic_scores.png)

The mixture model keeps improving up to the largest size tested (15). It has no natural stopping point near five.

![Cluster membership against health grade](figures/fig_p1_cluster-label_heatmap.png)

K-Means splits mainly into healthier (grades 1 to 3) and less healthy (grades 4 and 5) groups. The mixture spreads each grade over many components.

| K-Means cluster | Rows | Mean poor physical health days | Difficulty walking | "Poor" respondents |
|---|---|---|---|---|
| Lower burden | 14,182 | 1.5 | 2% | 55 |
| Higher burden | 5,818 | 11.0 | 53% | 898 |

![Clusters and health grades on a UMAP projection](figures/fig_p1_kmm_gmm_umap.png)

The same points coloured three ways. K-Means colouring is mostly uniform within each island; health grades are mixed everywhere. Agreement with the true grades is low (adjusted Rand index 0.12 for K-Means, 0.03 for the mixture).

### 2. Dimensionality reduction

![How each reduction width was selected](figures/fig_p2_DR_selection_curves.png)

- **PCA** needs 19 of 21 components to pass 90% variance.
- **ICA** peaks sharply at 11 components, with near-identical results across three seeds.
- **Random projection** settles on 19, and varies more between seeds than ICA.

### 3. Clustering after reduction

![K-Means selection in each reduced space](figures/fig_p3_km_silouette_inertia_scores.png)

Every reduced space again selects two clusters.

![Mixture model selection in each reduced space](figures/fig_p3_gmm_bic_aic_scores.png)

Every reduced space again pushes to 15 components, and now prefers full covariance.

![Clusters in each reduced space on UMAP](figures/fig_p3_kmm_gmm_umap.png)

| Input space | K-Means silhouette | Agreement with grades (ARI) |
|---|---|---|
| Original | 0.184 | 0.121 |
| PCA | 0.186 | 0.121 |
| ICA | **0.299** | **-0.001** |
| Random projection | 0.222 | 0.090 |

**Cleaner clusters are not better clusters.** ICA produced the tightest groups and the least useful ones. A good internal score says nothing about whether groups match the outcome you care about.

### 4. Network on reduced inputs

![Validation Macro-F1 by epoch and test F1 by grade](figures/fig_p4_f1.png)

No reduced input beats the original on validation. PCA and ICA lose mainly on grades 1 and 4.

![Reduction time, training time and validation loss](figures/fig_p4_wall_clocks_val_loss.png)

Random projection is by far the cheapest to compute. ICA costs the most, and its network also takes the longest to train.

![Test confusion matrices for the four inputs](figures/fig_p4_confusion.png)

With PCA, more "Excellent" rows are called "Very good" (423 vs 308 of 714). Accuracy rises slightly while Macro-F1 falls, a good example of why Macro-F1 leads.

| Input | Width | Validation Macro-F1 | Test Macro-F1 | Train (s) |
|---|---|---|---|---|
| Original features | 21 | 0.464 | 0.447 | 1.33 |
| PCA | 19 | 0.462 | 0.437 | 1.89 |
| ICA | 11 | 0.451 | 0.436 | 3.32 |
| Random projection | 19 | 0.455 | 0.449 | 2.28 |

### 5. Network with cluster features

![Validation Macro-F1 by epoch and test F1 by grade with cluster features](figures/fig_p5_f1.png)

K-Means distances help grades 2 and 5 at the expense of grade 1.

![Feature time, training time and validation loss with cluster features](figures/fig_p5_wall_clocks_val_loss.png)

Mixture probabilities cost more to build and more than double training time, for no test gain.

| Input | Width | Validation Macro-F1 | Test Macro-F1 | Train (s) |
|---|---|---|---|---|
| Original features | 21 | 0.464 | 0.447 | 1.33 |
| + K-Means distances | 23 | 0.463 | **0.454** | 1.42 |
| + mixture probabilities | 36 | **0.469** | 0.444 | 3.16 |

Validation and test disagree on which variant is best, which is a sign that these gaps are within noise.

### 6. A nonlinear view

![PCA and UMAP projections, coloured by cluster and by health grade](figures/fig_p6_umap.png)

The first two PCA components hold only 23.5% of the variance, yet already show the two-group split. UMAP breaks the data into many small pockets, and health grades stay mixed inside them. There is no hidden five-grade shape that PCA was flattening.

## Verdict on the hypotheses

| Claim | Outcome |
|---|---|
| Five grades are not recovered | Held |
| Both burden signals peak in the same group | Held for K-Means, **missed** for the mixture |
| PCA needs at least 15 components and stays within 0.01 | Held (gap -0.0096, narrowly) |
| ICA and random projection do not beat PCA by more than 0.01 | **Missed** for random projection (+0.011) |
| Cluster features move Macro-F1 by at most 0.01 | Held (+0.007 and -0.004) |

## Limitations

- One seed per network, so a 0.01 gap is a single observation.
- Gaussian mixtures treat yes/no and ordered codes as continuous, which pushes them toward many narrow components.
- The extra inputs are functions of the same 21 columns, so limited gain is unsurprising.
