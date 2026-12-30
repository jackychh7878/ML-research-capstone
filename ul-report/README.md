# Unsupervised learning: does hidden structure help prediction?

[Back to overview](../README.md)

**Result:** the features hold a clear two-group health-burden split, not the five health grades. Using that structure changed predictive performance very little.

## Question

Without seeing the target, what groups and directions exist in the 21 predictors? And do compressed or cluster-derived inputs improve the network locked in the [optimization study](../ol-report/README.md)?

## Data review

Same data and splits as the earlier studies. No pair of predictors has a rank correlation above 0.5, so variance is spread widely and compression was not expected to be dramatic.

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

### Clusters

K-Means chose two groups. One averages 1.5 days of poor physical health with 2% walking difficulty; the other averages 11 days and 53%. The second holds 898 of 953 "Poor" respondents, but also many "Good" ones.

Agreement with the true grades is low (adjusted Rand index 0.12). The mixture model kept preferring more components up to the largest tested (15) and agreed even less (0.03).

### Reduction

![How each reduction width was selected](figures/reduction_selection.png)

PCA needed 19 of 21 components to keep 95% of the variance. ICA settled on 11, random projection on 19.

### Cleaner clusters are not better clusters

| Input space | K-Means silhouette | Agreement with grades (ARI) |
|---|---|---|
| Original | 0.184 | 0.121 |
| PCA | 0.186 | 0.121 |
| ICA | **0.299** | **-0.001** |
| Random projection | 0.222 | 0.090 |

ICA produced the tightest clusters and the least useful ones. A good internal score says nothing about whether groups match the outcome you care about.

![PCA and UMAP views, coloured by cluster and by health grade](figures/pca_vs_umap.png)

UMAP breaks the data into many small pockets, but the health grades stay mixed inside them.

## Results with the network

| Input | Width | Validation Macro-F1 | Test Macro-F1 | Train (s) |
|---|---|---|---|---|
| Original features | 21 | 0.464 | 0.447 | 1.33 |
| PCA | 19 | 0.462 | 0.437 | 1.89 |
| ICA | 11 | 0.451 | 0.436 | 3.32 |
| Random projection | 19 | 0.455 | 0.449 | 2.28 |
| Original + K-Means distances | 23 | 0.463 | **0.454** | 1.42 |
| Original + mixture probabilities | 36 | **0.469** | 0.444 | 3.16 |

Validation and test disagree on which variant is best, which is a sign that these gaps are within noise.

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
