# Data

[Back to overview](../README.md)

`diabetes_012_health_indicators_BRFSS2015.csv`: 253,680 responses from the US CDC's 2015 Behavioral Risk Factor Surveillance System, with 21 predictors and no missing values.

Source: [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) by Alex Teboul on Kaggle, released as CC0 (public domain).

The dataset is usually used to predict diabetes. Here the **target is `GenHlth`**, and diabetes status is one of the predictors.

| Column | Meaning |
|---|---|
| `GenHlth` | **Target.** Self-reported general health: 1 excellent, 2 very good, 3 good, 4 fair, 5 poor |
| `Diabetes_012` | 0 none, 1 prediabetes, 2 diabetes |
| `HighBP`, `HighChol` | High blood pressure, high cholesterol (0/1) |
| `CholCheck` | Cholesterol checked in the past 5 years (0/1) |
| `BMI` | Body mass index |
| `Smoker` | Smoked at least 100 cigarettes in lifetime (0/1) |
| `Stroke`, `HeartDiseaseorAttack` | Ever had a stroke; coronary heart disease or heart attack (0/1) |
| `PhysActivity` | Physical activity outside work in the past 30 days (0/1) |
| `Fruits`, `Veggies` | Eats fruit, vegetables at least daily (0/1) |
| `HvyAlcoholConsump` | Heavy drinker (0/1) |
| `AnyHealthcare` | Has health coverage (0/1) |
| `NoDocbcCost` | Could not see a doctor because of cost in the past year (0/1) |
| `MentHlth`, `PhysHlth` | Days of poor mental, physical health in the past 30 (0 to 30) |
| `DiffWalk` | Serious difficulty walking or climbing stairs (0/1) |
| `Sex` | 0 female, 1 male |
| `Age` | 13 bands, from 18-24 to 80+ |
| `Education` | 6 levels |
| `Income` | 8 household income bands |
