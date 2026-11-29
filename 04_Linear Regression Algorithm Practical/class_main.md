# 🏠 Linear Regression, Ridge Regression & Lasso Regression

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised-blue)
![Problem](https://img.shields.io/badge/Problem-Regression-green)
![Algorithms](https://img.shields.io/badge/Algorithms-Linear%20%7C%20Ridge%20%7C%20Lasso-orange)
![Python](https://img.shields.io/badge/Python-3.x-yellow)
![Scikit Learn](https://img.shields.io/badge/Library-Scikit--Learn-red)

## 📚 Table of Contents

- [1. Project Introduction](#1-project-introduction)
- [2. What is Regression?](#2-what-is-regression)
- [3. Why Do We Use Regression?](#3-why-do-we-use-regression)
- [4. School Level Explanation](#4-school-level-explanation)
- [5. What is Linear Regression?](#5-what-is-linear-regression)
- [6. Linear Regression Formula](#6-linear-regression-formula)
- [7. Statistical Level Explanation](#7-statistical-level-explanation)
- [8. California Housing Dataset](#8-california-housing-dataset)
- [9. Independent and Dependent Features](#9-independent-and-dependent-features)
- [10. Train-Test Split](#10-train-test-split)
- [11. Cross-Validation](#11-cross-validation)
- [12. Ridge Regression](#12-ridge-regression)
- [13. Lasso Regression](#13-lasso-regression)
- [14. L1 vs L2 Regularization](#14-l1-vs-l2-regularization)
- [15. Hyperparameter Tuning](#15-hyperparameter-tuning)
- [16. Python Code Explanation](#16-python-code-explanation)
- [17. Model Evaluation](#17-model-evaluation)
- [18. Complete Workflow](#18-complete-workflow)
- [19. Final Summary](#19-final-summary)

---

# 1. Project Introduction

ఈ Project లో మనం California Housing Dataset ఉపయోగించి Houses యొక్క Median Value ని predict చేస్తాము.

ఉదాహరణకు:

ఒక ఇంటి గురించి ఈ వివరాలు మన దగ్గర ఉన్నాయని అనుకుందాం:

- Median Income
- House Age
- Number of Rooms
- Number of Bedrooms
- Population
- Latitude
- Longitude

ఈ వివరాల ఆధారంగా ఆ ప్రాంతంలోని ఇళ్ల Median Value ఎంత ఉంటుందో predict చేయాలి.

దీనికోసం మూడు Algorithms ఉపయోగిస్తాము.

1. Linear Regression
2. Ridge Regression
3. Lasso Regression

**Project Type:** Supervised Machine Learning

**Problem Type:** Regression

# 2. What is Regression?

ముందుగా Regression అంటే ఏమిటో తెలుసుకుందాం.

Regression అనేది ఒక Supervised Machine Learning technique.

ఇది ఒక numerical value ని predict చేస్తుంది.

ఉదాహరణలు:

| Input | Prediction |
|---|---|
| House Details | House Price |
| Study Hours | Expected Marks |
| Experience | Salary |
| Area of Land | Land Price |
| Temperature | Electricity Usage |

ఇక్కడ మనం predict చేసే output ఒక number.

ఉదాహరణకు:

- House Price = 250000
- Salary = 50000
- Marks = 85

ఇవన్నీ numerical values.

**Definition:**

Regression is a Supervised Machine Learning technique used to predict continuous numerical values based on input features.

తెలుగులో:

Input Features ఆధారంగా ఒక numerical output ని predict చేసే పద్ధతిని Regression అంటారు.

# 3. Why Do We Use Regression?

ఒక Real Estate Company ఉందని అనుకుందాం.

ఆ కంపెనీ దగ్గర వేల ఇళ్ల వివరాలు ఉన్నాయి.

ప్రతి ఇంటికి:

- Area
- Rooms
- Bedrooms
- Age
- Location
- Income Information

ఉన్నాయి.

ఇప్పుడు కొత్త ఇంటి వివరాలు ఇచ్చినప్పుడు దాని ధర ఎంత ఉండవచ్చో తెలుసుకోవాలి.

ప్రతి ఇంటి ధరను మనిషి చేతితో calculate చేయడం కష్టం.

అందుకే గతంలో ఉన్న House Data ఉపయోగించి Machine Learning Model తయారు చేస్తాము.

తర్వాత కొత్త ఇంటి వివరాలు ఇస్తే Model ధరను predict చేస్తుంది.

**ఇదే Regression ఉపయోగం.**

# 4. School Level Explanation

ఒక చిన్న example చూద్దాం.

ఒక విద్యార్థి ఎన్ని గంటలు చదివితే ఎన్ని మార్కులు వస్తాయో తెలుసుకోవాలి.

| Study Hours | Marks |
|---:|---:|
| 1 | 20 |
| 2 | 30 |
| 3 | 40 |
| 4 | 50 |
| 5 | 60 |

ఈ table ని చూసి ఒక విషయం అర్థమవుతుంది.

Study Hours పెరిగినప్పుడు Marks కూడా పెరుగుతున్నాయి.

ఇప్పుడు కొత్త student 6 గంటలు చదివితే ఎన్ని మార్కులు రావచ్చు?

Model సుమారుగా 70 మార్కులు predict చేయవచ్చు.

ఇక్కడ:

- Input (X) = Study Hours
- Output (y) = Marks

ఇది Regression Problem.

ఇదే concept ని House Price Prediction లో ఉపయోగిస్తాము.

# 5. What is Linear Regression?

Linear Regression అనేది ఒక Supervised Machine Learning Regression Algorithm.

ఇది Input Features మరియు Output మధ్య Linear Relationship ని నేర్చుకొని numerical value predict చేస్తుంది.

ఉదాహరణ:

Study Hours పెరిగితే Marks పెరగవచ్చు.

House Size పెరిగితే House Price పెరగవచ్చు.

ఇలాంటి సంబంధాన్ని Linear Regression ఉపయోగించి model చేస్తాము.

# 6. Linear Regression Formula

Simple Linear Regression Formula:

`y = mx + c`

ఇక్కడ:

- y = Predicted Output
- x = Input Feature
- m = Slope
- c = Intercept

ఉదాహరణ:

`Marks = 10 × Study Hours + 10`

ఒక student 5 గంటలు చదివితే:

`Marks = 10 × 5 + 10`

`Marks = 60`

అంటే predicted marks 60.

### Multiple Linear Regression

మన Project లో ఒక Input Feature మాత్రమే లేదు.

చాలా Features ఉన్నాయి.

అందువల్ల Multiple Linear Regression ఉపయోగిస్తాము.

Formula:

`y = b0 + b1x1 + b2x2 + b3x3 + ... + bnxn`

ఇక్కడ:

- y = Predicted House Value
- b0 = Intercept
- b1, b2, b3 = Coefficients
- x1, x2, x3 = Input Features

ఉదాహరణకు:

`House Price = b0 + b1(Income) + b2(Rooms) + b3(Age)`

Model ఈ coefficients ని training data నుంచి నేర్చుకుంటుంది.

# 7. Statistical Level Explanation

Statistics లో Linear Regression అనేది Independent Variables మరియు Dependent Variable మధ్య సంబంధాన్ని అంచనా వేసే పద్ధతి.

### 7.1 Mean

Mean అంటే Average.

Formula:

`Mean = Sum of Values / Number of Values`

Example:

Marks = 10, 20, 30

Mean = (10 + 20 + 30) / 3

Mean = 20

### 7.2 Variance

Data Values Mean నుంచి ఎంత spread అయ్యాయో Variance తెలియజేస్తుంది.

### 7.3 Standard Deviation

Data values Mean చుట్టూ ఎంత spread అయ్యాయో Standard Deviation తెలియజేస్తుంది.

### 7.4 Residual

Actual Value మరియు Predicted Value మధ్య ఉన్న difference ని Residual అంటారు.

`Residual = Actual Value - Predicted Value`

Example:

Actual Price = 300000

Predicted Price = 280000

Residual = 20000

### 7.5 Loss Function

Model తప్పులు ఎంత ఉన్నాయో measure చేయడానికి Loss Function ఉపయోగిస్తాము.

Linear Regression లో సాధారణంగా Mean Squared Error ఉపయోగిస్తారు.

`MSE = (1/n) × Σ(y - ŷ)²`

ఇక్కడ:

- y = Actual Value
- ŷ = Predicted Value
- n = Number of Samples

Model సాధారణంగా ఈ squared errors మొత్తం తగ్గేలా coefficients నేర్చుకుంటుంది.

# 8. California Housing Dataset

మన Project లో Scikit-learn నుంచి California Housing Dataset తీసుకుంటున్నాము.

```python
from sklearn.datasets import fetch_california_housing

dataset = fetch_california_housing()
```

ఈ Dataset లో California ప్రాంతంలోని Housing Information ఉంటుంది.

### Dataset Information

| Description | Value |
|---|---:|
| Total Records | 20,640 |
| Total Features | 8 |
| Target | MedHouseVal |
| Problem Type | Regression |

### Dataset Features

| Feature | Meaning |
|---|---|
| MedInc | Median Income |
| HouseAge | Median House Age |
| AveRooms | Average Rooms |
| AveBedrms | Average Bedrooms |
| Population | Population |
| AveOccup | Average Occupancy |
| Latitude | Latitude |
| Longitude | Longitude |

### Target

`MedHouseVal`

ఇది ప్రాంతంలోని Median House Value ని సూచిస్తుంది.

**Important:** Dataset target విలువలు units of $100,000 లో ఉంటాయి.

ఉదాహరణకు:

Target = 2.0

అంటే $200,000.

ఇది individual house sale price కాదు; block group యొక్క median house value.

# 9. Independent and Dependent Features

ఇది చాలా ముఖ్యమైన concept.

మన దగ్గర House Dataset ఉందని అనుకుందాం.

| Income | House Age | Rooms | House Price |
|---:|---:|---:|---:|
| 5 | 20 | 5 | 2.5 |
| 7 | 15 | 6 | 3.2 |
| 3 | 30 | 4 | 1.8 |

ఇక్కడ:

### Independent Features (X)

Model కి మనం ఇచ్చే Input Information.

- Income
- House Age
- Rooms

### Dependent Feature (y)

Model Predict చేయాల్సిన Output.

- House Price

```python
X = data_set.iloc[:, :-1]
y = data_set.iloc[:, -1]
```

`iloc[:, :-1]` అంటే చివరి column తప్ప మిగిలిన అన్ని columns తీసుకోవడం.

`iloc[:, -1]` అంటే చివరి column మాత్రమే తీసుకోవడం.

# 10. Train-Test Split

Machine Learning Model కి రెండు రకాల data అవసరం.

1. Training Data
2. Testing Data

### Training Data అంటే ఏమిటి?

Model నేర్చుకోవడానికి ఉపయోగించే data.

### Testing Data అంటే ఏమిటి?

Model కొత్త data పై ఎంత బాగా predict చేస్తుందో పరీక్షించడానికి ఉపయోగించే data.

మన Code:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42
)
```

ఇక్కడ:

- test_size=0.33 → 33% Testing Data
- Training Data → 67%
- random_state=42 → Repeatable Split

# 11. Cross-Validation

Cross-Validation అనేది Model performance ని మరింత నమ్మకంగా అంచనా వేయడానికి ఉపయోగించే technique.

మన Code:

```python
cross_val_score(
    lin_reg,
    X_train,
    y_train,
    scoring='neg_mean_squared_error',
    cv=5
)
```

### 5-Fold Cross-Validation

Training Data ని 5 భాగాలుగా విభజిస్తాము.

| Iteration | Training Data | Validation Data |
|---|---|---|
| 1 | Fold 2,3,4,5 | Fold 1 |
| 2 | Fold 1,3,4,5 | Fold 2 |
| 3 | Fold 1,2,4,5 | Fold 3 |
| 4 | Fold 1,2,3,5 | Fold 4 |
| 5 | Fold 1,2,3,4 | Fold 5 |

ప్రతి fold ఒకసారి validation data అవుతుంది.

**Why do we use Cross-Validation?**

ఒకే train-validation split పై ఆధారపడకుండా model performance ని పలు splits పై పరీక్షించడానికి.

# 12. Ridge Regression

ఇప్పుడు Linear Regression లో ఒక సమస్య గురించి తెలుసుకుందాం.

ఒక Model training data మీద చాలా ఎక్కువగా depend అవుతుందని అనుకుందాం.

అంటే training data లో చిన్న చిన్న changes వచ్చినా coefficients చాలా మారిపోవచ్చు.

కొన్ని పరిస్థితుల్లో Model Overfitting కి గురవుతుంది.

ఈ సమస్యను తగ్గించడానికి Regularization ఉపయోగిస్తాము.

**Ridge Regression అనేది L2 Regularization ఉపయోగించే Linear Regression Model.**

### Why Ridge Regression?

- Large coefficients ని control చేస్తుంది.
- Model complexity ని తగ్గిస్తుంది.
- Overfitting తగ్గించడంలో సహాయపడుతుంది.
- Correlated features ఉన్నప్పుడు ఉపయోగకరంగా ఉంటుంది.

### Ridge Formula

`Loss = MSE + α × Σ(w²)`

ఇక్కడ:

- MSE = Mean Squared Error
- α = Regularization Strength
- w = Model Coefficients

### Alpha అంటే ఏమిటి?

Alpha అనేది Regularization Strength ని control చేసే Hyperparameter.

| Alpha | Effect |
|---|---|
| Small Alpha | Weak Regularization |
| Large Alpha | Strong Regularization |

Ridge Regression coefficients ని సాధారణంగా చిన్నవిగా చేస్తుంది. కానీ సాధారణంగా వాటిని పూర్తిగా zero చేయదు.

# 13. Lasso Regression

Lasso అంటే Least Absolute Shrinkage and Selection Operator.

**Lasso Regression అనేది L1 Regularization ఉపయోగించే Linear Regression Model.**

### Why Lasso Regression?

- Large coefficients ని control చేస్తుంది.
- Overfitting తగ్గించడంలో సహాయపడుతుంది.
- Unimportant features coefficients ని zero చేయగలదు.
- Feature Selection కి ఉపయోగపడుతుంది.

### Lasso Formula

`Loss = MSE + α × Σ|w|`

ఇక్కడ:

- MSE = Mean Squared Error
- α = Regularization Strength
- w = Model Coefficients
- |w| = Absolute Coefficient Value

### Alpha అంటే ఏమిటి?

Alpha పెరిగితే regularization strength పెరుగుతుంది.

- Small Alpha → Less Regularization
- Large Alpha → More Regularization

Lasso కొన్ని coefficients ని exactly zero చేయగలదు.

# 14. L1 vs L2 Regularization

| Feature | Ridge | Lasso |
|---|---|---|
| Regularization | L2 | L1 |
| Penalty | Squared Coefficients | Absolute Coefficients |
| Formula | αΣw² | αΣ\|w\| |
| Coefficients | Usually small | Some can become zero |
| Feature Selection | Not usually | Yes |
| Overfitting Control | Yes | Yes |

### Simple Example

మన దగ్గర 5 Features ఉన్నాయని అనుకుందాం.

| Feature | Ridge Coefficient | Lasso Coefficient |
|---|---:|---:|
| Income | 2.5 | 3.0 |
| Rooms | 1.8 | 2.0 |
| Age | 0.5 | 0 |
| Population | 0.2 | 0 |
| Latitude | 1.2 | 1.5 |

ఇది కేవలం concept అర్థం చేసుకోవడానికి ఇచ్చిన example.

Ridge సాధారణంగా అన్ని coefficients ని చిన్నవిగా చేస్తుంది.

Lasso కొన్ని coefficients ని zero చేయగలదు.

# 15. Hyperparameter Tuning

Hyperparameter అంటే Model training ప్రారంభించే ముందు మనం set చేసే parameter.

Ridge మరియు Lasso లో Alpha ఒక Hyperparameter.

ఉదాహరణ:

```python
params = {
    'alpha': [0.001, 0.01, 0.1, 1, 5, 10, 20]
}
```

ఇక్కడ వేర్వేరు Alpha values ని test చేస్తాము.

### What is GridSearchCV?

GridSearchCV అనేది ఇచ్చిన hyperparameter combinations ని systematically పరీక్షించి, Cross-Validation లో మంచి performance ఇచ్చిన combination ని select చేసే technique.

```python
GridSearchCV(
    ridge,
    params,
    scoring='neg_mean_squared_error',
    cv=5
)
```

ఇక్కడ:

- ridge → Model
- params → Hyperparameter values
- scoring → Evaluation method
- cv=5 → 5-Fold Cross-Validation

### Why neg_mean_squared_error?

Scikit-learn లో scoring convention ప్రకారం అన్ని scores ఎక్కువైతే మంచిదిగా ఉండేలా negative MSE ఇస్తుంది.

అందువల్ల:

- Score = -0.5
- Score = -1.0

ఇవ్వబడితే -0.5 మంచిది.

ఎందుకంటే దాని corresponding MSE తక్కువగా ఉంటుంది.

# 16. Python Code Explanation

## Step 1: Import Libraries

```python
from sklearn.datasets import fetch_california_housing

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
```

**Why?**

- fetch_california_housing() → Dataset Load చేయడానికి.
- NumPy → Numerical Calculations కోసం.
- Pandas → DataFrame తయారు చేయడానికి.
- Seaborn → Statistical Visualization కోసం.
- Matplotlib → Graphs కోసం.

Note: ఈ Code లో Seaborn మరియు Matplotlib import చేసినప్పటికీ వాటిని తరువాత ఉపయోగించలేదు.

## Step 2: Load Dataset

```python
dataset = fetch_california_housing()
```

**Why?**

Scikit-learn నుంచి California Housing Dataset load చేయడానికి.

మొదటి సారి dataset download కావచ్చు.

## Step 3: Create DataFrame

```python
data_set = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)
```

**Why?**

Dataset లోని input features ని Pandas DataFrame గా మార్చడానికి.

DataFrame వల్ల rows, columns రూపంలో data చూడటం సులభం.

## Step 4: Add Target Column

```python
data_set['Price'] = dataset.target
```

**Why?**

Dataset లోని target values ని Price అనే column గా add చేస్తున్నాము.

ఇప్పుడు మన DataFrame లో 8 input features మరియు 1 target column ఉంటాయి.

## Step 5: Separate X and y

```python
X = data_set.iloc[:, :-1]

y = data_set.iloc[:, -1]
```

**Why?**

X లో input features ఉంటాయి.

y లో prediction చేయాల్సిన House Value ఉంటుంది.

## Step 6: Print Results

```python
print(X.head())
print(y.head())

print(X.shape)
print(y.shape)
```

**Why?**

- head() → First five records.
- shape → Rows మరియు Columns సంఖ్య.

Expected Shapes:

- X → (20640, 8)
- y → (20640,)

## Step 7: Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42
)
```

**Why?**

Model training మరియు testing కోసం data ని divide చేయడానికి.

## Step 8: Linear Regression

```python
from sklearn.linear_model import LinearRegression

lin_reg = LinearRegression()

lin_reg.fit(X_train, y_train)
```

**Why?**

Linear Regression model create చేసి training data పై train చేస్తాము.

`fit()` అంటే model కి training data ద్వారా relationships నేర్పించడం.

## Step 9: Cross-Validation

```python
mse = cross_val_score(
    lin_reg,
    X_train,
    y_train,
    scoring='neg_mean_squared_error',
    cv=5
)
```

**Why?**

5-Fold Cross-Validation ద్వారా Linear Regression performance ని పరీక్షించడానికి.

**Important Correction:**

నీ original code లో `lin_reg.fit()` ముందుగా చేసిన తర్వాత అదే model ని `cross_val_score()` కి ఇచ్చావు. `cross_val_score()` ప్రతి fold లో model ని మళ్లీ fit చేస్తుంది. కాబట్టి ఈ order వల్ల తప్పు result రాదు. అయితే Cross-Validation ని ముందుగా చేసి, చివరగా full training data పై `fit()` చేయడం మరింత clear workflow.

## Step 10: Mean MSE

```python
mean_mse = np.mean(mse)

print(mean_mse)
```

**Why?**

5 Cross-Validation scores యొక్క average calculate చేయడానికి.

ఇక్కడ scores negative గా ఉంటాయి.

Actual Mean Squared Error తెలుసుకోవాలంటే:

```python
print(-mean_mse)
```

## Step 11: Ridge Regression

```python
from sklearn.linear_model import Ridge

ridge = Ridge()
```

**Why?**

L2 Regularization ఉపయోగించే Ridge Regression model create చేయడానికి.

## Step 12: Ridge Hyperparameter Tuning

```python
params = {
    'alpha': [
        1e-15, 1e-10, 1e-8,
        1e-3, 1e-2, 1, 5, 10, 20
    ]
}

ridge_regressor = GridSearchCV(
    ridge,
    params,
    scoring='neg_mean_squared_error',
    cv=5
)

ridge_regressor.fit(X_train, y_train)
```

**Why?**

వేర్వేరు Alpha values ని test చేసి best Alpha ని select చేయడానికి.

## Step 13: Lasso Regression

```python
from sklearn.linear_model import Lasso

lasso = Lasso(max_iter=10000)
```

**Why?**

L1 Regularization ఉపయోగించే Lasso model create చేయడానికి.

`max_iter=10000` convergence కోసం గరిష్ఠ iterations సంఖ్యను పెంచుతుంది.

## Step 14: Lasso Hyperparameter Tuning

```python
params = {
    'alpha': [
        0.001, 0.01, 0.1, 1,
        5, 10, 20, 30, 50, 100
    ]
}

lasso_regressor = GridSearchCV(
    lasso,
    params,
    scoring='neg_mean_squared_error',
    cv=5,
    n_jobs=-1
)

lasso_regressor.fit(X_train, y_train)
```

**Why?**

వేర్వేరు Alpha values ని test చేసి best Lasso model ని select చేయడానికి.

`n_jobs=-1` అంటే available CPU cores ఉపయోగించడం.

## Step 15: Best Parameters

```python
print(ridge_regressor.best_params_)
print(ridge_regressor.best_score_)

print(lasso_regressor.best_params_)
print(lasso_regressor.best_score_)
```

**Why?**

- best_params_ → Best Alpha.
- best_score_ → Best Cross-Validation Score.

## Step 16: Prediction Using Lasso

```python
y_pred = lasso_regressor.predict(X_test)
```

**Why?**

Testing features ఆధారంగా House Values predict చేయడానికి.

## Step 17: Prediction Using Ridge

```python
y_pred = ridge_regressor.predict(X_test)
```

**Why?**

Ridge model predictions పొందడానికి.

## Step 18: Prediction Using Linear Regression

```python
y_pred = lin_reg.predict(X_test)
```

**Why?**

Linear Regression model predictions పొందడానికి.

# 17. Model Evaluation

మన Project లో R² Score ఉపయోగిస్తున్నాము.

```python
from sklearn.metrics import r2_score

r2 = r2_score(y_test, y_pred)

print(r2)
```

### What is R² Score?

R² Score అనేది Model predictions, target values లో ఉన్న variation ని ఎంతవరకు explain చేస్తున్నాయో సూచించే metric.

సాధారణంగా:

- R² = 1 → Perfect predictions.
- R² = 0 → Mean prediction కంటే మెరుగైన explanatory performance లేదు.
- R² < 0 → Test data పై mean prediction కంటే కూడా model performance తక్కువగా ఉంది.

R² Score ఎక్కువగా ఉంటే సాధారణంగా మంచిది.

### Important Difference

| Metric | Better Value |
|---|---|
| MSE | Lower |
| RMSE | Lower |
| MAE | Lower |
| R² Score | Higher |

### Model Comparison

మూడు Models ని compare చేయడానికి:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression

ఒకే Testing Dataset పై predictions చేసి R² Score compare చేయాలి.

# 18. Complete Machine Learning Workflow

```text
       Load Dataset
            |
            v
      Create DataFrame
            |
            v
       Add Target
            |
            v
       Separate X and y
            |
            v
       Train-Test Split
            |
            v
     Linear Regression
            |
            v
     Cross-Validation
            |
            v
      Ridge Regression
            |
            v
       GridSearchCV
            |
            v
      Lasso Regression
            |
            v
       GridSearchCV
            |
            v
        Prediction
            |
            v
       R2 Evaluation
            |
            v
      Model Comparison
```

# 19. Final Summary

## Project Information

| Item | Description |
|---|---|
| Project | California Housing Price Prediction |
| Dataset | California Housing |
| Problem Type | Regression |
| Total Records | 20,640 |
| Total Features | 8 |
| Target Column | Price |
| Algorithms | Linear, Ridge, Lasso |

## Techniques Used

1. Dataset Loading
2. Pandas DataFrame
3. Independent and Dependent Features
4. Train-Test Split
5. Cross-Validation
6. Ridge Regularization
7. Lasso Regularization
8. GridSearchCV
9. Model Prediction
10. R² Score Evaluation

## Important Python Functions

1. `fetch_california_housing()`
2. `pd.DataFrame()`
3. `train_test_split()`
4. `LinearRegression()`
5. `cross_val_score()`
6. `Ridge()`
7. `Lasso()`
8. `GridSearchCV()`
9. `model.fit()`
10. `model.predict()`
11. `r2_score()`
12. `np.mean()`

## 🎯 Final Conclusion

ఈ Project లో California Housing Dataset ఉపయోగించి House Value Prediction Model నిర్మించాము.

ముందుగా Dataset Load చేసి Pandas DataFrame తయారు చేశాము.

తర్వాత Independent Features (X), Dependent Feature (y) గా విభజించాము.

Train-Test Split ద్వారా Training మరియు Testing Data తయారు చేశాము.

తర్వాత మూడు Regression Algorithms ఉపయోగించాము:

1. Linear Regression – Basic Linear Model.
2. Ridge Regression – L2 Regularization.
3. Lasso Regression – L1 Regularization.

GridSearchCV ఉపయోగించి Ridge మరియు Lasso కి Best Alpha కనుగొన్నాము.

చివరగా Testing Data పై predictions చేసి R² Score ద్వారా మూడు models performance ని evaluate చేశాము.

**ఈ విధంగా Linear Regression, Ridge Regression మరియు Lasso Regression ఉపయోగించి California Housing Price Prediction Project పూర్తి చేశాము.**

---

⭐ Learning Path: School Level → Statistics → Machine Learning → Python Code → Model Evaluation.