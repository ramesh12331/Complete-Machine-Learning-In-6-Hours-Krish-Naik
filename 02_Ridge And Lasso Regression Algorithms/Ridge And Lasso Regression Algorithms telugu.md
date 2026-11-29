# 📘 Ridge and Lasso Regression Algorithms

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised-blue?style=for-the-badge)
![Ridge](https://img.shields.io/badge/Algorithm-Ridge%20Regression-green?style=for-the-badge)
![Lasso](https://img.shields.io/badge/Algorithm-Lasso%20Regression-orange?style=for-the-badge)
![Python](https://img.shields.io/badge/Language-Python-yellow?style=for-the-badge)

## 📌 1. Introduction

Ridge Regression మరియు Lasso Regression అనేవి Linear Regression లో ఉపయోగించే రెండు ముఖ్యమైన **Regularization Techniques**.

సాధారణ Linear Regression లో కొన్ని సందర్భాల్లో Model Training Data ను ఎక్కువగా నేర్చుకొని కొత్త Data పై సరిగ్గా Predict చేయలేకపోవచ్చు.

ఈ సమస్యను Overfitting అంటారు.

Overfitting ను తగ్గించడానికి Model Complexity ను నియంత్రించే పద్ధతిని Regularization అంటారు.

Ridge మరియు Lasso Regression ఈ Regularization ను ఉపయోగిస్తాయి.

## 🎯 2. What is Overfitting?

Overfitting అంటే Model Training Data ను చాలా ఎక్కువగా నేర్చుకొని, కొత్త Data పై సరిగ్గా Generalize చేయలేకపోవడం.

### 🎓 Student Example

ఒక విద్యార్థి పరీక్ష కోసం ఇచ్చిన ప్రశ్నలు, సమాధానాలు మాత్రమే కంఠస్థం చేసుకున్నాడని అనుకుందాం.

అదే ప్రశ్నలు పరీక్షలో వస్తే సమాధానం చెబుతాడు.

కానీ కొత్త ప్రశ్నలు అడిగితే సమాధానం చెప్పలేకపోవచ్చు.

Machine Learning లో కూడా ఇలాగే జరుగుతుంది.

- Training Data పై మంచి Performance ఉంటుంది.
- Testing Data పై Performance తగ్గుతుంది.
- కొత్త Data పై సరైన Predictions ఇవ్వలేకపోవచ్చు.

## 📌 3. What is Regularization?

**Regularization అనేది Model చాలా Complex గా మారకుండా నియంత్రించే Technique.**

ఇది Model Error తో పాటు ఒక Penalty Term ను కూడా ఉపయోగిస్తుంది.

దీని వల్ల Model అవసరం లేని విధంగా పెద్ద Coefficients నేర్చుకోకుండా నియంత్రించబడుతుంది.

Regularization లో రెండు ముఖ్యమైన పద్ధతులు:

1. Ridge Regression – L2 Regularization.
2. Lasso Regression – L1 Regularization.

## 📘 4. What is Ridge Regression?

**Ridge Regression అనేది L2 Regularization ఉపయోగించే Linear Regression Technique.**

ఇది Model యొక్క Coefficients చాలా పెద్దవిగా మారకుండా వాటిపై Penalty విధిస్తుంది.

దీని వల్ల Coefficients చిన్నవిగా మారతాయి.

ఈ ప్రక్రియను Coefficient Shrinkage అంటారు.

### 📐 Ridge Regression Formula

\[
Loss = RSS + \lambda\sum_{j=1}^{p}\beta_j^2
\]

ఇక్కడ:

- RSS = Residual Sum of Squares.
- λ = Regularization Parameter.
- β = Model Coefficients.
- p = Number of Features.

### 🎓 Simple Example

ఒక House Price Prediction Model లో ఈ Features ఉన్నాయని అనుకుందాం:

- House Area
- Bedrooms
- House Age
- Distance from City

సాధారణ Linear Regression లో కొన్ని Coefficients చాలా పెద్దవిగా మారవచ్చు.

Ridge Regression వాటిని చిన్నవిగా మారేలా Penalty విధిస్తుంది.

### ⭐ Important Point

Ridge Regression సాధారణంగా Coefficients ను Zero చేయదు.

అవి చిన్నవిగా మారేలా మాత్రమే చేస్తుంది.

## 📗 5. What is Lasso Regression?

**Lasso Regression అనేది L1 Regularization ఉపయోగించే Linear Regression Technique.**

ఇది కూడా Model Coefficients పై Penalty విధిస్తుంది.

కానీ Ridge తో పోలిస్తే ఒక ముఖ్యమైన ప్రత్యేకత ఉంది.

Lasso Regression కొన్ని Coefficients ను ఖచ్చితంగా Zero చేయగలదు.

దీనివల్ల Feature Selection చేయడానికి ఉపయోగపడుతుంది.

### 📐 Lasso Regression Formula

\[
Loss = RSS + \lambda\sum_{j=1}^{p}|\beta_j|
\]

ఇక్కడ:

- RSS = Residual Sum of Squares.
- λ = Regularization Parameter.
- β = Model Coefficients.
- |β| = Absolute Value of Coefficients.
- p = Number of Features.

### 🎓 Simple Example

ఒక House Price Prediction Dataset లో 10 Features ఉన్నాయని అనుకుందాం.

అందులో కొన్ని Features మాత్రమే Prediction కు ముఖ్యమైనవి కావచ్చు.

Lasso Regression కొన్ని ఉపయోగకరం కాని Features యొక్క Coefficients ను Zero చేయవచ్చు.

Coefficient Zero అయినప్పుడు ఆ Feature Model Prediction కు Contribution ఇవ్వదు.

దీనిని Feature Selection అంటారు.

## ⚖️ 6. Ridge vs Lasso Regression

| Feature | Ridge Regression | Lasso Regression |
|---|---|---|
| Regularization | L2 | L1 |
| Penalty | Squared Coefficients | Absolute Coefficients |
| Coefficients | చిన్నవిగా మారతాయి | Zero కూడా కావచ్చు |
| Feature Selection | సాధారణంగా చేయదు | చేయగలదు |
| Main Purpose | Coefficients తగ్గించడం | Coefficients తగ్గించడం మరియు Features ఎంచుకోవడం |
| Best Use | చాలా Features ఉపయోగకరంగా ఉన్నప్పుడు | కొన్ని Features మాత్రమే ముఖ్యమైనప్పుడు |

## 🎯 7. What is Alpha (λ)?

Regularization Strength ను నియంత్రించే Parameter ను λ అంటారు.

Scikit-learn లో దీనిని `alpha` అని పిలుస్తారు.

| Alpha Value | Effect |
|---|---|
| 0 | Regularization ఉండదు |
| Small Alpha | తక్కువ Penalty |
| Large Alpha | ఎక్కువ Penalty |

### Important Points

- Alpha పెరిగితే Penalty పెరుగుతుంది.
- Alpha తగ్గితే Penalty తగ్గుతుంది.
- చాలా ఎక్కువ Alpha వల్ల Underfitting రావచ్చు.
- సరైన Alpha ను Cross-Validation ద్వారా ఎంచుకోవచ్చు.

## 🔍 8. What is Feature Scaling?

Ridge మరియు Lasso Regression లో Feature Scaling చాలా ముఖ్యం.

ఉదాహరణకు House Price Prediction లో:

| Feature | Value |
|---|---:|
| House Area | 1500 |
| Bedrooms | 3 |
| House Age | 10 |

ఈ Features వేర్వేరు Numerical Scales లో ఉన్నాయి.

StandardScaler ఉపయోగించి వాటిని ఒకే విధమైన Scale కు తీసుకువస్తాము.

దీనివల్ల Regularization Penalty Features పై సరైన విధంగా పనిచేయడానికి సహాయపడుతుంది.

## 💻 9. Python Implementation – Ridge Regression

### Step 1: Import Libraries

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
```

### Step 2: Create Input Features

```python
X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 8],
    [8, 9]
])
```

### Step 3: Create Target Variable

```python
y = np.array([10, 15, 20, 25, 30, 35, 40, 45])
```

### Step 4: Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)
```

### Step 5: Create Pipeline

```python
ridge_model = Pipeline([
    ('scaler', StandardScaler()),
    ('ridge', Ridge(alpha=1.0))
])
```

### Step 6: Train Model

```python
ridge_model.fit(X_train, y_train)
```

### Step 7: Prediction

```python
y_pred = ridge_model.predict(X_test)
```

### Step 8: Model Evaluation

```python
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
```

### Complete Ridge Regression Code

```python
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

# Input Features
X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 8],
    [8, 9]
])

# Target Variable
y = np.array([10, 15, 20, 25, 30, 35, 40, 45])

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# Create Pipeline
ridge_model = Pipeline([
    ('scaler', StandardScaler()),
    ('ridge', Ridge(alpha=1.0))
])

# Train Model
ridge_model.fit(X_train, y_train)

# Prediction
y_pred = ridge_model.predict(X_test)

# Evaluation
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
```

## 💻 10. Python Implementation – Lasso Regression

### Step 1: Import Libraries

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, r2_score
```

### Step 2: Create Input Features

```python
X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 8],
    [8, 9]
])
```

### Step 3: Create Target Variable

```python
y = np.array([10, 15, 20, 25, 30, 35, 40, 45])
```

### Step 4: Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)
```

### Step 5: Create Pipeline

```python
lasso_model = Pipeline([
    ('scaler', StandardScaler()),
    ('lasso', Lasso(alpha=0.1, max_iter=10000))
])
```

### Step 6: Train Model

```python
lasso_model.fit(X_train, y_train)
```

### Step 7: Prediction

```python
y_pred = lasso_model.predict(X_test)
```

### Step 8: Evaluation

```python
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

print("Coefficients:", lasso_model.named_steps['lasso'].coef_)
```

### Complete Lasso Regression Code

```python
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, r2_score

# Input Features
X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 8],
    [8, 9]
])

# Target Variable
y = np.array([10, 15, 20, 25, 30, 35, 40, 45])

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# Create Pipeline
lasso_model = Pipeline([
    ('scaler', StandardScaler()),
    ('lasso', Lasso(alpha=0.1, max_iter=10000))
])

# Train Model
lasso_model.fit(X_train, y_train)

# Prediction
y_pred = lasso_model.predict(X_test)

# Evaluation
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Feature Coefficients
print("Coefficients:", lasso_model.named_steps['lasso'].coef_)
```

## 📊 11. Model Evaluation Metrics

| Metric | Description |
|---|---|
| MAE | Average of absolute errors |
| MSE | Average of squared errors |
| RMSE | Square root of MSE |
| R2 Score | Measures how much target variation the model explains |

### MAE

\[
MAE = \frac{1}{n}\sum |y_i-\hat{y}_i|
\]

### MSE

\[
MSE = \frac{1}{n}\sum (y_i-\hat{y}_i)^2
\]

### RMSE

\[
RMSE = \sqrt{MSE}
\]

### R2 Score

- 1 = Perfect Fit.
- 0 = Equivalent to predicting the test-set mean.
- Less than 0 = Can perform worse than that baseline.

## 🎯 12. When Should We Use Ridge Regression?

Use Ridge Regression when:

- Most features are useful.
- Features are highly correlated.
- You want to keep all features.
- You want to reduce large coefficients.
- You want to control Overfitting.

## 🎯 13. When Should We Use Lasso Regression?

Use Lasso Regression when:

- The dataset contains many features.
- Some features are less useful.
- Feature Selection is required.
- You want a simpler model.
- You want some coefficients to become zero.

## ⚖️ 14. Advantages and Disadvantages

| Algorithm | Advantages | Disadvantages |
|---|---|---|
| Ridge | Helps reduce Overfitting; handles correlated features well | Usually does not remove features |
| Lasso | Performs Feature Selection; creates simpler models | May select one among highly correlated features and remove others |

## 📘 15. What is Elastic Net Regression?

Elastic Net is a Regularization technique that combines L1 and L2 penalties.

It combines the main ideas of Ridge and Lasso Regression.

Formula:

\[
Loss = RSS + \lambda_1\sum|\beta_j| + \lambda_2\sum\beta_j^2
\]

In Scikit-learn, we can use:

```python
from sklearn.linear_model import ElasticNet

model = ElasticNet(alpha=1.0, l1_ratio=0.5)
```

## 🎤 16. Interview Questions

1. What is Regularization?
2. Why do we use Ridge Regression?
3. What is Ridge Regression?
4. What is Lasso Regression?
5. What is L1 Regularization?
6. What is L2 Regularization?
7. What is the difference between Ridge and Lasso?
8. What is Alpha in Ridge and Lasso?
9. Can Ridge Regression make coefficients exactly zero?
10. Can Lasso Regression make coefficients exactly zero?
11. What is Feature Selection?
12. How does Regularization reduce Overfitting?
13. Why is Feature Scaling important?
14. What happens when Alpha increases?
15. What is Elastic Net Regression?
16. What is the difference between Linear Regression and Ridge Regression?
17. Why do we use Pipeline in Machine Learning?

## 📝 17. Final Summary

Ridge Regression and Lasso Regression are Regularization Techniques used to control Model Complexity and reduce Overfitting.

| Concept | Ridge Regression | Lasso Regression |
|---|---|---|
| Technique | L2 Regularization | L1 Regularization |
| Penalty | Squared Coefficients | Absolute Coefficients |
| Coefficients | Shrinks | Can become Zero |
| Feature Selection | Usually No | Yes |
| Main Purpose | Reduce coefficient size | Reduce coefficient size and select features |

### ⭐ Remember

- Linear Regression → Predicts Numerical Values.
- Regularization → Controls Model Complexity.
- Ridge Regression → L2 Penalty.
- Lasso Regression → L1 Penalty.
- Ridge → Shrinks Coefficients.
- Lasso → Can make some Coefficients Zero.
- Elastic Net → Combines L1 and L2.

**This is the beginner-friendly introduction to Ridge and Lasso Regression Algorithms with Python implementations.**