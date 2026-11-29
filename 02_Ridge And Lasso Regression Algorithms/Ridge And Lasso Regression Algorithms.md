# 📘 Ridge and Lasso Regression Algorithms – Machine Learning

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised-blue?style=for-the-badge)
![Ridge](https://img.shields.io/badge/Regularization-Ridge-green?style=for-the-badge)
![Lasso](https://img.shields.io/badge/Regularization-Lasso-orange?style=for-the-badge)
![Python](https://img.shields.io/badge/Language-Python-yellow?style=for-the-badge)

## 📌 1. Introduction

Ridge Regression and Lasso Regression are two important **Regularization Techniques** used with Linear Regression.

Linear Regression tries to find the best relationship between input features and a numerical target.

However, sometimes a model learns the training data too closely and performs poorly on new, unseen data.

This problem is called **Overfitting**.

Ridge and Lasso Regression help control model complexity and reduce overfitting.

## 🎯 2. What is Overfitting?

Overfitting happens when a machine learning model learns the training data too closely, including noise and unnecessary patterns.

As a result:

- The model may perform very well on training data.
- The model may perform poorly on unseen data.
- The model may fail to generalize.

### Simple Example

Imagine a student memorizes only the answers to practice questions.

When the same questions appear in an exam, the student answers correctly.

But when new questions appear, the student struggles.

This is similar to overfitting in Machine Learning.

## 📌 3. What is Regularization?

**Regularization is a technique used to control model complexity by adding a penalty to the model's error function.**

In simple words, regularization discourages the model from learning unnecessarily large coefficients.

It helps the model generalize better to unseen data.

Two common regularization techniques are:

1. Ridge Regression – L2 Regularization.
2. Lasso Regression – L1 Regularization.

## 📘 4. What is Ridge Regression?

**Ridge Regression is a Linear Regression technique that uses L2 Regularization.**

It adds a penalty based on the squared values of the model coefficients.

This penalty discourages coefficients from becoming excessively large.

### Ridge Regression Formula

\[
Loss = RSS + \lambda\sum_{j=1}^{p}\beta_j^2
\]

Where:

- \(RSS\) = Residual Sum of Squares.
- \(\lambda\) = Regularization Parameter.
- \(\beta_j\) = Model Coefficient.
- \(p\) = Number of Input Features.

### How Does Ridge Regression Work?

Suppose we are predicting house prices using these features:

- House Area
- Number of Bedrooms
- House Age
- Distance from City

Some coefficients may become too large in an ordinary Linear Regression model.

Ridge Regression penalizes large coefficients and pushes them toward smaller values.

This process is called **Coefficient Shrinkage**.

### Important Point

Ridge Regression generally makes coefficients smaller but does not usually make them exactly zero.

It keeps all features in the model while reducing their influence.

## 📗 5. What is Lasso Regression?

**Lasso Regression is a Linear Regression technique that uses L1 Regularization.**

It adds a penalty based on the absolute values of the model coefficients.

One important advantage of Lasso is that it can make some coefficients exactly zero.

This makes it useful for Feature Selection.

### Lasso Regression Formula

\[
Loss = RSS + \lambda\sum_{j=1}^{p}|\beta_j|
\]

Where:

- \(RSS\) = Residual Sum of Squares.
- \(\lambda\) = Regularization Parameter.
- \(\beta_j\) = Model Coefficient.
- \(|\beta_j|\) = Absolute value of the coefficient.
- \(p\) = Number of Input Features.

### How Does Lasso Regression Work?

Suppose we have 10 features for predicting house prices.

Some features may contribute very little to the prediction.

Lasso can reduce the coefficients of less useful features to exactly zero.

A zero coefficient means that the corresponding feature does not contribute to the model's prediction.

This process is useful for **Feature Selection**.

## ⚖️ 6. Ridge vs Lasso Regression

| Feature | Ridge Regression | Lasso Regression |
|---|---|---|
| Regularization | L2 | L1 |
| Penalty | Squared coefficients | Absolute coefficients |
| Coefficients | Shrinks coefficients | Can shrink coefficients to zero |
| Feature Selection | Usually does not perform it | Can perform it |
| Useful When | Many features are useful | Some features are less useful |
| Main Purpose | Control coefficient size | Control coefficient size and select features |

## 📐 7. What is Lambda (λ) or Alpha?

The regularization parameter controls how strongly the model penalizes large coefficients.

It is commonly represented by \(\lambda\).

In Scikit-learn, this parameter is called `alpha`.

| Alpha Value | Effect |
|---|---|
| 0 | No regularization |
| Small Alpha | Weak penalty |
| Large Alpha | Strong penalty |

Important points:

- Increasing Alpha increases the regularization strength.
- Decreasing Alpha reduces the regularization strength.
- Too much regularization can cause Underfitting.
- The best Alpha should be selected using validation or cross-validation.

## 💻 8. Python Implementation – Ridge Regression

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

These are the input features.

### Step 3: Create Target Variable

```python
y = np.array([10, 15, 20, 25, 30, 35, 40, 45])
```

This is the target variable.

### Step 4: Split the Dataset

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)
```

We divide the dataset into training and testing sets.

### Step 5: Create Pipeline

```python
ridge_model = Pipeline([
    ('scaler', StandardScaler()),
    ('ridge', Ridge(alpha=1.0))
])
```

- `StandardScaler()` scales the input features.
- `Ridge(alpha=1.0)` creates the Ridge Regression model.
- `Pipeline()` combines preprocessing and model training.

### Step 6: Train the Model

```python
ridge_model.fit(X_train, y_train)
```

The model learns from the training data.

### Step 7: Make Predictions

```python
y_pred = ridge_model.predict(X_test)
```

The model predicts target values for the test data.

### Step 8: Evaluate the Model

```python
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
```

We use MSE and R² Score to evaluate model performance.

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

# Target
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

## 💻 9. Python Implementation – Lasso Regression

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

### Step 4: Split the Dataset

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

- `StandardScaler()` scales the input features.
- `Lasso(alpha=0.1)` creates the Lasso Regression model.
- `max_iter=10000` sets the maximum number of optimization iterations.

### Step 6: Train the Model

```python
lasso_model.fit(X_train, y_train)
```

### Step 7: Make Predictions

```python
y_pred = lasso_model.predict(X_test)
```

### Step 8: Evaluate the Model

```python
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

print("Coefficients:", lasso_model.named_steps['lasso'].coef_)
```

The `coef_` attribute shows the learned coefficients for each input feature.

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

# Target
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

## 📌 10. Why is Feature Scaling Important?

Ridge and Lasso penalize model coefficients.

When input features have very different scales, the penalty may affect them unevenly.

Example:

| Feature | Values |
|---|---:|
| House Area | 1500 |
| Bedrooms | 3 |
| House Age | 10 |

These features have different numerical ranges.

StandardScaler transforms features to a comparable scale.

That is why feature scaling is generally important before applying Ridge or Lasso Regression.

Using a Pipeline also helps prevent data leakage during cross-validation.

## 🎯 11. When Should We Use Ridge or Lasso?

### Use Ridge Regression When:

- Most input features are useful.
- Several features are correlated.
- You want to keep all features.
- You want to reduce the size of coefficients.

### Use Lasso Regression When:

- The dataset has many input features.
- Only some features are important.
- Feature selection is required.
- You want a simpler model with fewer active features.

## ⚖️ 12. Advantages and Disadvantages

| Algorithm | Advantages | Disadvantages |
|---|---|---|
| Ridge | Helps reduce overfitting; works well with correlated features | Usually does not remove features |
| Lasso | Can perform feature selection; creates simpler models | May select one feature and remove another among highly correlated features |

## 📘 13. What is Elastic Net Regression?

**Elastic Net is a Regularization technique that combines L1 and L2 penalties.**

It combines the main ideas of Ridge and Lasso Regression.

Formula:

\[
Loss = RSS + \lambda_1\sum|\beta_j| + \lambda_2\sum\beta_j^2
\]

In Scikit-learn, we can use the `ElasticNet` class.

## 🎤 14. Interview Questions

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
12. How does Regularization help reduce Overfitting?
13. Why is Feature Scaling important for Ridge and Lasso?
14. What happens when Alpha increases?
15. What is Elastic Net Regression?

## 📝 15. Final Summary

**Ridge Regression and Lasso Regression are Regularization Techniques that help control model complexity and reduce overfitting in Linear Regression.**

| Concept | Ridge Regression | Lasso Regression |
|---|---|---|
| Technique | L2 Regularization | L1 Regularization |
| Penalty | Squared coefficients | Absolute coefficients |
| Coefficients | Shrinks coefficients | Can shrink coefficients to zero |
| Feature Selection | Usually No | Yes |
| Main Purpose | Reduce coefficient size | Reduce coefficient size and select features |

### ⭐ Remember

- Linear Regression → Predicts numerical values.
- Regularization → Controls model complexity.
- Ridge Regression → L2 Penalty.
- Lasso Regression → L1 Penalty.
- Ridge → Shrinks coefficients.
- Lasso → Can make some coefficients zero.
- Elastic Net → Combines L1 and L2.

**This is the beginner-friendly introduction to Ridge and Lasso Regression Algorithms with Python implementations.**