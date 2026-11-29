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

## 1. Project Introduction

In this project, we use the California Housing Dataset to predict the median house value.

Suppose we have the following information about houses:

- Median Income
- House Age
- Average Rooms
- Average Bedrooms
- Population
- Latitude
- Longitude

Using these features, we want to predict the median house value of an area.

We use three algorithms:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression

**Project Type:** Supervised Machine Learning

**Problem Type:** Regression

## 2. What is Regression?

Regression is a Supervised Machine Learning technique used to predict continuous numerical values.

Examples:

| Input | Prediction |
|---|---|
| House Details | House Price |
| Study Hours | Expected Marks |
| Experience | Salary |
| Land Area | Land Price |
| Temperature | Electricity Usage |

The output is a numerical value.

Examples:

- House Price = 250000
- Salary = 50000
- Marks = 85

**Definition:**

Regression is a Supervised Machine Learning technique used to predict continuous numerical values based on input features.

## 3. Why Do We Use Regression?

Suppose a Real Estate Company has thousands of house records.

Each house has different details:

- Area
- Rooms
- Bedrooms
- Age
- Location
- Income Information

When a new house enters the market, the company wants to estimate its price.

Manually calculating every house price is difficult.

Therefore, we use historical house data to train a Machine Learning model.

After training, we provide new house details, and the model predicts the estimated value.

**This is why we use Regression.**

## 4. School Level Explanation

Let's understand Regression with a simple example.

Suppose we want to predict a student's marks based on study hours.

| Study Hours | Marks |
|---:|---:|
| 1 | 20 |
| 2 | 30 |
| 3 | 40 |
| 4 | 50 |
| 5 | 60 |

We can observe that marks increase as study hours increase.

Now, if a student studies for 6 hours, the model may predict approximately 70 marks.

Here:

- Input (X) = Study Hours
- Output (y) = Marks

This is a Regression Problem.

The same concept is used for House Price Prediction.

## 5. What is Linear Regression?

Linear Regression is a Supervised Machine Learning Regression Algorithm.

It learns the linear relationship between input features and an output variable to predict numerical values.

Examples:

- More study hours may result in higher marks.
- Larger houses may have higher prices.

Linear Regression models these relationships mathematically.

## 6. Linear Regression Formula

### Simple Linear Regression

`y = mx + c`

Where:

- y = Predicted Output
- x = Input Feature
- m = Slope
- c = Intercept

Example:

`Marks = 10 × Study Hours + 10`

If a student studies for 5 hours:

`Marks = 10 × 5 + 10`

`Marks = 60`

### Multiple Linear Regression

Our project contains multiple input features.

Therefore, we use Multiple Linear Regression.

Formula:

`y = b0 + b1x1 + b2x2 + b3x3 + ... + bnxn`

Where:

- y = Predicted House Value
- b0 = Intercept
- b1, b2, b3 = Coefficients
- x1, x2, x3 = Input Features

The model learns these coefficients from training data.

## 7. Statistical Level Explanation

From a statistical perspective, Linear Regression estimates the relationship between independent variables and a dependent variable.

### 7.1 Mean

Mean is the average of a set of values.

`Mean = Sum of Values / Number of Values`

Example:

Marks = 10, 20, 30

Mean = (10 + 20 + 30) / 3

Mean = 20

### 7.2 Variance

Variance measures how spread out data values are from their mean.

### 7.3 Standard Deviation

Standard Deviation measures the spread of data values around the mean.

### 7.4 Residual

Residual is the difference between actual and predicted values.

`Residual = Actual Value - Predicted Value`

Example:

Actual Price = 300000

Predicted Price = 280000

Residual = 20000

### 7.5 Loss Function

A Loss Function measures prediction errors.

Linear Regression commonly uses Mean Squared Error.

`MSE = (1/n) × Σ(y - ŷ)²`

Where:

- y = Actual Value
- ŷ = Predicted Value
- n = Number of Samples

The model learns coefficients that minimize the sum of squared errors.

## 8. California Housing Dataset

We use the built-in California Housing Dataset from Scikit-learn.

```python
from sklearn.datasets import fetch_california_housing

dataset = fetch_california_housing()
```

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

Represents the median house value for a block group.

**Important:** Target values are expressed in units of $100,000.

Example:

Target = 2.0

Actual value = $200,000.

It represents a block group's median house value, not the selling price of an individual house.

## 9. Independent and Dependent Features

Suppose we have the following dataset.

| Income | House Age | Rooms | House Price |
|---:|---:|---:|---:|
| 5 | 20 | 5 | 2.5 |
| 7 | 15 | 6 | 3.2 |
| 3 | 30 | 4 | 1.8 |

### Independent Features (X)

Input information given to the model.

- Income
- House Age
- Rooms

### Dependent Feature (y)

The output that the model needs to predict.

- House Price

```python
X = data_set.iloc[:, :-1]
y = data_set.iloc[:, -1]
```

`iloc[:, :-1]` selects all columns except the last column.

`iloc[:, -1]` selects only the last column.

## 10. Train-Test Split

Machine Learning uses two types of data.

1. Training Data
2. Testing Data

**Training Data:** Used to teach the model.

**Testing Data:** Used to evaluate the model on unseen data.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42
)
```

- test_size=0.33 → 33% Testing Data.
- Training Data → 67%.
- random_state=42 → Reproducible splitting.

## 11. Cross-Validation

Cross-Validation is a technique used to evaluate model performance across multiple data splits.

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

The training dataset is divided into five folds.

| Iteration | Training Folds | Validation Fold |
|---|---|---|
| 1 | Fold 2,3,4,5 | Fold 1 |
| 2 | Fold 1,3,4,5 | Fold 2 |
| 3 | Fold 1,2,4,5 | Fold 3 |
| 4 | Fold 1,2,3,5 | Fold 4 |
| 5 | Fold 1,2,3,4 | Fold 5 |

Each fold is used once for validation.

**Why do we use Cross-Validation?**

It helps us evaluate model performance more reliably than depending on a single training-validation split.

## 12. Ridge Regression

Let's understand a problem that can occur in Linear Regression.

Sometimes a model becomes too sensitive to the training data.

Its coefficients may become unnecessarily large, and the model may overfit.

To control model complexity, we use Regularization.

**Ridge Regression is a Linear Regression model that uses L2 Regularization.**

### Why Ridge Regression?

- Controls large coefficients.
- Reduces model complexity.
- Helps reduce overfitting.
- Can be useful when features are correlated.

### Ridge Formula

`Loss = MSE + α × Σ(w²)`

Where:

- MSE = Mean Squared Error
- α = Regularization Strength
- w = Model Coefficients

### What is Alpha?

Alpha controls the strength of regularization.

| Alpha | Effect |
|---|---|
| Small Alpha | Weak Regularization |
| Large Alpha | Strong Regularization |

Ridge generally shrinks coefficients but does not usually make them exactly zero.

## 13. Lasso Regression

Lasso stands for Least Absolute Shrinkage and Selection Operator.

**Lasso Regression is a Linear Regression model that uses L1 Regularization.**

### Why Lasso Regression?

- Controls large coefficients.
- Helps reduce overfitting.
- Can make unimportant feature coefficients zero.
- Can perform feature selection.

### Lasso Formula

`Loss = MSE + α × Σ|w|`

Where:

- MSE = Mean Squared Error
- α = Regularization Strength
- w = Model Coefficients
- |w| = Absolute Coefficient Value

### What is Alpha?

Alpha controls regularization strength.

- Small Alpha → Less Regularization.
- Large Alpha → More Regularization.

Lasso can make some coefficients exactly zero.

## 14. L1 vs L2 Regularization

| Feature | Ridge | Lasso |
|---|---|---|
| Regularization | L2 | L1 |
| Penalty | Squared Coefficients | Absolute Coefficients |
| Formula | αΣw² | αΣ\|w\| |
| Coefficients | Usually small | Some can become zero |
| Feature Selection | Not usually | Yes |
| Overfitting Control | Yes | Yes |

### Simple Example

Suppose we have five features.

| Feature | Ridge Coefficient | Lasso Coefficient |
|---|---:|---:|
| Income | 2.5 | 3.0 |
| Rooms | 1.8 | 2.0 |
| Age | 0.5 | 0 |
| Population | 0.2 | 0 |
| Latitude | 1.2 | 1.5 |

This is an illustrative example.

Ridge generally reduces the size of coefficients.

Lasso can set some coefficients to zero.

## 15. Hyperparameter Tuning

A Hyperparameter is a parameter set before model training.

Alpha is a hyperparameter in Ridge and Lasso Regression.

Example:

```python
params = {
    'alpha': [0.001, 0.01, 0.1, 1, 5, 10, 20]
}
```

### What is GridSearchCV?

GridSearchCV systematically tests the supplied hyperparameter combinations and selects the combination with the best cross-validation score.

```python
GridSearchCV(
    ridge,
    params,
    scoring='neg_mean_squared_error',
    cv=5
)
```

Where:

- ridge → Model.
- params → Hyperparameter values.
- scoring → Evaluation method.
- cv=5 → 5-Fold Cross-Validation.

### Why neg_mean_squared_error?

Scikit-learn uses a scoring convention where higher scores are better.

Therefore, it returns negative MSE.

For example:

- Score = -0.5
- Score = -1.0

Here, -0.5 is better because its corresponding MSE is smaller.

## 16. Python Code Explanation

### Step 1: Import Libraries

```python
from sklearn.datasets import fetch_california_housing

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
```

**Why?**

- fetch_california_housing() → Loads the dataset.
- NumPy → Numerical calculations.
- Pandas → Creates DataFrames.
- Seaborn → Statistical visualization.
- Matplotlib → Creates graphs.

Note: Seaborn and Matplotlib are imported but not used later in the supplied code.

### Step 2: Load Dataset

```python
dataset = fetch_california_housing()
```

**Why?**

Loads the California Housing Dataset from Scikit-learn.

The dataset may be downloaded the first time it is loaded.

### Step 3: Create DataFrame

```python
data_set = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)
```

**Why?**

Converts the input features into a Pandas DataFrame.

A DataFrame makes it easier to work with rows and columns.

### Step 4: Add Target Column

```python
data_set['Price'] = dataset.target
```

**Why?**

Adds the target values to the DataFrame using the column name Price.

Now the DataFrame contains eight input features and one target column.

### Step 5: Separate X and y

```python
X = data_set.iloc[:, :-1]

y = data_set.iloc[:, -1]
```

**Why?**

X contains the input features.

y contains the house value that the model needs to predict.

### Step 6: Print Results

```python
print(X.head())
print(y.head())

print(X.shape)
print(y.shape)
```

**Why?**

- head() → Displays the first five records.
- shape → Displays the number of rows and columns.

Expected shapes:

- X → (20640, 8)
- y → (20640,)

### Step 7: Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42
)
```

**Why?**

Splits the dataset into training and testing data.

### Step 8: Linear Regression

```python
from sklearn.linear_model import LinearRegression

lin_reg = LinearRegression()

lin_reg.fit(X_train, y_train)
```

**Why?**

Creates a Linear Regression model and trains it using the training data.

`fit()` teaches the model the relationships between the input features and target.

### Step 9: Cross-Validation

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

Evaluates Linear Regression using 5-Fold Cross-Validation.

`cross_val_score()` fits a fresh model separately for each fold.

The original code fits the model before calling cross_val_score. This does not cause incorrect fold evaluation because cross_val_score refits the estimator on each fold. However, performing cross-validation first and then fitting the final model on all training data is a clearer workflow.

### Step 10: Mean MSE

```python
mean_mse = np.mean(mse)

print(mean_mse)
```

**Why?**

Calculates the average of the five cross-validation scores.

The returned scores are negative.

To display the actual MSE:

```python
print(-mean_mse)
```

### Step 11: Ridge Regression

```python
from sklearn.linear_model import Ridge

ridge = Ridge()
```

**Why?**

Creates a Ridge Regression model using L2 Regularization.

### Step 12: Ridge Hyperparameter Tuning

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

Tests different Alpha values and selects the best Alpha using Cross-Validation.

### Step 13: Lasso Regression

```python
from sklearn.linear_model import Lasso

lasso = Lasso(max_iter=10000)
```

**Why?**

Creates a Lasso Regression model using L1 Regularization.

`max_iter=10000` increases the maximum number of iterations available for convergence.

### Step 14: Lasso Hyperparameter Tuning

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

Tests different Alpha values and selects the best Lasso model.

`n_jobs=-1` uses available CPU cores.

### Step 15: Best Parameters

```python
print(ridge_regressor.best_params_)
print(ridge_regressor.best_score_)

print(lasso_regressor.best_params_)
print(lasso_regressor.best_score_)
```

**Why?**

- best_params_ → Best Alpha.
- best_score_ → Best Cross-Validation Score.

### Step 16: Prediction Using Lasso

```python
y_pred = lasso_regressor.predict(X_test)
```

**Why?**

Predicts house values using testing features.

### Step 17: Prediction Using Ridge

```python
y_pred = ridge_regressor.predict(X_test)
```

**Why?**

Predicts house values using the Ridge model.

### Step 18: Prediction Using Linear Regression

```python
y_pred = lin_reg.predict(X_test)
```

**Why?**

Predicts house values using the Linear Regression model.

## 17. Model Evaluation

Our project uses R² Score.

```python
from sklearn.metrics import r2_score

r2 = r2_score(y_test, y_pred)

print(r2)
```

### What is R² Score?

R² Score measures how well the model explains variation in the target values.

Generally:

- R² = 1 → Perfect predictions.
- R² = 0 → No improvement over predicting the test-set mean.
- R² < 0 → Worse than predicting the test-set mean.

A higher R² Score is generally better.

### Important Difference

| Metric | Better Value |
|---|---|
| MSE | Lower |
| RMSE | Lower |
| MAE | Lower |
| R² Score | Higher |

### Model Comparison

We compare three models:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression

All models should be evaluated on the same testing dataset.

## 18. Complete Machine Learning Workflow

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

## 19. Final Summary

### Project Information

| Item | Description |
|---|---|
| Project | California Housing Price Prediction |
| Dataset | California Housing |
| Problem Type | Regression |
| Total Records | 20,640 |
| Total Features | 8 |
| Target Column | Price |
| Algorithms | Linear, Ridge, Lasso |

### Techniques Used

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

### Important Python Functions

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

### 🎯 Final Conclusion

In this project, we built House Value Prediction models using the California Housing Dataset.

First, we loaded the dataset and created a Pandas DataFrame.

Then, we separated the Independent Features (X) and Dependent Feature (y).

We divided the data into training and testing datasets using Train-Test Split.

Next, we applied three regression algorithms:

1. Linear Regression – Basic Linear Model.
2. Ridge Regression – L2 Regularization.
3. Lasso Regression – L1 Regularization.

We used GridSearchCV to find the best Alpha for Ridge and Lasso.

Finally, we predicted house values on the testing data and evaluated model performance using R² Score.

**Thus, we completed a California Housing Price Prediction project using Linear Regression, Ridge Regression, and Lasso Regression.**

---

⭐ Learning Path: School Level → Statistics → Machine Learning → Python Code → Model Evaluation.