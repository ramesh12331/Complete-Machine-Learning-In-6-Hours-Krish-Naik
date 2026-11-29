# 🧬 Logistic Regression – Breast Cancer Classification

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised-blue)
![Algorithm](https://img.shields.io/badge/Algorithm-Logistic%20Regression-green)
![Problem](https://img.shields.io/badge/Problem-Binary%20Classification-orange)
![Python](https://img.shields.io/badge/Python-3.x-yellow)
![Scikit Learn](https://img.shields.io/badge/Library-Scikit--Learn-red)

## 📚 Table of Contents

- [1. What is Logistic Regression?](#1-what-is-logistic-regression)
- [2. Why Do We Use Logistic Regression?](#2-why-do-we-use-logistic-regression)
- [3. Definition](#3-definition)
- [4. School Level Explanation](#4-school-level-explanation)
- [5. Real-World Example](#5-real-world-example)
- [6. Statistical Level Explanation](#6-statistical-level-explanation)
- [7. Important Formulas](#7-important-formulas)
- [8. Machine Learning Level Explanation](#8-machine-learning-level-explanation)
- [9. Breast Cancer Dataset](#9-breast-cancer-dataset)
- [10. Techniques Used](#10-techniques-used)
- [11. Python Code Explanation](#11-python-code-explanation)
- [12. Model Evaluation](#12-model-evaluation)
- [13. Complete Machine Learning Workflow](#13-complete-machine-learning-workflow)
- [14. Final Summary](#14-final-summary)

---

## 1. What is Logistic Regression?

**Logistic Regression is a Supervised Machine Learning Classification Algorithm.**

It predicts which category or class an observation belongs to based on its input features.

Examples:

- Is a patient suffering from cancer?
- Is an email Spam or Not Spam?
- Will a student Pass or Fail?
- Is a transaction Fraud or Not Fraud?

Logistic Regression is commonly used to solve these classification problems.

**Important Difference:**

- Linear Regression → Predicts numerical values.
- Logistic Regression → Predicts class probabilities and classes.

## 2. Why Do We Use Logistic Regression?

Suppose we have a Breast Cancer patient dataset.

Each patient has different medical measurements.

Examples:

- Radius Mean
- Texture Mean
- Perimeter Mean
- Area Mean
- Smoothness Mean

Using these features, we want to predict whether a tumor is Malignant or Benign.

There are two classes:

- 0 → Malignant
- 1 → Benign

Therefore, this is a Binary Classification Problem.

**Why use Logistic Regression?**

1. To classify observations into two classes.
2. To calculate class probabilities.
3. To solve medical classification problems.
4. To understand the relationship between features and predictions.
5. To control overfitting using regularization.

## 3. Definition

**Logistic Regression is a supervised machine learning algorithm used to predict the probability of a categorical outcome, usually a binary outcome.**

In simple words:

It takes input features, calculates the probability of an observation belonging to a particular class, and predicts the class using a decision threshold.

## 4. School Level Explanation

Let's understand Logistic Regression using a simple example.

Suppose we want to predict whether a student will Pass or Fail based on examination marks.

| Student | Marks | Result |
|---|---:|---|
| A | 20 | Fail |
| B | 35 | Fail |
| C | 50 | Pass |
| D | 70 | Pass |
| E | 90 | Pass |

Here:

- Input (X) = Marks
- Output (Y) = Pass or Fail

Now, suppose a new student scores 65 marks.

We want to predict whether the student will Pass or Fail.

This is a Binary Classification Problem.

### How Does Logistic Regression Work?

First, the model takes input data.

Then, it calculates a probability.

Example:

| Student | Pass Probability | Prediction |
|---|---:|---|
| A | 0.20 | Fail |
| B | 0.40 | Fail |
| C | 0.60 | Pass |
| D | 0.85 | Pass |

Here, 0.5 is the default decision threshold.

- Probability less than 0.5 → Class 0
- Probability greater than or equal to 0.5 → Class 1

If the probability is at least 0.5, the model predicts Pass.

## 5. Real-World Example

### 🏥 Breast Cancer Classification

Suppose a hospital has medical records of 100 patients.

Each patient has different medical measurements.

Our goal is to predict whether the patient's tumor is Malignant or Benign.

| Patient | Radius | Area | Prediction |
|---|---:|---:|---|
| P1 | 15.2 | 700 | Malignant |
| P2 | 10.5 | 350 | Benign |
| P3 | 18.3 | 950 | Malignant |
| P4 | 11.2 | 400 | Benign |

This is an illustrative example, not actual output from the trained model.

**Important:** Machine Learning predictions are not a replacement for professional medical diagnosis.

## 6. Statistical Level Explanation

From a statistical perspective, Logistic Regression models the relationship between a dependent variable and one or more independent variables.

The dependent variable is categorical.

For example:

- Y = 0 or 1
- X = Input Features

### What is Probability?

Probability tells us how likely an event is to happen.

Its value always lies between 0 and 1.

| Probability | Meaning |
|---|---|
| 0 | Event will not happen |
| 0.25 | 25% Chance |
| 0.50 | 50% Chance |
| 0.75 | 75% Chance |
| 1 | Event will definitely happen |

### What are Odds?

Odds represent the ratio of the probability that an event happens to the probability that it does not happen.

Formula:

`Odds = p / (1 - p)`

Example:

Probability = 0.8

Odds = 0.8 / (1 - 0.8)

Odds = 4

The odds are 4:1.

### What are Log Odds?

The natural logarithm of odds is called Log Odds or Logit.

`Logit(p) = ln(p / (1 - p))`

Logistic Regression models log odds as a linear combination of input features.

## 7. Important Formulas

### Formula 1: Linear Combination

`z = b0 + b1x1 + b2x2 + ... + bnxn`

Where:

- z = Linear combination
- b0 = Intercept
- b1, b2 = Model coefficients
- x1, x2 = Input features

### Formula 2: Sigmoid Function

`P = 1 / (1 + e^(-z))`

The Sigmoid Function converts the linear output into a probability between 0 and 1.

<details>
<summary>📈 How Does the Sigmoid Function Work?</summary>

| z | Sigmoid Output |
|---:|---:|
| -5 | 0.0067 |
| -2 | 0.1192 |
| 0 | 0.5000 |
| 2 | 0.8808 |
| 5 | 0.9933 |

The output always lies between 0 and 1.

</details>

### Formula 3: Decision Boundary

`If P >= 0.5 → Class 1`

`If P < 0.5 → Class 0`

This is the default threshold. It can be adjusted depending on the application.

### Formula 4: StandardScaler

`Z = (X - Mean) / Standard Deviation`

This formula transforms features to a similar scale.

### Formula 5: Regularization

Regularization controls model complexity.

L2 Regularization objective:

`Loss = Log Loss + (1 / 2C) × Σ(w²)`

Scikit-learn LogisticRegression uses L2 regularization by default.

## 8. Machine Learning Level Explanation

Logistic Regression works through the following steps:

1. Takes training data.
2. Uses input features.
3. Learns coefficients for the features.
4. Calculates a linear combination.
5. Applies the Sigmoid Function.
6. Calculates class probabilities.
7. Predicts classes using a decision threshold.
8. Optimizes the model by minimizing a loss function.

### Training Objective

Logistic Regression generally minimizes Log Loss, also called Binary Cross-Entropy.

`Log Loss = -[y log(p) + (1-y) log(1-p)]`

Where:

- y = Actual class
- p = Predicted probability

## 9. Breast Cancer Dataset

In this project, we use the built-in Breast Cancer Wisconsin dataset from Scikit-learn.

```python
from sklearn.datasets import load_breast_cancer

df = load_breast_cancer()
```

### Dataset Information

| Description | Value |
|---|---:|
| Total Records | 569 |
| Total Features | 30 |
| Target Classes | 2 |
| Problem Type | Binary Classification |

### Target Classes

```python
0 = Malignant
1 = Benign
```

- Malignant → Cancerous tumor
- Benign → Non-cancerous tumor

## 10. Techniques Used

### 1. Train-Test Split

Divides the dataset into two parts.

- Training Data → 67%
- Testing Data → 33%

```python
train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42,
    stratify=y
)
```

**Why?**

Training data is used to teach the model.

Testing data is used to evaluate how well the model performs on unseen data.

### 2. Stratified Sampling

Maintains approximately the same class proportions in the training and testing datasets.

```python
stratify=y
```

**Why?**

It helps preserve the representation of both classes in the training and testing datasets, especially when class counts are unequal.

### 3. StandardScaler

Transforms features to a standard scale.

```python
StandardScaler()
```

Formula:

`Z = (X - Mean) / Standard Deviation`

**Why?**

The Breast Cancer dataset contains features with different measurement scales.

For example:

- Radius values may be relatively small.
- Area values may be relatively large.

Scaling helps Logistic Regression train more efficiently and reliably.

### 4. Pipeline

Combines StandardScaler and Logistic Regression into a single workflow.

```python
Pipeline([
    ('scaler', StandardScaler()),
    ('logistic', LogisticRegression(max_iter=5000))
])
```

**Why?**

- Helps prevent data leakage.
- Fits the scaler only on training data.
- Applies the same scaling parameters to testing data.
- Makes the workflow cleaner.

### 5. GridSearchCV

Used to find the best hyperparameter.

```python
params = {
    'logistic__C': [0.01, 0.1, 1, 5, 10, 100]
}
```

**What is C?**

C controls regularization strength.

- Smaller C → Stronger Regularization.
- Larger C → Weaker Regularization.

```python
GridSearchCV(
    pipeline,
    param_grid=params,
    scoring='f1',
    cv=5,
    n_jobs=-1
)
```

**Why?**

GridSearchCV tests different C values and selects the model with the best cross-validation F1 Score.

### 6. 5-Fold Cross-Validation

Divides the training dataset into five equal folds.

<details>
<summary>🔄 Example of 5-Fold Cross-Validation</summary>

| Iteration | Training Folds | Validation Fold |
|---|---|---|
| 1 | 2, 3, 4, 5 | 1 |
| 2 | 1, 3, 4, 5 | 2 |
| 3 | 1, 2, 4, 5 | 3 |
| 4 | 1, 2, 3, 5 | 4 |
| 5 | 1, 2, 3, 4 | 5 |

Each fold is used once as validation data.

</details>

## 11. Python Code Explanation

### Step 1: Import Libraries

```python
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)
```

**Why?**

We import the required functions for dataset loading, data splitting, feature scaling, model building, hyperparameter tuning, and model evaluation.

### Step 2: Load Dataset

```python
df = load_breast_cancer()

print(df.DESCR[:500])
```

**Why?**

Loads the Breast Cancer dataset from Scikit-learn.

`df.DESCR` displays the dataset description.

### Step 3: Create Independent Features (X)

```python
X = pd.DataFrame(
    df['data'],
    columns=df['feature_names']
)

print(X.head())
print(X.shape)
```

**Why?**

Independent features are the input variables given to the model.

This dataset contains 30 input features.

- `X.head()` displays the first five records.
- `X.shape` displays the number of rows and columns.

### Step 4: Create Dependent Feature (y)

```python
y = pd.Series(
    df['target'],
    name='Target'
)
```

**Why?**

The dependent feature is the output that the model needs to predict.

In this project:

- 0 = Malignant
- 1 = Benign

### Step 5: Check Target Value Counts

```python
val_count = y.value_counts()

print(val_count)
```

**Why?**

Counts how many records belong to each target class.

It helps us understand whether the dataset has class imbalance.

### Step 6: Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42,
    stratify=y
)
```

**Why?**

Divides the dataset into training and testing data.

- `test_size=0.33` → 33% testing data.
- `random_state=42` → Reproducible splitting.
- `stratify=y` → Maintains class proportions.

### Step 7: Create Pipeline

```python
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logistic', LogisticRegression(max_iter=5000))
])
```

**Why?**

First, StandardScaler transforms the features.

Then, the scaled features are passed to Logistic Regression.

`max_iter=5000` allows the model up to 5000 iterations to converge.

### Step 8: Hyperparameter Tuning

```python
params = {
    'logistic__C': [0.01, 0.1, 1, 5, 10, 100]
}

model = GridSearchCV(
    pipeline,
    param_grid=params,
    scoring='f1',
    cv=5,
    n_jobs=-1
)
```

**Why?**

GridSearchCV finds the best C value.

- `logistic__C` → C parameter of the Logistic Regression pipeline step.
- `scoring='f1'` → Selects based on F1 Score.
- `cv=5` → Uses 5-Fold Cross-Validation.
- `n_jobs=-1` → Uses available CPU cores.

**Important:** Since class 1 is Benign, the default binary F1 scoring optimizes the F1 Score for the Benign class.

### Step 9: Model Training

```python
model.fit(X_train, y_train)

print(model.best_params_)
print(model.best_score_)
```

**Why?**

Trains the pipeline and tests the candidate C values through cross-validation.

It returns:

- Best Hyperparameters.
- Best Cross-Validation F1 Score.

### Step 10: Model Prediction

```python
y_pred = model.predict(X_test)

print(y_pred)
```

**Why?**

Uses the trained model to predict the target classes for testing features.

### Step 11: Model Evaluation

**1. Accuracy Score**

```python
accuracy = accuracy_score(y_test, y_pred)
```

Accuracy measures the percentage of correct predictions.

`Accuracy = Correct Predictions / Total Predictions`

**2. F1 Score**

```python
f1 = f1_score(y_test, y_pred)
```

F1 Score is the harmonic mean of Precision and Recall.

`F1 = 2 × (Precision × Recall) / (Precision + Recall)`

**3. Confusion Matrix**

```python
con_metric = confusion_matrix(y_test, y_pred)
```

For binary classification, with class 1 as the positive class:

| | Predicted 0 | Predicted 1 |
|---|---|---|
| Actual 0 | True Negative | False Positive |
| Actual 1 | False Negative | True Positive |

**4. Classification Report**

```python
print(classification_report(
    y_test,
    y_pred,
    target_names=df['target_names']
))
```

Displays:

- Precision
- Recall
- F1 Score
- Support

**Medical Important Note:**

In this dataset, class 0 represents Malignant and class 1 represents Benign.

The default F1 Score therefore evaluates class 1 (Benign) as the positive class.

If the main objective is to optimize detection of Malignant tumors, use an appropriate scoring strategy such as `pos_label=0` or a suitable macro/recall-based scorer. Medical applications should pay particular attention to malignant-class recall and false negatives.

## 12. Model Evaluation

| Metric | Meaning |
|---|---|
| Accuracy | Percentage of correct predictions |
| Precision | How many predicted positives are actually positive |
| Recall | How many actual positives are correctly identified |
| F1 Score | Harmonic mean of Precision and Recall |
| Confusion Matrix | Shows correct and incorrect classifications |

## 13. Complete Machine Learning Workflow

```text
        Load Dataset
             |
             v
       Separate X and y
             |
             v
      Check Target Counts
             |
             v
       Train-Test Split
             |
             v
        Create Pipeline
             |
             v
        StandardScaler
             |
             v
     Logistic Regression
             |
             v
         GridSearchCV
             |
             v
    5-Fold Cross-Validation
             |
             v
        Model Training
             |
             v
          Prediction
             |
             v
       Model Evaluation
             |
             v
        Final Results
```

## 14. Final Summary

### Project Information

| Item | Description |
|---|---|
| Project | Breast Cancer Classification |
| Dataset | Breast Cancer Wisconsin |
| Algorithm | Logistic Regression |
| Problem Type | Binary Classification |
| Total Records | 569 |
| Total Features | 30 |
| Target Column | Target |
| Class 0 | Malignant |
| Class 1 | Benign |

### Techniques Used

1. Train-Test Split
2. Stratified Sampling
3. StandardScaler
4. Pipeline
5. GridSearchCV
6. 5-Fold Cross-Validation
7. Model Evaluation

### Important Python Functions

1. `load_breast_cancer()`
2. `train_test_split()`
3. `StandardScaler()`
4. `Pipeline()`
5. `LogisticRegression()`
6. `GridSearchCV()`
7. `model.fit()`
8. `model.predict()`
9. `accuracy_score()`
10. `f1_score()`
11. `confusion_matrix()`
12. `classification_report()`

### 🎯 Final Conclusion

In this project, we built a Logistic Regression classification model using the Breast Cancer Wisconsin dataset.

First, we loaded the dataset and separated the Independent Features (X) and Dependent Feature (y).

Next, we divided the data into training and testing datasets using Train-Test Split.

We applied StandardScaler and combined it with Logistic Regression using Pipeline.

Then, we used GridSearchCV and 5-Fold Cross-Validation to identify the best C hyperparameter.

Finally, we predicted the testing data and evaluated the model using Accuracy Score, F1 Score, Confusion Matrix, and Classification Report.

**Thus, we successfully completed a Binary Classification Machine Learning project using Logistic Regression.**

---

⭐ **Learning Path:** School Level → Statistical Level → Machine Learning Level → Python Implementation → Model Evaluation.
