# 📘 Regression and Classification in Machine Learning

![Machine Learning](https://img.shields.io/badge/Topic-Machine_Learning-blue)
![Regression](https://img.shields.io/badge/Regression-Prediction_of_Numbers-green)
![Classification](https://img.shields.io/badge/Classification-Prediction_of_Categories-orange)
![Beginner](https://img.shields.io/badge/Level-Beginner-success)

## 🎯 1. What Is Machine Learning?

Let's understand Machine Learning with a simple example.

Imagine a school has five students.

We have information about how many hours they study and how many marks they receive in an examination.

| Student | Study Hours | Marks |
|---|---:|---:|
| A | 1 | 20 |
| B | 2 | 35 |
| C | 3 | 50 |
| D | 4 | 65 |
| E | 5 | 80 |

We give this information to a computer.

The computer studies the data and learns patterns.

Now, imagine a new student studies for 6 hours.

The computer tries to predict how many marks that student might receive.

This is the basic idea of Machine Learning.

**Machine Learning means allowing a computer to learn patterns from existing data and use those patterns to make predictions about new data.**

In Machine Learning, we commonly study two important prediction problems:

1. Regression
2. Classification

---

## 📈 2. What Is Regression?

Regression is a Supervised Machine Learning technique.

It is used to predict a continuous numerical value.

In simple words:

**If we want to predict a number, we use Regression.**

### 🏫 School Example

Imagine we want to predict a student's examination marks based on the number of hours they study.

| Study Hours | Marks |
|---|---:|
| 1 | 20 |
| 2 | 35 |
| 3 | 50 |
| 4 | 65 |
| 5 | 80 |

Now, if a new student studies for 6 hours, the model may predict approximately 95 marks.

The output is a number.

Therefore, this is a Regression problem.

### 🏠 Real-World Examples

- House Price Prediction
- Salary Prediction
- Temperature Prediction
- Sales Prediction
- Stock Demand Forecasting
- Delivery Time Prediction

### 🧠 Why Do We Use Regression?

We use Regression when we want to predict a numerical value.

For example:

- What is the price of a house?
- What will an employee's salary be?
- What will tomorrow's temperature be?
- How much will a company sell?

All these problems require numerical predictions.

---

## 🧮 3. Regression Formula

The formula for Simple Linear Regression is:

`y = mx + c`

Where:

- `x` = Input
- `y` = Predicted Output
- `m` = Slope
- `c` = Intercept

### Example

`Marks = 15 × Study Hours + 5`

If a student studies for 4 hours:

`Marks = 15 × 4 + 5`

`Marks = 65`

The model predicts 65 marks.

### Regression Graph

In Regression, we try to find a Best-Fit Line that represents the relationship between the input and output values.

We use this line to predict new numerical values.

---

## 📊 4. Common Regression Algorithms

| Algorithm | Purpose |
|---|---|
| Linear Regression | Predicts numbers using a linear relationship |
| Multiple Linear Regression | Uses multiple inputs to predict a number |
| Polynomial Regression | Learns curved relationships |
| Ridge Regression | Controls model complexity using L2 regularization |
| Lasso Regression | Uses L1 regularization and can make some coefficients zero |
| Decision Tree Regressor | Predicts numbers using tree-based rules |
| Random Forest Regressor | Combines multiple decision trees for predictions |

---

## 🏷️ 5. What Is Classification?

Classification is also a Supervised Machine Learning technique.

It is used to predict which category or class an input belongs to.

In simple words:

**If we want to predict a category, we use Classification.**

### 🏫 School Example

Imagine we want to predict whether a student will Pass or Fail based on examination marks.

| Student | Marks | Result |
|---|---:|---|
| A | 20 | Fail |
| B | 35 | Fail |
| C | 50 | Pass |
| D | 65 | Pass |
| E | 80 | Pass |

Now, imagine a new student receives 70 marks.

The model may predict Pass.

The output is a category.

Therefore, this is a Classification problem.

### 🧠 Real-World Examples

- Email: Spam / Not Spam
- Student: Pass / Fail
- Tumour: Malignant / Benign
- Loan: Approved / Rejected
- Customer: Will Buy / Will Not Buy
- Image: Cat / Dog

### Why Do We Use Classification?

We use Classification when we want to identify which category an observation belongs to.

---

## 🔢 6. Two Important Types of Classification

### A. Binary Classification

When a problem has only two classes, it is called Binary Classification.

Examples:

| Class 0 | Class 1 |
|---|---|
| Pass | Fail |
| Spam | Not Spam |
| Malignant | Benign |
| Yes | No |

### B. Multiclass Classification

When a problem has more than two classes, it is called Multiclass Classification.

Example: Fruit Classification.

| Input | Output |
|---|---|
| Fruit Image | Apple |
| Fruit Image | Banana |
| Fruit Image | Orange |
| Fruit Image | Mango |

There are four different categories.

Therefore, this is a Multiclass Classification problem.

---

## 🧮 7. Classification Formula – Sigmoid Function

In Binary Classification, Logistic Regression can calculate probabilities using the Sigmoid Function.

Formula:

`P = 1 / (1 + e^(-z))`

Where:

- `P` = Probability
- `e` = Mathematical Constant
- `z` = Linear Model Output

For example:

- Probability = 0.90 → Class 1
- Probability = 0.20 → Class 0

A threshold of 0.5 is commonly used by default.

| Probability | Prediction |
|---:|---|
| 0.90 | Class 1 |
| 0.70 | Class 1 |
| 0.40 | Class 0 |
| 0.10 | Class 0 |

Changing the threshold can change the predictions.

---

## ⚖️ 8. Regression vs Classification

This is one of the most important differences in Machine Learning.

| Feature | Regression | Classification |
|---|---|---|
| Purpose | Predict a number | Predict a category |
| Output | Continuous value | Class / Category |
| Example | House Price | House Type |
| Student Example | Marks | Pass / Fail |
| Algorithm | Linear Regression | Logistic Regression |
| Evaluation | MAE, MSE, RMSE, R² | Accuracy, Precision, Recall, F1 |
| Prediction | 450000 | Approved |

### Easy Trick to Remember

- Predicting a number → Regression
- Predicting a category → Classification

---

## 🧪 9. Python Example – Regression

Imagine we want to predict examination marks based on study hours.

```python
from sklearn.linear_model import LinearRegression
import numpy as np

# Input Features
X = np.array([[1], [2], [3], [4], [5]])

# Target Values
y = np.array([20, 35, 50, 65, 80])

# Create Model
model = LinearRegression()

# Train Model
model.fit(X, y)

# Prediction
prediction = model.predict([[6]])

print("Predicted Marks:", prediction)
```

### Code Explanation

1. `LinearRegression()` – Creates the Regression model.
2. `X` – Contains study hours.
3. `y` – Contains actual marks.
4. `fit()` – Learns from the existing data.
5. `predict()` – Predicts the marks for a new student.

Expected prediction: 95 marks.

---

## 🧪 10. Python Example – Classification

Imagine we want to predict whether a student will Pass or Fail based on marks.

```python
from sklearn.linear_model import LogisticRegression

# Input Features
X = [[20], [30], [40], [60], [70], [80]]

# Target Values
# 0 = Fail
# 1 = Pass
y = [0, 0, 0, 1, 1, 1]

# Create Model
model = LogisticRegression()

# Train Model
model.fit(X, y)

# Prediction
prediction = model.predict([[75]])

print("Predicted Result:", prediction)
```

### Code Explanation

1. `LogisticRegression()` – Creates the Classification model.
2. `X` – Contains student marks.
3. `y` – Contains Pass/Fail labels.
4. `fit()` – Learns from the existing examples.
5. `predict()` – Predicts the result for a new student.

Expected prediction: Class 1 (Pass).

These small examples are intended to demonstrate the concepts. They are not fully trained educational assessment systems.

---

## 📏 11. Regression Evaluation Metrics

We use evaluation metrics to understand how close the predicted numerical values are to the actual values.

### A. MAE – Mean Absolute Error

Calculates the average absolute difference between actual and predicted values.

A lower MAE generally indicates better predictions.

### B. MSE – Mean Squared Error

Squares the errors and calculates their average.

It gives larger errors a greater penalty.

### C. RMSE – Root Mean Squared Error

Calculates the square root of MSE.

It expresses prediction error in the same units as the target value.

### D. R² Score

Measures how much of the variation in the target is explained by the model.

- R² = 1 means a perfect fit.
- R² = 0 means performance equivalent to predicting the test-set mean baseline.
- R² can also be negative.

---

## 📊 12. Classification Evaluation Metrics

We use these metrics to understand the performance of a Classification model.

### A. Accuracy

Shows the percentage of all predictions that are correct.

### B. Precision

Out of all records predicted as a particular class, how many actually belong to that class?

### C. Recall

Out of all actual records belonging to a particular class, how many did the model correctly identify?

### D. F1 Score

Shows the balance between Precision and Recall.

### E. Confusion Matrix

Shows the correct and incorrect predictions in detail.

---

## 🧭 13. How to Identify the Problem?

When reading a problem statement, first identify the type of output we need.

| Problem Statement | Type |
|---|---|
| Predict House Price | Regression |
| Predict Student Marks | Regression |
| Predict Employee Salary | Regression |
| Predict Tomorrow's Temperature | Regression |
| Predict Spam or Not Spam | Classification |
| Predict Pass or Fail | Classification |
| Predict Tumour Category | Classification |
| Predict Fruit Type | Classification |

---

## 🏁 14. Final Summary

Regression and Classification are both Supervised Learning techniques.

### Regression

- Predicts numerical values.
- Examples: House Price, Salary, Marks.
- Common Algorithm: Linear Regression.
- Metrics: MAE, MSE, RMSE, R².

### Classification

- Predicts categories.
- Examples: Pass/Fail, Spam/Not Spam, Malignant/Benign.
- Common Algorithm: Logistic Regression.
- Metrics: Accuracy, Precision, Recall, F1 Score.

**Remember:**

If we want a number, we use Regression.

If we want a category, we use Classification.

That is the main difference between Regression and Classification.

---

## 💡 15. Interview Practice Questions

1. What is Machine Learning?
2. What is Supervised Learning?
3. What is Regression?
4. What is Classification?
5. What is the difference between Regression and Classification?
6. Give three real-world examples of Regression.
7. Give three real-world examples of Classification.
8. What is Binary Classification?
9. What is Multiclass Classification?
10. What is Linear Regression?
11. What is Logistic Regression?
12. What is the Sigmoid Function?
13. What is the difference between MAE and MSE?
14. What is R² Score?
15. What are Accuracy, Precision, Recall, and F1 Score?