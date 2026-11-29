# 📘 Linear Regression Algorithm – Machine Learning

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised-blue?style=for-the-badge)
![Algorithm](https://img.shields.io/badge/Algorithm-Linear%20Regression-green?style=for-the-badge)
![Problem](https://img.shields.io/badge/Problem-Regression-orange?style=for-the-badge)
![Python](https://img.shields.io/badge/Language-Python-yellow?style=for-the-badge)

## 📌 1. What is Linear Regression?

**Linear Regression is a Supervised Machine Learning Algorithm used to predict a numerical value based on the relationship between input and output data.**

In simple words, it learns patterns from previously available data and uses those patterns to predict an output for new input data.

### 🎓 Simple Example

Suppose we have the following data about a student's study hours and marks.

| Study Hours (X) | Marks (Y) |
|---:|---:|
| 1 | 20 |
| 2 | 35 |
| 3 | 50 |
| 4 | 65 |
| 5 | 80 |

As study hours increase, marks also increase in this example.

Now, suppose a student studies for 6 hours.

We want to predict how many marks the student might get.

We can use Linear Regression for this numerical prediction.

## 🎯 2. Why Do We Use Linear Regression?

We use Linear Regression to predict numerical values by learning relationships from historical data.

### Real-World Examples

- 🏠 Predicting house prices based on house area.
- 💰 Predicting employee salaries based on experience.
- 📚 Predicting student marks based on study hours.
- 📈 Predicting future sales based on previous sales.
- 🌡️ Predicting temperature based on weather data.

## 📐 3. Linear Regression Formula

The general equation of Simple Linear Regression is:

\[
\hat{y} = b_0 + b_1x
\]

Where:

| Symbol | Meaning |
|---|---|
| \(x\) | Input Feature |
| \(\hat{y}\) | Predicted Output |
| \(b_0\) | Intercept |
| \(b_1\) | Slope / Coefficient |

### 🔹 What is an Intercept?

The intercept is the predicted output when the input value is zero.

### 🔹 What is a Slope?

The slope tells us how much the predicted output changes when the input increases by one unit.

### 🎓 Example

Suppose our equation is:

\[
y = 15x + 5
\]

Here:

- Slope = 15
- Intercept = 5

If a student studies for 6 hours:

\[
y = 15(6) + 5
\]

\[
y = 95
\]

The predicted marks are 95.

## 📈 4. What is a Best-Fit Line?

A dataset contains multiple data points.

The straight line that fits the data points as closely as possible is called the **Best-Fit Line**.

Linear Regression tries to find this line.

It uses the learned line to predict outputs for new input values.

## 📉 5. What is a Residual?

The difference between the actual value and the predicted value is called a Residual.

Formula:

\[
Residual = Actual - Predicted
\]

Example:

- Actual Marks = 80
- Predicted Marks = 75

\[
Residual = 80 - 75 = 5
\]

The prediction has an error of 5 marks.

## 🧮 6. What is the Least Squares Method?

Linear Regression commonly uses the Ordinary Least Squares (OLS) method to find the Best-Fit Line.

The process is:

1. Calculate the difference between actual and predicted values.
2. Square each residual.
3. Add all squared residuals.
4. Find the line that minimizes the total squared error.

Formula:

\[
SSE = \sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

SSE stands for **Sum of Squared Errors**.

## 🔍 7. Types of Linear Regression

### 1. Simple Linear Regression

Simple Linear Regression uses only one input feature to predict the output.

Example:

- Input: Study Hours
- Output: Student Marks

Formula:

\[
y = b_0 + b_1x
\]

### 2. Multiple Linear Regression

Multiple Linear Regression uses two or more input features to predict the output.

Example: House Price Prediction.

Features can include:

- House Area
- Number of Bedrooms
- House Age
- Location

Formula:

\[
y = b_0+b_1x_1+b_2x_2+\cdots+b_nx_n
\]

## ⚙️ 8. Linear Regression Workflow

A typical Linear Regression workflow follows these steps:

1. 📥 **Data Collection:** Collect the required dataset.
2. 🧹 **Data Preprocessing:** Clean and prepare the data.
3. 🎯 **Feature Selection:** Identify input features and target variables.
4. ✂️ **Train-Test Split:** Divide the dataset into training and testing sets.
5. 🧠 **Model Creation:** Create the Linear Regression model.
6. 📚 **Model Training:** Train the model using `fit()`.
7. 🔮 **Prediction:** Predict new outputs using `predict()`.
8. 📊 **Evaluation:** Evaluate the model using suitable metrics.

## 💻 9. Python Implementation

### Problem Statement

Predict a student's marks based on the number of hours studied.

### Step 1: Import Libraries

```python
import numpy as np
from sklearn.linear_model import LinearRegression
```

### Step 2: Create Input Data

```python
X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5]
])
```

This represents the number of hours studied.

### Step 3: Create Target Data

```python
y = np.array([20, 35, 50, 65, 80])
```

This represents the marks obtained by the student.

### Step 4: Create Model

```python
model = LinearRegression()
```

We create a Linear Regression model.

### Step 5: Train Model

```python
model.fit(X, y)
```

What does `fit()` do?

- Examines the input and output data.
- Learns the linear relationship between them.
- Finds the coefficients required for the Best-Fit Line.

### Step 6: Make Prediction

```python
prediction = model.predict([[6]])
```

We ask the model to predict the marks for a student who studies for 6 hours.

### Step 7: Print Prediction

```python
print("Predicted Marks:", prediction)
```

### ✅ Complete Python Code

```python
import numpy as np
from sklearn.linear_model import LinearRegression

# Input Feature
X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5]
])

# Target Variable
y = np.array([20, 35, 50, 65, 80])

# Create Model
model = LinearRegression()

# Train Model
model.fit(X, y)

# Prediction
prediction = model.predict([[6]])

print("Predicted Marks:", prediction)

# Model Parameters
print("Intercept:", model.intercept_)
print("Slope:", model.coef_)
```

### ✅ Expected Output

```text
Predicted Marks: [95.]
Intercept: 5.0
Slope: [15.]
```

The model has learned the equation:

\[
y = 5 + 15x
\]

For 6 study hours:

\[
y = 5 + 15(6) = 95
\]

## 📊 10. Model Evaluation Metrics

Evaluation metrics help us understand how well the model predicts values.

| Metric | Description |
|---|---|
| MAE | Average of absolute errors |
| MSE | Average of squared errors |
| RMSE | Square root of MSE |
| R² Score | Measures how much target variation the model explains |

### MAE – Mean Absolute Error

It calculates the average absolute difference between actual and predicted values.

\[
MAE = \frac{1}{n}\sum |y_i-\hat{y}_i|
\]

### MSE – Mean Squared Error

It calculates the average of squared prediction errors.

\[
MSE = \frac{1}{n}\sum (y_i-\hat{y}_i)^2
\]

### RMSE – Root Mean Squared Error

It is the square root of MSE.

\[
RMSE = \sqrt{MSE}
\]

### R² Score

It indicates how much of the variation in the target variable is explained by the model.

- 1 = Perfect fit
- 0 = Equivalent to predicting the test-set mean
- Less than 0 = Can perform worse than that baseline

## ⚖️ 11. Advantages of Linear Regression

- ✅ Easy to understand and implement.
- ✅ Fast training for many datasets.
- ✅ Useful for numerical predictions.
- ✅ Model results are relatively easy to interpret.
- ✅ Can be used as a baseline model.

## ⚠️ 12. Disadvantages of Linear Regression

- ❌ May not capture non-linear relationships.
- ❌ Sensitive to outliers.
- ❌ Feature selection is important.
- ❌ Performance may suffer when assumptions are violated.
- ❌ High multicollinearity can make coefficients difficult to interpret.

## 📌 13. Assumptions of Linear Regression

1. **Linearity:** There should be a linear relationship between input features and the target.
2. **Independence:** Observations should be independent.
3. **Homoscedasticity:** Residual variance should be approximately constant.
4. **Normality of Residuals:** Residuals being approximately normally distributed is useful for statistical inference.
5. **No Perfect Multicollinearity:** In Multiple Linear Regression, input features should not have perfect linear relationships with each other.

## 🔄 14. Linear Regression vs Logistic Regression

| Linear Regression | Logistic Regression |
|---|---|
| Regression Algorithm | Classification Algorithm |
| Predicts numerical values | Predicts classes |
| Continuous output | Categorical output |
| House Price Prediction | Spam Detection |
| MAE, MSE, RMSE, R² | Accuracy, Precision, Recall, F1 |

## 🌍 15. Real-World Applications

- 🏠 House Price Prediction
- 💰 Salary Prediction
- 📚 Student Marks Prediction
- 📈 Sales Forecasting
- 🌡️ Temperature Prediction
- 🚗 Vehicle Price Prediction
- 📦 Demand Forecasting

## 🎤 16. Interview Questions

1. What is Linear Regression?
2. Why do we use Linear Regression?
3. What is Supervised Learning?
4. What is Simple Linear Regression?
5. What is Multiple Linear Regression?
6. What is a Best-Fit Line?
7. What is an Intercept?
8. What is a Slope?
9. What is a Residual?
10. What is the Least Squares Method?
11. What is SSE?
12. What is the difference between MAE and MSE?
13. What is RMSE?
14. What is R² Score?
15. What are the assumptions of Linear Regression?
16. What is Multicollinearity?
17. What is the difference between Linear Regression and Logistic Regression?
18. What is the difference between `fit()` and `predict()`?

## 📝 17. Final Summary

**Linear Regression is a Supervised Machine Learning Algorithm that learns a linear relationship from historical data and predicts a numerical output for new input data.**

| Concept | Meaning |
|---|---|
| Algorithm | Linear Regression |
| Learning Type | Supervised Learning |
| Problem Type | Regression |
| Input | Independent Features (X) |
| Output | Dependent Variable (Y) |
| Formula | ŷ = b₀ + b₁x |
| Best-Fit Method | Least Squares |
| Evaluation | MAE, MSE, RMSE, R² |

### ⭐ Remember

- Regression → Predicts Numbers.
- Classification → Predicts Categories.
- Linear Regression → Finds the Best-Fit Line.
- `fit()` → Trains the Model.
- `predict()` → Predicts the Output.

**This is the basic concept and Python implementation of the Linear Regression Algorithm.**