# 🧬 Logistic Regression – Breast Cancer Classification

![Machine Learning](https://img.shields.io/badge/Machine_Learning-Supervised_Learning-blue)
![Algorithm](https://img.shields.io/badge/Algorithm-Logistic_Regression-green)
![Problem](https://img.shields.io/badge/Problem-Binary_Classification-orange)
![Python](https://img.shields.io/badge/Python-3.x-yellow)
![Scikit Learn](https://img.shields.io/badge/Library-Scikit--Learn-red)

## 📌 1. What Is This Project?

In this project, we use **Logistic Regression**, a Machine Learning algorithm, to classify breast cancer tumours.

Imagine that we already have information about many tumours, including their measurements and their correct diagnoses.

We give this historical information to a computer.

The computer studies the information and learns patterns.

After learning, we provide new tumour measurements. The computer predicts which category the tumour belongs to.

Our project has two categories:

| Target | Meaning |
|---|---|
| 0 | Malignant – Cancerous |
| 1 | Benign – Non-Cancerous |

**Important:** This is an educational Machine Learning project. Its predictions are not a substitute for medical diagnosis.

---

## 🎯 2. What Is Machine Learning?

Let's understand Machine Learning with a simple example.

Imagine a teacher has information about students' study hours and examination results.

| Study Hours | Result |
|---|---|
| 1 Hour | Fail |
| 2 Hours | Fail |
| 5 Hours | Pass |
| 8 Hours | Pass |

We give this information to a computer.

The computer studies the examples and learns patterns.

Now, imagine a new student studies for 6 hours.

The computer tries to predict whether that student will pass or fail.

This is the basic idea of Machine Learning.

**Machine Learning means allowing a computer to learn patterns from existing data and use those patterns to make predictions about new data.**

In our project:

- Input: Tumour measurements
- Output: Malignant or Benign
- Algorithm: Logistic Regression

---

## 🤖 3. What Is Logistic Regression?

Logistic Regression is a Supervised Machine Learning algorithm.

It is mainly used for classification problems.

Classification means predicting which category a particular observation belongs to.

### Examples

| Problem | Prediction |
|---|---|
| Email Classification | Spam / Not Spam |
| Student Result | Pass / Fail |
| Cancer Classification | Malignant / Benign |
| Loan Application | Approved / Rejected |

### How Does Logistic Regression Work?

Logistic Regression calculates a probability for an input.

For example:

- Probability = 0.90 means 90%.
- Probability = 0.20 means 20%.

It generally uses a threshold of 0.5 to decide the predicted class.

- Probability >= 0.5 means Class 1.
- Probability < 0.5 means Class 0.

In our dataset:

- 0 = Malignant
- 1 = Benign

### Logistic Regression Formula

First, we calculate a linear equation:

`z = b0 + b1x1 + b2x2 + ... + bnxn`

Then, we apply the Sigmoid Function:

`P = 1 / (1 + e^(-z))`

Where:

- `x` = Input Features
- `b` = Model Coefficients
- `z` = Linear Calculation
- `e` = Mathematical Constant
- `P` = Probability

The Sigmoid Function converts the result into a probability between 0 and 1.

---

## 📦 4. What Is a Dataset?

A dataset is a collection of information.

In this project, we use the built-in Breast Cancer Dataset provided by Scikit-Learn.

Dataset information:

- Total Records: 569
- Input Features: 30
- Target Classes: 2

Each record contains measurements related to a tumour.

### Some Features

- Mean Radius
- Mean Texture
- Mean Perimeter
- Mean Area
- Mean Smoothness
- Mean Compactness

The computer uses these measurements to learn classification patterns.

---

## 📚 5. Import Libraries and Load Dataset

```python
from sklearn.datasets import load_breast_cancer
import pandas as pd
```

### Why Do We Import These Libraries?

**Scikit-Learn:**

Provides Machine Learning algorithms and built-in datasets.

**Pandas:**

Helps us organize and manage data in table format.

### Load Dataset

```python
df = load_breast_cancer()
```

This code loads the built-in Breast Cancer Dataset.

The variable `df` stores the dataset information.

---

## 🔍 6. Independent Features (X)

```python
X = pd.DataFrame(
    df['data'],
    columns=df['feature_names']
)

print(X.head())
```

### What Are Independent Features?

Independent Features are the input values that we provide to a Machine Learning model.

In our project, they include:

- Tumour Radius
- Tumour Texture
- Tumour Perimeter
- Tumour Area
- Smoothness

There are 30 input features in this dataset.

### What Is `pd.DataFrame()`?

A DataFrame is a two-dimensional data structure containing rows and columns.

Think of it as an Excel spreadsheet.

### What Is `df['data']`?

It contains the numerical tumour measurements.

### What Is `df['feature_names']`?

It contains the names of the input features.

### What Is `head()`?

It displays the first five rows by default.

---

## 🎯 7. Dependent Feature (y)

```python
y = pd.Series(df['target'], name='Target')

print(y.head())
```

### What Is a Dependent Feature?

The dependent feature is the output that we want our model to predict.

In our project, the target values are:

| Target | Meaning |
|---|---|
| 0 | Malignant |
| 1 | Benign |

### What Is `pd.Series()`?

A Series is a one-dimensional data structure in Pandas.

Think of it as a single column in an Excel spreadsheet.

`df['target']` contains the correct diagnosis labels.

---

## 📊 8. Target Value Counts

```python
val_count = y.value_counts()
print(val_count)
```

### Why Do We Use `value_counts()`?

It counts how many times each unique target value appears.

In this dataset:

| Class | Records |
|---|---:|
| Malignant (0) | 212 |
| Benign (1) | 357 |
| Total | 569 |

### Why Should We Check the Counts?

It helps us understand the distribution of target classes.

For example, one class may have significantly more records than another.

This information is useful when selecting evaluation metrics and understanding model performance.

---

## ✂️ 9. Train-Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42,
    stratify=y
)
```

### What Is Train-Test Split?

Imagine preparing for an examination.

First, you practice using study materials.

After learning, you take a new examination to check your knowledge.

Machine Learning follows a similar idea.

We divide the dataset into two parts.

**Training Data:**

Used to teach the model.

**Testing Data:**

Used to check how well the model predicts unseen data.

### Parameter Explanation

**1. `X`**

Independent input features.

**2. `y`**

Dependent target labels.

**3. `test_size=0.33`**

Reserves 33% of the dataset for testing.

The remaining 67% is used for training.

**4. `random_state=42`**

Makes the random split reproducible when the code is run again with the same data and settings.

**5. `stratify=y`**

Attempts to preserve the original target-class proportions in both training and testing datasets.

---

## ⚖️ 10. What Is StandardScaler?

```python
from sklearn.preprocessing import StandardScaler
```

Our dataset contains features with different numerical scales.

For example:

| Feature | Values |
|---|---|
| Age | 20, 30, 40 |
| Salary | 20000, 30000, 40000 |

Salary values are much larger than age values.

StandardScaler helps standardize features so that they have comparable scales.

### Formula

`z = (x - mean) / standard_deviation`

Where:

- `x` = Original value
- `mean` = Average value
- `standard_deviation` = Measures how spread out the values are
- `z` = Standardized value

After standardization, each feature generally has:

- Mean approximately 0.
- Standard deviation approximately 1.

### Why Do We Use StandardScaler?

It helps Logistic Regression optimize its coefficients more effectively and makes regularization work more consistently across features.

---

## 🔗 11. What Is a Pipeline?

```python
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logistic', LogisticRegression(max_iter=5000))
])
```

A Pipeline connects multiple Machine Learning steps into one workflow.

Our Pipeline contains two steps.

**Step 1: StandardScaler**

Standardizes the input features.

**Step 2: Logistic Regression**

Learns patterns from the standardized data.

### Why Do We Use Pipeline?

- Connects multiple steps into one workflow.
- Applies the same preprocessing during training and prediction.
- Helps prevent data leakage during cross-validation.

---

## 🧠 12. Logistic Regression Model

```python
from sklearn.linear_model import LogisticRegression

LogisticRegression(max_iter=5000)
```

This creates the Logistic Regression model.

### What Is `max_iter=5000`?

During training, the model uses an optimization process to find suitable coefficients.

`max_iter=5000` allows the optimization process to perform up to 5,000 iterations.

It does not mean that the model always performs all 5,000 iterations. It may stop earlier when it converges.

---

## 🎛️ 13. What Is a Hyperparameter?

Hyperparameters are settings that we choose before or during model selection.

In Logistic Regression, `C` is an important hyperparameter.

```python
params = {
    'logistic__C': [0.01, 0.1, 1, 5, 10, 100]
}
```

### What Is C?

`C` controls the strength of regularization.

Regularization helps prevent the model from becoming unnecessarily complex.

| C Value | Regularization |
|---|---|
| 0.01 | Strong |
| 0.1 | Strong |
| 1 | Moderate |
| 10 | Weak |
| 100 | Very Weak |

Remember:

- Small C = Strong Regularization.
- Large C = Weak Regularization.

We do not know in advance which C value will give the best results.

Therefore, we test different C values.

---

## 🔎 14. What Is GridSearchCV?

```python
from sklearn.model_selection import GridSearchCV

model = GridSearchCV(
    pipeline,
    param_grid=params,
    scoring='f1',
    cv=5,
    n_jobs=-1
)
```

GridSearchCV automatically tests different hyperparameter combinations and selects the best configuration according to the chosen scoring metric.

### Parameter Explanation

**1. `pipeline`**

The complete workflow containing StandardScaler and Logistic Regression.

**2. `param_grid=params`**

The C values that we want to test.

**3. `scoring='f1'`**

Selects the best configuration based on F1 score.

**4. `cv=5`**

Uses 5-Fold Cross-Validation.

### What Is Cross-Validation?

We divide the training data into five groups.

During each round:

- Four groups are used for training.
- One group is used for validation.

The validation group changes in every round.

At the end, we calculate the average of the five validation scores.

### `n_jobs=-1`

Uses all available CPU cores for parallel processing where possible.

### How Many Fits Are Performed?

We have six C values.

Each C value is tested using five cross-validation folds.

`6 × 5 = 30 Fits`

Therefore, GridSearchCV performs 30 cross-validation fits.

---

## 🏋️ 15. Model Training

```python
model.fit(X_train, y_train)

print("Best Parameters:", model.best_params_)
print("Best Score:", model.best_score_)
```

### What Is `fit()`?

Fit means training the model using the supplied data.

Here:

- `X_train` = Training inputs.
- `y_train` = Correct training answers.

GridSearchCV tests all six C values and selects the best configuration.

### `best_params_`

Displays the best hyperparameter configuration.

Example:

```text
Best Parameters: {'logistic__C': 1}
```

This is only an illustrative result. Your actual output may be different.

### `best_score_`

Displays the average cross-validation F1 score for the best configuration.

---

## 🔮 16. Prediction

```python
y_pred = model.predict(X_test)
```

Now the model has completed training.

We provide the testing data to the model.

The model predicts the class for each testing record.

Example:

```text
[1, 0, 1, 1, 0, 1]
```

- 0 = Malignant
- 1 = Benign

We compare these predictions with the actual labels stored in `y_test`.

---

## 📈 17. Model Evaluation

Evaluation metrics help us understand how well our Machine Learning model performs.

```python
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
```

### A. Accuracy Score

```python
accuracy_score(y_test, y_pred)
```

Accuracy tells us how many predictions are correct out of all predictions.

Formula:

`Accuracy = Correct Predictions / Total Predictions`

Example:

If 95 out of 100 predictions are correct, accuracy is 95%.

### B. F1 Score

```python
f1_score(y_test, y_pred)
```

F1 score combines Precision and Recall.

Formula:

`F1 = 2 × (Precision × Recall) / (Precision + Recall)`

**Precision:**

Out of all records predicted as a particular class, how many actually belong to that class?

**Recall:**

Out of all actual records belonging to a particular class, how many did the model correctly identify?

### C. Confusion Matrix

```python
confusion_matrix(y_test, y_pred)
```

A Confusion Matrix shows the correct and incorrect predictions made by a classification model.

| Term | Meaning |
|---|---|
| TP | Actual 1, Predicted 1 |
| TN | Actual 0, Predicted 0 |
| FP | Actual 0, Predicted 1 |
| FN | Actual 1, Predicted 0 |

Understand these four terms:

- True Positive = Correct positive prediction.
- True Negative = Correct negative prediction.
- False Positive = Incorrect positive prediction.
- False Negative = Incorrect negative prediction.

### D. Classification Report

```python
classification_report(y_test, y_pred)
```

It displays detailed evaluation information for each class:

- Precision
- Recall
- F1-score
- Support

**Support:** Number of actual testing records belonging to each class.

**Macro Average:** Calculates the average across classes without considering their sizes.

**Weighted Average:** Calculates the average while considering the number of records in each class.

---

## 🧹 18. Why Should We Remove Repeated Code?

At the end of the original code, prediction and evaluation are performed again.

```python
y_pred = model.predict(X_test)

con_metric = confusion_matrix(y_test, y_pred)
print(con_metric)

acc = accuracy_score(y_test, y_pred)
print(acc)

print(classification_report(y_test, y_pred))
```

These calculations have already been performed in the previous evaluation section.

Therefore, repeating them is unnecessary.

We can predict once and calculate all required evaluation metrics using the same predictions.

---

## 🔄 19. Complete Machine Learning Workflow

1. Load Dataset.
2. Separate Independent Features (X).
3. Separate Dependent Feature (y).
4. Check Target Value Counts.
5. Perform Train-Test Split.
6. Apply StandardScaler.
7. Create Pipeline.
8. Define Hyperparameters.
9. Apply GridSearchCV.
10. Train the Model.
11. Predict Testing Data.
12. Evaluate the Model.

---

## 🎓 20. Important Concepts – Quick Revision

| Concept | Purpose |
|---|---|
| Dataset | Collection of existing information |
| X | Input features |
| y | Target labels |
| value_counts() | Counts target classes |
| Train-Test Split | Separates training and testing data |
| stratify | Preserves class proportions |
| StandardScaler | Standardizes features |
| Pipeline | Connects multiple steps |
| Logistic Regression | Classification algorithm |
| C | Controls regularization |
| GridSearchCV | Hyperparameter tuning |
| Cross-Validation | Evaluates different data splits |
| fit() | Trains the model |
| predict() | Predicts the output |
| Accuracy | Measures overall correctness |
| F1 Score | Balances Precision and Recall |
| Confusion Matrix | Shows correct and incorrect predictions |
| Classification Report | Provides detailed class evaluation |

---

## 🏁 21. Final Summary

In this project, we built a Logistic Regression classification workflow using the Breast Cancer Dataset.

First, we loaded the dataset and separated the independent features and dependent target.

Next, we divided the dataset into training and testing data.

We used StandardScaler to standardize the input features.

We created a Pipeline to connect StandardScaler and Logistic Regression.

Then, we used GridSearchCV to find the best C value through 5-Fold Cross-Validation.

Finally, we predicted the testing data and evaluated the model using Accuracy, F1 Score, Confusion Matrix, and Classification Report.

**Remember:**

Machine Learning is not simply about giving data to a computer.

It is about learning patterns from existing data, making predictions on new data, and evaluating how well those predictions perform.

That is the basic workflow of our Logistic Regression project.

---

## 💡 Practice Questions

1. What is Machine Learning?
2. Why do we use Logistic Regression?
3. What are Independent Features (X)?
4. What is a Dependent Feature (y)?
5. Why do we use `value_counts()`?
6. Why is Train-Test Split necessary?
7. What is the purpose of `stratify=y`?
8. What is StandardScaler?
9. Why do we use Pipeline?
10. What does C mean in Logistic Regression?
11. What is GridSearchCV?
12. What is 5-Fold Cross-Validation?
13. What is the difference between Accuracy and F1 Score?
14. What are TP, TN, FP, and FN in a Confusion Matrix?
15. What does Support mean in a Classification Report?