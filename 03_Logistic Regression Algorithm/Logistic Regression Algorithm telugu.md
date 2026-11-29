# 🚀 Logistic Regression Algorithm (తెలుగులో)

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised%20Learning-blue)
![Algorithm](https://img.shields.io/badge/Algorithm-Logistic%20Regression-green)
![Type](https://img.shields.io/badge/Type-Classification-orange)
![Python](https://img.shields.io/badge/Python-3.x-yellow)

## 📚 1. Logistic Regression అంటే ఏమిటి?

**Logistic Regression అనేది Supervised Machine Learning Algorithm. ఇది Classification Problems పరిష్కరించడానికి ఉపయోగపడుతుంది.**

Classification అంటే ఇచ్చిన data ఆధారంగా ఒక విషయం ఏ category కి చెందుతుందో predict చేయడం.

ఉదాహరణలు:

- Email Spam లేదా Not Spam?
- Student Pass లేదా Fail?
- Customer Loan తీసుకుంటాడా లేదా?
- Tumor Benign లేదా Malignant?
- Customer Product కొనుగోలు చేస్తాడా లేదా?

### 🎓 చిన్న ఉదాహరణ

ఒక విద్యార్థి చదివిన గంటల ఆధారంగా అతను Pass అవుతాడా లేదా predict చేయాలి.

| Study Hours | Result |
|---|---|
| 1 | Fail |
| 2 | Fail |
| 3 | Fail |
| 4 | Pass |
| 5 | Pass |
| 6 | Pass |

ఇక్కడ మనకు రెండు categories ఉన్నాయి:

- `0` = Fail
- `1` = Pass

కొత్త విద్యార్థి 4.5 గంటలు చదివితే Pass అవుతాడా లేదా అని Logistic Regression predict చేస్తుంది.

---

## 🧠 2. Logistic Regression ఎందుకు ఉపయోగిస్తాము?

Linear Regression ఒక numerical value predict చేస్తుంది.

ఉదాహరణకు:

- House Price = ₹50,00,000
- Salary = ₹40,000
- Temperature = 35°C

కానీ మనకు Yes/No లేదా 0/1 లాంటి results కావాలంటే Classification Algorithm అవసరం.

అందుకే Logistic Regression ఉపయోగిస్తాము.

| Linear Regression | Logistic Regression |
|---|---|
| Regression | Classification |
| Numerical values predict చేస్తుంది | Class probabilities predict చేస్తుంది |
| Example: House Price | Example: Spam / Not Spam |
| Straight line model | Sigmoid function ఉపయోగిస్తుంది |

---

## 📈 3. Logistic Regression ఎలా పనిచేస్తుంది?

Logistic Regression మొదట Linear Regression లాంటి equation ఉపయోగించి ఒక score calculate చేస్తుంది.

తర్వాత ఆ score ను Sigmoid Function ద్వారా probability గా మారుస్తుంది.

### Step 1: Linear Equation

`z = b0 + b1x`

Multiple Features ఉంటే:

`z = b0 + b1x1 + b2x2 + ... + bnxn`

ఇక్కడ:

- `z` = Model calculate చేసిన score
- `b0` = Intercept
- `b1, b2` = Coefficients
- `x1, x2` = Input Features

### Step 2: Sigmoid Function

Sigmoid Function score ను 0 మరియు 1 మధ్య probability గా మారుస్తుంది.

`P = 1 / (1 + e^(-z))`

ఇక్కడ:

- `P` = Predicted Probability
- `e` = Mathematical constant
- `z` = Linear equation output

### Sigmoid Function ఉదాహరణ

| Probability | Meaning |
|---|---|
| 0.10 | 10% chance |
| 0.30 | 30% chance |
| 0.50 | 50% chance |
| 0.70 | 70% chance |
| 0.90 | 90% chance |

### Step 3: Classification Threshold

సాధారణంగా threshold `0.5` తీసుకుంటాము.

- Probability >= 0.5 అయితే Class `1`
- Probability < 0.5 అయితే Class `0`

ఉదాహరణ:

Model probability `0.85` ఇచ్చిందనుకుందాం.

అప్పుడు:

`0.85 >= 0.5`

కాబట్టి Prediction = `1` (Pass).

Model probability `0.25` ఇస్తే:

`0.25 < 0.5`

కాబట్టి Prediction = `0` (Fail).

---

## 📊 4. Sigmoid Curve

Sigmoid Function S-shaped curve ను తయారు చేస్తుంది.

దీని ముఖ్యమైన లక్షణాలు:

- Output ఎప్పుడూ 0 మరియు 1 మధ్య ఉంటుంది.
- Probability అర్థం చేసుకోవడానికి ఉపయోగపడుతుంది.
- Binary Classification లో ఎక్కువగా ఉపయోగిస్తారు.

---

## 🔍 5. Logistic Regression Types

### 1. Binary Logistic Regression

రెండు classes మాత్రమే ఉన్నప్పుడు ఉపయోగిస్తాము.

Examples:
- Pass / Fail
- Yes / No
- Spam / Not Spam

### 2. Multinomial Logistic Regression

రెండు కంటే ఎక్కువ classes ఉన్నప్పుడు ఉపయోగిస్తాము.

Examples:
- Apple / Banana / Orange
- Red / Green / Blue

### 3. Ordinal Logistic Regression

Classes కి ఒక natural order ఉన్నప్పుడు ఉపయోగిస్తారు.

Examples:
- Low / Medium / High
- Poor / Average / Good

---

## ⚙️ 6. Logistic Regression Workflow

1. Collect Dataset.
2. Identify Independent Features (`X`).
3. Identify Dependent Target (`y`).
4. Split data into Training and Testing sets.
5. Train Logistic Regression Model.
6. Predict Test Data.
7. Evaluate Model Performance.

---

## 💻 7. Python Implementation

### Step 1: Import Libraries

```python
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
```

### Step 2: Load Dataset

```python
df = load_breast_cancer()

X = pd.DataFrame(
    df.data,
    columns=df.feature_names
)

y = pd.Series(df.target, name="Target")

print(X.head())
print(y.head())
```

ఈ Dataset లో:

- `X` = Independent Features
- `y` = Target
- `0` = Malignant
- `1` = Benign

### Step 3: Split Dataset

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

**Explanation:**

- `test_size=0.2` అంటే 20% Testing Data.
- మిగిలిన 80% Training Data.
- `random_state=42` వల్ల reproducible split వస్తుంది.
- `stratify=y` వల్ల రెండు classes నిష్పత్తి train/test లో సుమారుగా నిలుస్తుంది.

### Step 4: Create Model

```python
model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic", LogisticRegression(max_iter=1000))
])
```

**Explanation:**

- `StandardScaler()` Features ను scale చేస్తుంది.
- `LogisticRegression()` Classification Model.
- `max_iter=1000` Model convergence కోసం iterations limit పెంచుతుంది.
- Pipeline వల్ల Scaling Training Data మీద మాత్రమే fit అవుతుంది.

### Step 5: Train Model

```python
model.fit(X_train, y_train)
```

`fit()` method ద్వారా Model Training Data నుండి patterns నేర్చుకుంటుంది.

### Step 6: Prediction

```python
y_pred = model.predict(X_test)

print(y_pred)
```

`predict()` method ద్వారా Model Test Data కి Classes predict చేస్తుంది.

### Step 7: Predict Probabilities

```python
y_prob = model.predict_proba(X_test)

print(y_prob[:5])
```

`predict_proba()` ప్రతి class కి probability ఇస్తుంది.

### Step 8: Model Evaluation

```python
print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))
```

---

## 📏 8. Evaluation Metrics

Classification Model ఎంత బాగా పనిచేస్తుందో తెలుసుకోవడానికి Evaluation Metrics ఉపయోగిస్తాము.

### 1. Accuracy

మొత్తం predictions లో ఎన్ని correct గా ఉన్నాయో తెలియజేస్తుంది.

`Accuracy = (TP + TN) / (TP + TN + FP + FN)`

### 2. Precision

Model Positive అని predict చేసిన వాటిలో నిజంగా Positive అయినవి ఎన్ని?

`Precision = TP / (TP + FP)`

### 3. Recall

నిజంగా Positive అయిన వాటిలో Model గుర్తించినవి ఎన్ని?

`Recall = TP / (TP + FN)`

### 4. F1 Score

Precision మరియు Recall మధ్య harmonic mean.

`F1 Score = 2 × (Precision × Recall) / (Precision + Recall)`

### 5. Confusion Matrix

| | Predicted Positive | Predicted Negative |
|---|---|---|
| Actual Positive | TP | FN |
| Actual Negative | FP | TN |

- TP = True Positive
- TN = True Negative
- FP = False Positive
- FN = False Negative

---

## ⚖️ 9. Linear Regression vs Logistic Regression

| Feature | Linear Regression | Logistic Regression |
|---|---|---|
| Type | Regression | Classification |
| Output | Numerical Value | Class Probability |
| Function | Linear Equation | Sigmoid Function (Binary) |
| Example | House Price | Spam Detection |
| Evaluation | MAE, MSE, R² | Accuracy, Precision, Recall, F1 |

---

## ✅ 10. Advantages

- Easy to understand.
- Simple to implement.
- Works well for many classification problems.
- Gives class probabilities.
- Fast to train on many small and medium-sized datasets.
- Model coefficients can help understand feature relationships.

## ❌ 11. Disadvantages

- Assumes a linear relationship between features and log-odds.
- May not perform well on complex non-linear data without feature engineering.
- Can be affected by multicollinearity.
- Sensitive to outliers.
- Class imbalance can make accuracy misleading.

---

## 🌍 12. Real-World Applications

1. Email Spam Detection.
2. Medical Disease Classification.
3. Loan Approval Prediction.
4. Customer Churn Prediction.
5. Fraud Detection.
6. Marketing Response Prediction.
7. Sentiment Classification.

---

## 🎯 13. Important Interview Questions

**1. What is Logistic Regression?**

Logistic Regression is a Supervised Machine Learning algorithm used for Classification problems.

**2. Is Logistic Regression a Regression or Classification algorithm?**

It is mainly used for Classification.

**3. What is the Sigmoid Function?**

It converts a model score into a probability between 0 and 1.

**4. What is the threshold in Logistic Regression?**

It is the cutoff probability used to assign a class. A common default is 0.5.

**5. What is Binary Logistic Regression?**

It is used when the target has two classes.

**6. What is Multinomial Logistic Regression?**

It is used for classification problems with more than two unordered classes.

**7. What is the difference between Linear and Logistic Regression?**

Linear Regression predicts numerical values, whereas Logistic Regression predicts class probabilities.

**8. What is the use of `predict_proba()`?**

It returns the predicted probability for each class.

**9. What is the use of `max_iter`?**

It sets the maximum number of iterations used by the solver.

**10. Why do we use StandardScaler?**

It brings features to comparable scales and can help the optimization process.

---

## 📝 14. Final Summary

- Logistic Regression is a Supervised Learning Algorithm.
- It is mainly used for Classification.
- It predicts probabilities.
- Sigmoid Function converts scores into probabilities for binary classification.
- Threshold converts probabilities into class predictions.
- It supports Binary, Multinomial, and Ordinal approaches.
- Accuracy, Precision, Recall, F1 Score are common evaluation metrics.

**Remember: Linear Regression predicts numbers, while Logistic Regression predicts classes using probabilities.**

⭐ Keep Learning Machine Learning! 🚀