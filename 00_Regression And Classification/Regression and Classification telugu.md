# 📘 Regression and Classification in Machine Learning

![Machine Learning](https://img.shields.io/badge/Topic-Machine_Learning-blue)
![Regression](https://img.shields.io/badge/Regression-Prediction_of_Numbers-green)
![Classification](https://img.shields.io/badge/Classification-Prediction_of_Categories-orange)
![Beginner](https://img.shields.io/badge/Level-Beginner-success)

## 🎯 1. Machine Learning అంటే ఏమిటి?

ముందుగా ఒక చిన్న Example చూద్దాం.

ఒక School లో 5 Students ఉన్నారని అనుకుందాం.

వాళ్లు రోజుకు ఎన్ని గంటలు చదువుతున్నారు మరియు Exam లో ఎన్ని Marks తెచ్చుకున్నారు అనే సమాచారం మన దగ్గర ఉంది.

| Student | Study Hours | Marks |
|---|---:|---:|
| A | 1 | 20 |
| B | 2 | 35 |
| C | 3 | 50 |
| D | 4 | 65 |
| E | 5 | 80 |

ఈ Data ని Computer కి ఇస్తాము.

Computer ఈ Data లో ఉన్న Patterns ని నేర్చుకుంటుంది.

ఇప్పుడు కొత్త Student రోజుకు 6 Hours చదివితే ఎన్ని Marks వస్తాయో Predict చేయడానికి ప్రయత్నిస్తుంది.

ఇదే Machine Learning యొక్క Basic Idea.

**Machine Learning అంటే Existing Data నుండి Computer Patterns నేర్చుకొని, కొత్త Data పై Predictions చేయడం.**

Machine Learning లో మనం ప్రధానంగా రెండు ముఖ్యమైన Prediction Problems నేర్చుకుంటాము.

1. Regression
2. Classification

---

## 📈 2. Regression అంటే ఏమిటి?

Regression అనేది ఒక Supervised Machine Learning Technique.

ఇది ఒక Continuous Numerical Value ని Predict చేయడానికి ఉపయోగిస్తాము.

సులభంగా చెప్పాలంటే:

**మనకు ఒక Number కావాలంటే Regression ఉపయోగిస్తాము.**

### 🏫 School Example

ఒక Student ఎన్ని గంటలు చదివాడు అనే Input ఆధారంగా ఎన్ని Marks వస్తాయో Predict చేయాలి.

| Study Hours | Marks |
|---|---:|
| 1 | 20 |
| 2 | 35 |
| 3 | 50 |
| 4 | 65 |
| 5 | 80 |

ఇప్పుడు కొత్త Student 6 Hours చదివితే Model సుమారుగా 95 Marks Predict చేయవచ్చు.

ఇక్కడ Output ఒక Number.

అందుకే ఇది Regression Problem.

### 🏠 Real-World Examples

- House Price Prediction
- Salary Prediction
- Temperature Prediction
- Sales Prediction
- Stock Demand Forecasting
- Delivery Time Prediction

### 🧠 Regression ఎందుకు ఉపయోగిస్తాము?

మనకు ఒక Numerical Value ముందుగా తెలుసుకోవాలి అనుకున్నప్పుడు Regression ఉపయోగిస్తాము.

ఉదాహరణకు:

- House Price ఎంత?
- Salary ఎంత?
- Tomorrow Temperature ఎంత?
- Company Sales ఎంత?

ఇవన్నీ Numerical Predictions.

---

## 🧮 3. Regression Formula

Simple Linear Regression యొక్క Formula:

`y = mx + c`

ఇక్కడ:

- `x` = Input
- `y` = Predicted Output
- `m` = Slope
- `c` = Intercept

### Example

`Marks = 15 × Study Hours + 5`

ఒక Student 4 Hours చదివితే:

`Marks = 15 × 4 + 5`

`Marks = 65`

అంటే Model Predict చేసిన Marks = 65.

### Regression Graph

Regression లో మనం Data Points కి దగ్గరగా ఉండే Best-Fit Line కనుగొనడానికి ప్రయత్నిస్తాము.

ఆ Line ఆధారంగా కొత్త Numerical Values Predict చేస్తాము.

---

## 📊 4. Regression లో ఉపయోగించే ముఖ్యమైన Algorithms

| Algorithm | Purpose |
|---|---|
| Linear Regression | Straight-line relationship ద్వారా Number Predict చేయడం |
| Multiple Linear Regression | Multiple Inputs ఉపయోగించి Number Predict చేయడం |
| Polynomial Regression | Curved Relationships నేర్చుకోవడం |
| Ridge Regression | L2 Regularization తో Model Complexity Control చేయడం |
| Lasso Regression | L1 Regularization తో కొన్ని Coefficients ని Zero చేయగలగడం |
| Decision Tree Regressor | Tree Rules ఉపయోగించి Number Predict చేయడం |
| Random Forest Regressor | Multiple Decision Trees ద్వారా Prediction చేయడం |

---

## 🏷️ 5. Classification అంటే ఏమిటి?

Classification కూడా ఒక Supervised Machine Learning Technique.

ఇది ఒక Input ఏ Category లేదా Class కి చెందుతుందో Predict చేయడానికి ఉపయోగిస్తాము.

సులభంగా చెప్పాలంటే:

**మనకు ఒక Category కావాలంటే Classification ఉపయోగిస్తాము.**

### 🏫 School Example

ఒక Student Exam Marks ఆధారంగా Pass లేదా Fail Predict చేయాలి.

| Student | Marks | Result |
|---|---:|---|
| A | 20 | Fail |
| B | 35 | Fail |
| C | 50 | Pass |
| D | 65 | Pass |
| E | 80 | Pass |

ఇప్పుడు కొత్త Student కి 70 Marks వస్తాయని అనుకుంటే Model Pass అని Predict చేయవచ్చు.

ఇక్కడ Output ఒక Category.

అందుకే ఇది Classification Problem.

### 🧠 Real-World Examples

- Email: Spam / Not Spam
- Student: Pass / Fail
- Tumour: Malignant / Benign
- Loan: Approved / Rejected
- Customer: Will Buy / Will Not Buy
- Image: Cat / Dog

### Classification ఎందుకు ఉపయోగిస్తాము?

మనకు ఒక Data ఏ Category కి చెందుతుందో తెలుసుకోవాలనుకున్నప్పుడు Classification ఉపయోగిస్తాము.

---

## 🔢 6. Classification లో రెండు ముఖ్యమైన Types

### A. Binary Classification

రెండు Classes మాత్రమే ఉన్నప్పుడు Binary Classification అంటాము.

Examples:

| Class 0 | Class 1 |
|---|---|
| Pass | Fail |
| Spam | Not Spam |
| Malignant | Benign |
| Yes | No |

### B. Multiclass Classification

రెండు కంటే ఎక్కువ Classes ఉన్నప్పుడు Multiclass Classification అంటాము.

Example: Fruit Classification.

| Input | Output |
|---|---|
| Fruit Image | Apple |
| Fruit Image | Banana |
| Fruit Image | Orange |
| Fruit Image | Mango |

ఇక్కడ నాలుగు Categories ఉన్నాయి.

అందుకే ఇది Multiclass Classification.

---

## 🧮 7. Classification Formula – Sigmoid

Binary Classification లో Logistic Regression ఉపయోగించినప్పుడు Sigmoid Function ద్వారా Probability Calculate చేయవచ్చు.

Formula:

`P = 1 / (1 + e^(-z))`

ఇక్కడ:

- `P` = Probability
- `e` = Mathematical Constant
- `z` = Model Linear Output

ఉదాహరణకు:

- Probability = 0.90 → Class 1
- Probability = 0.20 → Class 0

సాధారణంగా 0.5 Threshold ఉపయోగిస్తాము.

| Probability | Prediction |
|---:|---|
| 0.90 | Class 1 |
| 0.70 | Class 1 |
| 0.40 | Class 0 |
| 0.10 | Class 0 |

Threshold మారితే Predictions కూడా మారవచ్చు.

---

## ⚖️ 8. Regression vs Classification

ఇది చాలా ముఖ్యమైన Difference.

| Feature | Regression | Classification |
|---|---|---|
| Purpose | Number Predict చేయడం | Category Predict చేయడం |
| Output | Continuous Value | Class / Category |
| Example | House Price | House Type |
| Student Example | Marks | Pass / Fail |
| Algorithm | Linear Regression | Logistic Regression |
| Evaluation | MAE, MSE, RMSE, R² | Accuracy, Precision, Recall, F1 |
| Prediction | 450000 | Approved |

### ఒక చిన్న గుర్తుంచుకునే Trick

- Number Predict చేస్తే → Regression
- Category Predict చేస్తే → Classification

---

## 🧪 9. Python Example – Regression

మనకు Students Study Hours ఆధారంగా Marks Predict చేయాలి అనుకుందాం.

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

1. `LinearRegression()` – Regression Model Create చేస్తుంది.
2. `X` – Study Hours Input.
3. `y` – Actual Marks.
4. `fit()` – Existing Data నుండి Model నేర్చుకుంటుంది.
5. `predict()` – కొత్త Student Marks Predict చేస్తుంది.

Expected Prediction: 95 Marks.

---

## 🧪 10. Python Example – Classification

ఒక Student Marks ఆధారంగా Pass లేదా Fail Predict చేయాలి అనుకుందాం.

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

1. `LogisticRegression()` – Classification Model Create చేస్తుంది.
2. `X` – Student Marks.
3. `y` – Pass/Fail Labels.
4. `fit()` – Existing Examples నుండి నేర్చుకుంటుంది.
5. `predict()` – కొత్త Student Result Predict చేస్తుంది.

Expected Prediction: Class 1 (Pass).

ఈ చిన్న Examples Concepts అర్థం చేసుకోవడానికి మాత్రమే. ఇవి పూర్తి విద్యార్థుల ఫలితాలపై శిక్షణ పొందిన Models కావు.

---

## 📏 11. Regression Evaluation Metrics

Regression Model ఎంత దగ్గరగా Numerical Values Predict చేసిందో తెలుసుకోవడానికి Evaluation Metrics ఉపయోగిస్తాము.

### A. MAE – Mean Absolute Error

Actual మరియు Predicted Values మధ్య Absolute Differences Average.

తక్కువ MAE ఉంటే సాధారణంగా Predictions మెరుగ్గా ఉంటాయి.

### B. MSE – Mean Squared Error

Errors ని Square చేసి Average తీసుకుంటాము.

పెద్ద Errors కి ఎక్కువ Penalty ఇస్తుంది.

### C. RMSE – Root Mean Squared Error

MSE కి Square Root తీసుకుంటాము.

ఇది Target Value యొక్క Units లోనే Error ని తెలియజేస్తుంది.

### D. R² Score

Model Data Variation ని ఎంతవరకు Explain చేస్తుందో తెలియజేస్తుంది.

R² = 1 అంటే Perfect Fit.

R² = 0 అంటే Test Data Mean ని Predict చేసే Baseline తో సమానమైన Performance.

R² Negative కూడా కావచ్చు.

---

## 📊 12. Classification Evaluation Metrics

Classification Model Performance తెలుసుకోవడానికి ఈ Metrics ఉపయోగిస్తాము.

### A. Accuracy

మొత్తం Predictions లో Correct Predictions ఎంత శాతం ఉన్నాయో చూపిస్తుంది.

### B. Precision

Model ఒక Class గా Predict చేసిన వాటిలో నిజంగా ఆ Class కి చెందినవి ఎన్ని?

### C. Recall

Actual గా ఒక Class కి చెందిన వాటిలో Model Correct గా గుర్తించినవి ఎన్ని?

### D. F1 Score

Precision మరియు Recall మధ్య Balance ని చూపిస్తుంది.

### E. Confusion Matrix

Correct మరియు Incorrect Predictions ని వివరంగా చూపిస్తుంది.

---

## 🧭 13. How to Identify the Problem?

Problem Statement చదివిన వెంటనే Output ఏంటో గుర్తించాలి.

| Problem Statement | Type |
|---|---|
| Predict House Price | Regression |
| Predict Student Marks | Regression |
| Predict Employee Salary | Regression |
| Predict Tomorrow Temperature | Regression |
| Predict Spam or Not Spam | Classification |
| Predict Pass or Fail | Classification |
| Predict Tumour Category | Classification |
| Predict Fruit Type | Classification |

---

## 🏁 14. Final Summary

Machine Learning లో Regression మరియు Classification రెండూ Supervised Learning Techniques.

### Regression

- Numerical Values Predict చేస్తుంది.
- Example: House Price, Salary, Marks.
- Common Algorithm: Linear Regression.
- Metrics: MAE, MSE, RMSE, R².

### Classification

- Categories Predict చేస్తుంది.
- Example: Pass/Fail, Spam/Not Spam, Malignant/Benign.
- Common Algorithm: Logistic Regression.
- Metrics: Accuracy, Precision, Recall, F1 Score.

**గుర్తుంచుకోండి:**

మనకు Number కావాలంటే Regression.

మనకు Category కావాలంటే Classification.

ఇదే Regression మరియు Classification మధ్య ఉన్న ప్రధానమైన Difference.

---

## 💡 15. Interview Practice Questions

1. What is Machine Learning?
2. What is Supervised Learning?
3. What is Regression?
4. What is Classification?
5. What is the difference between Regression and Classification?
6. Give three real-world Regression examples.
7. Give three real-world Classification examples.
8. What is Binary Classification?
9. What is Multiclass Classification?
10. What is Linear Regression?
11. What is Logistic Regression?
12. What is Sigmoid Function?
13. What is the difference between MAE and MSE?
14. What is R² Score?
15. What are Accuracy, Precision, Recall, and F1 Score?