# 🧬 Logistic Regression – Breast Cancer Classification

![Machine Learning](https://img.shields.io/badge/Machine_Learning-Supervised_Learning-blue)
![Algorithm](https://img.shields.io/badge/Algorithm-Logistic_Regression-green)
![Problem](https://img.shields.io/badge/Problem-Binary_Classification-orange)
![Python](https://img.shields.io/badge/Python-3.x-yellow)
![Scikit Learn](https://img.shields.io/badge/Library-Scikit--Learn-red)

## 📌 1. ఈ Project అంటే ఏమిటి?

ఈ Project లో మనం **Logistic Regression** అనే Machine Learning Algorithm ఉపయోగించి Breast Cancer Classification చేయబోతున్నాము.

మన దగ్గర ఇప్పటికే కొన్ని Tumour measurements మరియు వాటికి సంబంధించిన diagnosis information ఉన్నాయని అనుకుందాం.

ఆ పాత Data ని Computer కి ఇచ్చి Training ఇస్తాము.

Computer ఆ Data లో ఉన్న Patterns ని నేర్చుకుంటుంది.

తర్వాత కొత్త Tumour measurements ఇచ్చినప్పుడు అది ఈ Tumour ఏ Category కి చెందుతుందో Predict చేస్తుంది.

మన Project లో రెండు Categories ఉన్నాయి:

| Target | Meaning |
|---|---|
| 0 | Malignant – Cancerous |
| 1 | Benign – Non-Cancerous |

**గమనిక:** ఇది Machine Learning నేర్చుకోవడానికి ఉపయోగించే Educational Project మాత్రమే. దీని Predictions వైద్య నిర్ధారణకు ప్రత్యామ్నాయం కావు.

---

## 🎯 2. Machine Learning అంటే ఏమిటి?

ముందుగా ఒక చిన్న Example చూద్దాం.

ఒక Teacher దగ్గర Students యొక్క Study Hours మరియు Exam Results ఉన్నాయని అనుకుందాం.

| Study Hours | Result |
|---|---|
| 1 Hour | Fail |
| 2 Hours | Fail |
| 5 Hours | Pass |
| 8 Hours | Pass |

ఈ Data ని Computer కి ఇస్తాము.

Computer ఈ Examples ని పరిశీలించి ఒక Pattern నేర్చుకుంటుంది.

ఇప్పుడు కొత్త Student రోజుకు 6 Hours చదివితే Pass అవుతాడా లేదా అని Predict చేయడానికి ప్రయత్నిస్తుంది.

ఇదే Machine Learning యొక్క Basic Idea.

**Machine Learning అంటే Existing Data నుండి Computer Patterns నేర్చుకొని, కొత్త Data పై Predictions చేయడం.**

మన Project లో:

- Input: Tumour Measurements
- Output: Malignant లేదా Benign
- Algorithm: Logistic Regression

---

## 🤖 3. Logistic Regression అంటే ఏమిటి?

Logistic Regression అనేది ఒక Supervised Machine Learning Algorithm.

ఇది ప్రధానంగా Classification Problems కోసం ఉపయోగిస్తాము.

Classification అంటే ఒక Data ఏ Category కి చెందుతుందో Predict చేయడం.

### Examples

| Problem | Prediction |
|---|---|
| Email Classification | Spam / Not Spam |
| Student Result | Pass / Fail |
| Cancer Classification | Malignant / Benign |
| Loan Application | Approved / Rejected |

### Logistic Regression ఎలా పనిచేస్తుంది?

Logistic Regression ఒక Input కి Probability Calculate చేస్తుంది.

ఉదాహరణకు:

- Probability = 0.90 అంటే 90%
- Probability = 0.20 అంటే 20%

సాధారణంగా 0.5 Threshold ఉపయోగించి Class నిర్ణయిస్తుంది.

- Probability >= 0.5 అయితే Class 1
- Probability < 0.5 అయితే Class 0

ఈ Dataset లో:

- 0 = Malignant
- 1 = Benign

### Logistic Regression Formula

ముందుగా Linear Equation:

`z = b0 + b1x1 + b2x2 + ... + bnxn`

తర్వాత Sigmoid Function:

`P = 1 / (1 + e^(-z))`

ఇక్కడ:

- `x` = Input Features
- `b` = Model Coefficients
- `z` = Linear Calculation
- `e` = Mathematical Constant
- `P` = Probability

Sigmoid Function Output ని 0 నుండి 1 మధ్య Probability గా మారుస్తుంది.

---

## 📦 4. Dataset అంటే ఏమిటి?

Dataset అంటే Information యొక్క Collection.

మన Project లో Scikit-Learn అందించే Built-in Breast Cancer Dataset ఉపయోగిస్తున్నాము.

ఈ Dataset లో:

- Total Records: 569
- Input Features: 30
- Target Classes: 2

ప్రతి Record లో Tumour కి సంబంధించిన Measurements ఉంటాయి.

### కొన్ని Features

- Mean Radius
- Mean Texture
- Mean Perimeter
- Mean Area
- Mean Smoothness
- Mean Compactness

Computer ఈ Measurements ఆధారంగా Classification నేర్చుకుంటుంది.

---

## 📚 5. Libraries Import చేయడం

```python
from sklearn.datasets import load_breast_cancer
import pandas as pd
```

### ఎందుకు ఉపయోగిస్తున్నాము?

**Scikit-Learn:**

Machine Learning Algorithms మరియు Datasets అందిస్తుంది.

**Pandas:**

Data ని Table Format లో నిర్వహించడానికి ఉపయోగిస్తాము.

### Dataset Load చేయడం

```python
df = load_breast_cancer()
```

ఈ Code Built-in Breast Cancer Dataset ని Load చేస్తుంది.

`df` Variable లో Dataset Information ఉంటుంది.

---

## 🔍 6. Independent Features (X)

```python
X = pd.DataFrame(
    df['data'],
    columns=df['feature_names']
)

print(X.head())
```

### Independent Features అంటే ఏమిటి?

Model కి మనం ఇచ్చే Input Information ని Independent Features అంటాము.

మన Project లో:

- Tumour Radius
- Tumour Texture
- Tumour Perimeter
- Tumour Area
- Smoothness

ఇలాంటి 30 Features ఉంటాయి.

### `pd.DataFrame()` అంటే ఏమిటి?

DataFrame అనేది Excel Table లాంటి Structure.

ఇందులో Rows మరియు Columns ఉంటాయి.

### `df['data']`

ఇది Tumour Measurements ని అందిస్తుంది.

### `df['feature_names']`

ఇది Features యొక్క Names ని అందిస్తుంది.

### `head()`

మొదటి 5 Rows ని Display చేస్తుంది.

---

## 🎯 7. Dependent Feature (y)

```python
y = pd.Series(df['target'], name='Target')

print(y.head())
```

### Dependent Feature అంటే ఏమిటి?

మన Model Predict చేయాల్సిన Output ని Dependent Feature అంటాము.

మన Project లో Target Values:

| Target | Meaning |
|---|---|
| 0 | Malignant |
| 1 | Benign |

### `pd.Series()`

Pandas లో ఒక Single Column లాంటి One-Dimensional Structure.

`df['target']` లో Correct Diagnosis Labels ఉంటాయి.

---

## 📊 8. Target Value Counts

```python
val_count = y.value_counts()
print(val_count)
```

### `value_counts()` ఎందుకు ఉపయోగిస్తాము?

ప్రతి Target Class ఎన్ని సార్లు ఉందో Count చేయడానికి ఉపయోగిస్తాము.

ఈ Dataset లో:

| Class | Records |
|---|---:|
| Malignant (0) | 212 |
| Benign (1) | 357 |
| Total | 569 |

### ఎందుకు Check చేయాలి?

Dataset లో ఏదైనా ఒక Class చాలా ఎక్కువగా ఉందా లేదా తెలుసుకోవచ్చు.

దీనిని Class Distribution అంటాము.

ఇది Model Evaluation లో ఉపయోగపడుతుంది.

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

### Train-Test Split అంటే ఏమిటి?

మనం ఒక Exam రాయడానికి ముందు Practice చేస్తాము.

Practice ద్వారా నేర్చుకున్న తర్వాత కొత్త Exam రాసి మన Knowledge ని Test చేసుకుంటాము.

Machine Learning లో కూడా ఇదే Concept.

Dataset ని రెండు Parts గా Divide చేస్తాము.

**Training Data:**

Model కి నేర్పడానికి ఉపయోగిస్తాము.

**Testing Data:**

Model కొత్త Data పై ఎంత బాగా Predict చేస్తుందో తెలుసుకోవడానికి ఉపయోగిస్తాము.

### Parameters Explanation

**1. `X`**

Independent Features.

**2. `y`**

Dependent Target.

**3. `test_size=0.33`**

33% Data Testing కోసం తీసుకుంటుంది.

మిగిలిన 67% Training కోసం ఉపయోగిస్తుంది.

**4. `random_state=42`**

ప్రతిసారి Code Run చేసినప్పుడు అదే Random Split రావడానికి ఉపయోగిస్తాము.

**5. `stratify=y`**

Training మరియు Testing Data లో Target Classes యొక్క Proportions సాధ్యమైనంత సమానంగా ఉండేలా చూసుకుంటుంది.

---

## ⚖️ 10. StandardScaler అంటే ఏమిటి?

```python
from sklearn.preprocessing import StandardScaler
```

మన Dataset లో Features వేర్వేరు Numerical Scales లో ఉంటాయి.

ఉదాహరణకు:

| Feature | Values |
|---|---|
| Age | 20, 30, 40 |
| Salary | 20000, 30000, 40000 |

Salary Values చాలా పెద్దగా ఉన్నాయి.

ఇలాంటి Different Scales ఉన్న Features ని StandardScaler సహాయంతో Standardize చేస్తాము.

### Formula

`z = (x - mean) / standard_deviation`

ఇక్కడ:

- `x` = Original Value
- `mean` = Average Value
- `standard_deviation` = Values ఎంత Spread అయ్యాయో తెలియజేస్తుంది
- `z` = Standardized Value

StandardScaler సాధారణంగా ప్రతి Feature కి Mean 0 మరియు Standard Deviation 1 వచ్చేలా Transform చేస్తుంది.

### ఎందుకు ఉపయోగిస్తాము?

Logistic Regression లో Features ఒకే విధమైన Scale లో ఉండటం వల్ల Optimization మరియు Regularization మరింత సమర్థవంతంగా పనిచేయడానికి సహాయపడుతుంది.

---

## 🔗 11. Pipeline అంటే ఏమిటి?

```python
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logistic', LogisticRegression(max_iter=5000))
])
```

Pipeline అంటే Multiple Machine Learning Steps ని ఒక Workflow గా Connect చేయడం.

మన Pipeline లో రెండు Steps ఉన్నాయి.

**Step 1: StandardScaler**

Input Features ని Standardize చేస్తుంది.

**Step 2: Logistic Regression**

Standardized Data ఉపయోగించి Model నేర్చుకుంటుంది.

### Pipeline ఎందుకు ఉపయోగిస్తాము?

- Multiple Steps ని ఒకచోట Connect చేయవచ్చు.
- Training మరియు Prediction సమయంలో అదే Preprocessing Workflow ఉపయోగించవచ్చు.
- Cross-Validation సమయంలో Data Leakage రాకుండా సహాయపడుతుంది.

---

## 🧠 12. Logistic Regression Model

```python
from sklearn.linear_model import LogisticRegression

LogisticRegression(max_iter=5000)
```

ఇది Logistic Regression Model ని Create చేస్తుంది.

### `max_iter=5000` అంటే ఏమిటి?

Model Training సమయంలో Optimization Process జరుగుతుంది.

ఈ Process లో Model సరైన Coefficients కనుగొనడానికి ప్రయత్నిస్తుంది.

`max_iter=5000` అంటే గరిష్టంగా 5000 Iterations వరకు అవకాశం ఇస్తున్నాము.

అయితే Model అంతకంటే ముందే Converge కావచ్చు.

---

## 🎛️ 13. Hyperparameter అంటే ఏమిటి?

Model Training కి ముందు మనం నిర్ణయించే Settings ని Hyperparameters అంటాము.

Logistic Regression లో `C` ఒక ముఖ్యమైన Hyperparameter.

```python
params = {
    'logistic__C': [0.01, 0.1, 1, 5, 10, 100]
}
```

### C అంటే ఏమిటి?

`C` అనేది Regularization Strength ని Control చేస్తుంది.

Regularization అంటే Model అవసరానికి మించి Complex అవ్వకుండా Control చేయడం.

| C Value | Regularization |
|---|---|
| 0.01 | Strong |
| 0.1 | Strong |
| 1 | Moderate |
| 10 | Weak |
| 100 | Very Weak |

గుర్తుంచుకోండి:

- Small C = Strong Regularization
- Large C = Weak Regularization

ఏ C Value మంచి Results ఇస్తుందో మనకు ముందుగా తెలియదు.

అందుకే Different C Values Test చేస్తాము.

---

## 🔎 14. GridSearchCV అంటే ఏమిటి?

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

GridSearchCV అనేది Best Hyperparameter Combination ని కనుగొనడానికి ఉపయోగించే Technique.

### Parameters Explanation

**1. `pipeline`**

StandardScaler మరియు Logistic Regression కలిపిన Workflow.

**2. `param_grid=params`**

Test చేయాల్సిన C Values.

**3. `scoring='f1'`**

Best Model ని F1 Score ఆధారంగా Select చేస్తుంది.

**4. `cv=5`**

5-Fold Cross-Validation ఉపయోగిస్తుంది.

### Cross-Validation అంటే ఏమిటి?

Training Data ని 5 Groups గా Divide చేస్తాము.

ప్రతి Round లో:

- 4 Groups Training కోసం.
- 1 Group Validation కోసం.

ప్రతి Group ఒక్కసారి Validation Group గా ఉపయోగించబడుతుంది.

చివరగా 5 Validation Scores Average తీసుకుంటాము.

### `n_jobs=-1`

Available CPU Cores ని Parallel Processing కోసం ఉపయోగిస్తుంది.

### మొత్తం ఎన్ని Fits జరుగుతాయి?

మన దగ్గర 6 C Values ఉన్నాయి.

ప్రతి C Value కి 5 Folds ఉంటాయి.

`6 × 5 = 30 Fits`

అంటే GridSearchCV మొత్తం 30 Cross-Validation Fits నిర్వహిస్తుంది.

---

## 🏋️ 15. Model Training

```python
model.fit(X_train, y_train)

print("Best Parameters:", model.best_params_)
print("Best Score:", model.best_score_)
```

### `fit()` అంటే ఏమిటి?

Training Data ఉపయోగించి Model నేర్చుకునే Process ని Fit అంటాము.

ఇక్కడ:

- `X_train` = Training Inputs
- `y_train` = Training Answers

GridSearchCV అన్ని C Values Test చేసి Best Configuration Select చేస్తుంది.

### `best_params_`

Best Hyperparameter Value ని చూపిస్తుంది.

ఉదాహరణ:

```text
Best Parameters: {'logistic__C': 1}
```

ఇది Example మాత్రమే. మీ Actual Output మారవచ్చు.

### `best_score_`

Best Configuration యొక్క Average Cross-Validation F1 Score ని చూపిస్తుంది.

---

## 🔮 16. Prediction

```python
y_pred = model.predict(X_test)
```

ఇప్పుడు Model Training పూర్తయింది.

Testing Data ని Model కి ఇస్తాము.

Model ప్రతి Record కి Class Predict చేస్తుంది.

ఉదాహరణ:

```text
[1, 0, 1, 1, 0, 1]
```

- 0 = Malignant
- 1 = Benign

ఈ Predictions ని Actual Testing Labels తో Compare చేస్తాము.

---

## 📈 17. Model Evaluation

Model ఎంత బాగా పనిచేస్తుందో తెలుసుకోవడానికి Evaluation Metrics ఉపయోగిస్తాము.

```python
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
```

### A. Accuracy Score

```python
accuracy_score(y_test, y_pred)
```

మొత్తం Predictions లో ఎన్ని Correct గా ఉన్నాయో తెలియజేస్తుంది.

Formula:

`Accuracy = Correct Predictions / Total Predictions`

Example:

100 Predictions లో 95 Correct అయితే Accuracy 95%.

### B. F1 Score

```python
f1_score(y_test, y_pred)
```

F1 Score అనేది Precision మరియు Recall మధ్య Balance ని తెలియజేస్తుంది.

Formula:

`F1 = 2 × (Precision × Recall) / (Precision + Recall)`

### Precision అంటే ఏమిటి?

Model ఒక Class గా Predict చేసిన వాటిలో నిజంగా ఆ Class కి చెందినవి ఎన్ని ఉన్నాయో తెలియజేస్తుంది.

### Recall అంటే ఏమిటి?

నిజంగా ఒక Class కి చెందిన వాటిలో Model ఎన్ని Correct గా గుర్తించిందో తెలియజేస్తుంది.

### C. Confusion Matrix

```python
confusion_matrix(y_test, y_pred)
```

Classification Model చేసిన Correct మరియు Incorrect Predictions ని చూపిస్తుంది.

| Term | Meaning |
|---|---|
| TP | Actual 1, Predicted 1 |
| TN | Actual 0, Predicted 0 |
| FP | Actual 0, Predicted 1 |
| FN | Actual 1, Predicted 0 |

Confusion Matrix లో:

- True Positive = Correct Positive Prediction
- True Negative = Correct Negative Prediction
- False Positive = Incorrect Positive Prediction
- False Negative = Incorrect Negative Prediction

### D. Classification Report

```python
classification_report(y_test, y_pred)
```

ఇది ప్రతి Class కి సంబంధించిన:

- Precision
- Recall
- F1-score
- Support

వివరాలను చూపిస్తుంది.

**Support** అంటే Testing Data లో ఆ Class కి చెందిన Actual Records సంఖ్య.

**Macro Average:** అన్ని Classes కి సమాన ప్రాధాన్యత ఇచ్చి Average Calculate చేస్తుంది.

**Weighted Average:** ప్రతి Class లో ఉన్న Records సంఖ్య ఆధారంగా Weighted Average Calculate చేస్తుంది.

---

## 🧹 18. Repeated Code ఎందుకు Remove చేయాలి?

మీ Code చివర్లో Prediction మరియు Evaluation మళ్లీ చేస్తున్నారు.

```python
y_pred = model.predict(X_test)

con_metric = confusion_matrix(y_test, y_pred)
print(con_metric)

acc = accuracy_score(y_test, y_pred)
print(acc)

print(classification_report(y_test, y_pred))
```

ఇవి ఇప్పటికే పైన Calculate చేశాము.

అందువల్ల ఈ Repeated Code అవసరం లేదు.

ఒకసారి Prediction చేసి, అవసరమైన అన్ని Metrics Calculate చేస్తే సరిపోతుంది.

---

## 🔄 19. Complete Machine Learning Workflow

1. Load Dataset
2. Separate Independent Features (X)
3. Separate Dependent Feature (y)
4. Check Target Value Counts
5. Train-Test Split
6. StandardScaler
7. Create Pipeline
8. Define Hyperparameters
9. Apply GridSearchCV
10. Train the Model
11. Predict Testing Data
12. Evaluate the Model

---

## 🎓 20. Important Concepts – Quick Revision

| Concept | Purpose |
|---|---|
| Dataset | Existing Information |
| X | Input Features |
| y | Target Labels |
| value_counts() | Count Class Values |
| Train-Test Split | Separate Training and Testing Data |
| stratify | Preserve Class Proportions |
| StandardScaler | Standardize Features |
| Pipeline | Connect Multiple Steps |
| Logistic Regression | Classification Algorithm |
| C | Regularization Control |
| GridSearchCV | Hyperparameter Tuning |
| Cross-Validation | Evaluate Different Data Splits |
| fit() | Train Model |
| predict() | Predict Output |
| Accuracy | Overall Correctness |
| F1 Score | Balance Precision and Recall |
| Confusion Matrix | Correct and Incorrect Predictions |
| Classification Report | Detailed Class Evaluation |

---

## 🏁 21. Final Summary

ఈ Project లో మనం Breast Cancer Dataset ఉపయోగించి Logistic Regression Model తయారు చేశాము.

మొదట Dataset Load చేసి Input Features మరియు Target Labels వేరు చేశాము.

తర్వాత Train-Test Split ద్వారా Training మరియు Testing Data గా Divide చేశాము.

StandardScaler ద్వారా Features ని Standardize చేశాము.

Pipeline ద్వారా StandardScaler మరియు Logistic Regression ని Connect చేశాము.

GridSearchCV ఉపయోగించి Best C Value కనుగొన్నాము.

చివరగా Testing Data పై Predictions చేసి Accuracy, F1 Score, Confusion Matrix మరియు Classification Report ఉపయోగించి Model Performance Evaluate చేశాము.

**గుర్తుంచుకోండి:**

Machine Learning అంటే Data ఇవ్వడం మాత్రమే కాదు.

Data నుండి Patterns నేర్చుకోవడం, కొత్త Data పై Predictions చేయడం, ఆ Predictions ఎంతవరకు సరైనవో Evaluate చేయడం.

ఇదే మన Logistic Regression Project యొక్క Basic Workflow.

---

## 💡 Practice Questions

1. Machine Learning అంటే ఏమిటి?
2. Logistic Regression ఎందుకు ఉపయోగిస్తాము?
3. Independent Features (X) అంటే ఏమిటి?
4. Dependent Feature (y) అంటే ఏమిటి?
5. `value_counts()` ఎందుకు ఉపయోగిస్తాము?
6. Train-Test Split ఎందుకు అవసరం?
7. `stratify=y` ఉపయోగం ఏమిటి?
8. StandardScaler అంటే ఏమిటి?
9. Pipeline ఎందుకు ఉపయోగిస్తాము?
10. Logistic Regression లో C అంటే ఏమిటి?
11. GridSearchCV అంటే ఏమిటి?
12. 5-Fold Cross-Validation అంటే ఏమిటి?
13. Accuracy మరియు F1 Score మధ్య తేడా ఏమిటి?
14. Confusion Matrix లో TP, TN, FP, FN అంటే ఏమిటి?
15. Classification Report లో Support అంటే ఏమిటి?