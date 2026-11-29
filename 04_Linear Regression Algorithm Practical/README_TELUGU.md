# 🧬 Logistic Regression – Breast Cancer Classification

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised-blue)
![Algorithm](https://img.shields.io/badge/Algorithm-Logistic%20Regression-green)
![Problem](https://img.shields.io/badge/Problem-Binary%20Classification-orange)
![Python](https://img.shields.io/badge/Python-3.x-yellow)
![Scikit Learn](https://img.shields.io/badge/Library-Scikit--Learn-red)

## 📚 Table of Contents

- [1. Logistic Regression అంటే ఏమిటి?](#1-logistic-regression-అంటే-ఏమిటి)
- [2. ఎందుకు Logistic Regression ఉపయోగిస్తాము?](#2-ఎందుకు-logistic-regression-ఉపయోగిస్తాము)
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

## 1. Logistic Regression అంటే ఏమిటి?

**Logistic Regression అనేది ఒక Supervised Machine Learning Classification Algorithm.**

ఇది ఇచ్చిన input features ఆధారంగా ఒక observation ఏ class కి చెందుతుందో predict చేస్తుంది.

ఉదాహరణకు:

- Patient కి Cancer ఉందా?
- Email Spam లేదా Not Spam?
- Student Pass లేదా Fail?
- Transaction Fraud లేదా Not Fraud?

ఇలాంటి సమస్యలను పరిష్కరించడానికి Logistic Regression ఉపయోగిస్తాము.

**Important:**

- Logistic Regression → Classification Algorithm
- Linear Regression → Regression Algorithm

Linear Regression ఒక numerical value predict చేస్తుంది.

Logistic Regression ఒక class లేదా class probability predict చేస్తుంది.

## 2. ఎందుకు Logistic Regression ఉపయోగిస్తాము?

మన దగ్గర Breast Cancer patient data ఉందని అనుకుందాం.

ప్రతి patient కి కొన్ని medical measurements ఉంటాయి.

ఉదాహరణకు:

- Radius Mean
- Texture Mean
- Perimeter Mean
- Area Mean
- Smoothness Mean

ఈ features ఆధారంగా patient కి ఏ రకమైన tumor ఉందో predict చేయాలి.

ఇక్కడ రెండు classes ఉన్నాయి:

- 0 → Malignant
- 1 → Benign

కాబట్టి ఇది Binary Classification Problem.

**Why use Logistic Regression?**

1. రెండు classes మధ్య classification చేయడానికి.
2. Probability predict చేయడానికి.
3. Medical diagnosis వంటి classification problems పరిష్కరించడానికి.
4. Model results ని అర్థం చేసుకోవడానికి.
5. Regularization ద్వారా overfitting తగ్గించడానికి.

## 3. Definition

**Logistic Regression is a supervised machine learning algorithm used to predict the probability of a categorical outcome, usually a binary outcome.**

తెలుగులో:

Logistic Regression అనేది input features ఆధారంగా ఒక observation ఒక class కి చెందే probability ని calculate చేసి, దాని ఆధారంగా class predict చేసే Supervised Machine Learning Algorithm.

## 4. School Level Explanation

ముందుగా ఒక చిన్న example చూద్దాం.

ఒక student కి వచ్చిన marks ఆధారంగా Pass లేదా Fail predict చేయాలి.

| Student | Marks | Result |
|---|---:|---|
| A | 20 | Fail |
| B | 35 | Fail |
| C | 50 | Pass |
| D | 70 | Pass |
| E | 90 | Pass |

ఇక్కడ:

- Input (X) = Marks
- Output (Y) = Pass or Fail

ఇప్పుడు కొత్త student కి 65 marks వస్తే, అతను Pass అవుతాడా లేదా అని predict చేయాలి.

ఇది Binary Classification.

### Logistic Regression ఎలా పని చేస్తుంది?

మొదట model input data తీసుకుంటుంది.

తర్వాత ఒక probability calculate చేస్తుంది.

ఉదాహరణ:

| Student | Pass Probability | Prediction |
|---|---:|---|
| A | 0.20 | Fail |
| B | 0.40 | Fail |
| C | 0.60 | Pass |
| D | 0.85 | Pass |

ఇక్కడ 0.5 అనేది default decision threshold.

- Probability < 0.5 → Class 0
- Probability >= 0.5 → Class 1

అంటే 0.5 కంటే ఎక్కువ probability ఉంటే Pass అని predict చేస్తుంది.

## 5. Real-World Example

### 🏥 Breast Cancer Classification

ఒక hospital లో 100 patients ఉన్నారని అనుకుందాం.

ప్రతి patient కి medical measurements ఉన్నాయి.

మన లక్ష్యం:

Patient tumor Malignant లేదా Benign అని predict చేయడం.

| Patient | Radius | Area | Prediction |
|---|---:|---:|---|
| P1 | 15.2 | 700 | Malignant |
| P2 | 10.5 | 350 | Benign |
| P3 | 18.3 | 950 | Malignant |
| P4 | 11.2 | 400 | Benign |

ఇది కేవలం అర్థం చేసుకోవడానికి ఇచ్చిన example మాత్రమే.

Actual prediction అనేది trained model మరియు selected decision threshold మీద ఆధారపడి ఉంటుంది.

**Important:** Machine Learning prediction అనేది medical diagnosis కి ప్రత్యామ్నాయం కాదు.

## 6. Statistical Level Explanation

Statistics లో Logistic Regression అనేది ఒక dependent variable మరియు independent variables మధ్య సంబంధాన్ని model చేసే statistical method.

ఇక్కడ dependent variable categorical గా ఉంటుంది.

ఉదాహరణ:

- Y = 0 or 1
- X = Input Features

### Probability అంటే ఏమిటి?

ఒక event జరిగే అవకాశం ఎంత ఉందో probability తెలియజేస్తుంది.

Probability విలువ ఎప్పుడూ 0 నుంచి 1 మధ్య ఉంటుంది.

| Probability | Meaning |
|---|---|
| 0 | Event జరగదు |
| 0.25 | 25% Chance |
| 0.50 | 50% Chance |
| 0.75 | 75% Chance |
| 1 | Event ఖచ్చితంగా జరుగుతుంది |

### Odds అంటే ఏమిటి?

Probability ఆధారంగా event జరిగే odds calculate చేస్తాము.

Formula:

`Odds = p / (1 - p)`

ఉదాహరణ:

Probability = 0.8

Odds = 0.8 / (1 - 0.8)

Odds = 4

అంటే event జరిగే odds 4:1.

### Log Odds అంటే ఏమిటి?

Odds యొక్క natural logarithm ని Log Odds లేదా Logit అంటారు.

`Logit(p) = ln(p / (1 - p))`

Logistic Regression ఈ log odds ని input features యొక్క linear combination గా model చేస్తుంది.

## 7. Important Formulas

### Formula 1: Linear Combination

`z = b0 + b1x1 + b2x2 + ... + bnxn`

ఇక్కడ:

- z = Linear combination
- b0 = Intercept
- b1, b2 = Model coefficients
- x1, x2 = Input features

### Formula 2: Sigmoid Function

`P = 1 / (1 + e^(-z))`

Sigmoid Function linear output ని probability గా మార్చుతుంది.

<details>
<summary>📈 Sigmoid Function ఎలా పని చేస్తుంది?</summary>

| z | Sigmoid Output |
|---:|---:|
| -5 | 0.0067 |
| -2 | 0.1192 |
| 0 | 0.5000 |
| 2 | 0.8808 |
| 5 | 0.9933 |

Sigmoid output ఎప్పుడూ 0 మరియు 1 మధ్య ఉంటుంది.

</details>

### Formula 3: Decision Boundary

`If P >= 0.5 → Class 1`

`If P < 0.5 → Class 0`

ఇది default threshold మాత్రమే. అవసరాన్ని బట్టి threshold మార్చవచ్చు.

### Formula 4: StandardScaler

`Z = (X - Mean) / Standard Deviation`

ప్రతి feature ని ఒక similar scale లోకి మార్చడానికి ఉపయోగిస్తాము.

### Formula 5: Regularization

Logistic Regression లో regularization model complexity ని control చేస్తుంది.

L2 Regularization objective:

`Loss = Log Loss + (1 / 2C) × Σ(w²)`

Scikit-learn LogisticRegression లో default penalty L2.

## 8. Machine Learning Level Explanation

Machine Learning లో Logistic Regression ఈ steps ద్వారా పని చేస్తుంది.

1. Training data తీసుకుంటుంది.
2. Input features ని ఉపయోగిస్తుంది.
3. Features కి coefficients నేర్చుకుంటుంది.
4. Linear combination calculate చేస్తుంది.
5. Sigmoid Function ద్వారా probability calculate చేస్తుంది.
6. Decision threshold ద్వారా class predict చేస్తుంది.
7. Loss function ద్వారా model performance ని optimize చేస్తుంది.

### Training Objective

Logistic Regression సాధారణంగా Log Loss లేదా Binary Cross-Entropy ని minimize చేస్తుంది.

`Log Loss = -[y log(p) + (1-y) log(1-p)]`

ఇక్కడ:

- y = Actual class
- p = Predicted probability

## 9. Breast Cancer Dataset

మన project లో Scikit-learn లో ఉన్న built-in Breast Cancer Wisconsin dataset ఉపయోగిస్తున్నాము.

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

**Important:** ఈ dataset లో class 1 అంటే Benign. అందువల్ల sklearn లో default F1 Score class 1 అయిన Benign class ని positive class గా పరిగణిస్తుంది.

## 10. Techniques Used

### 1. Train-Test Split

Dataset ని రెండు భాగాలుగా విభజిస్తాము.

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

Training data తో model నేర్చుకుంటుంది.

Testing data తో model performance ని పరీక్షిస్తాము.

### 2. Stratified Sampling

ప్రతి class యొక్క proportion training మరియు testing datasets లో దాదాపు ఒకే విధంగా ఉండేలా చేస్తుంది.

```python
stratify=y
```

**Why?**

Dataset లో Malignant మరియు Benign records మధ్య imbalance ఉంటే, రెండు datasets లోనూ class representation నిలుపుకోవడానికి ఉపయోగపడుతుంది.

### 3. StandardScaler

Features ని standard scale లోకి మార్చుతుంది.

```python
StandardScaler()
```

Formula:

`Z = (X - Mean) / Standard Deviation`

**Why?**

Breast Cancer dataset లో features వేర్వేరు scales లో ఉంటాయి.

ఉదాహరణకు:

- Radius values చిన్నవిగా ఉండవచ్చు.
- Area values పెద్దవిగా ఉండవచ్చు.

Scaling వల్ల Logistic Regression training మెరుగ్గా, స్థిరంగా జరుగుతుంది.

### 4. Pipeline

StandardScaler మరియు Logistic Regression ని ఒకే workflow లో combine చేస్తుంది.

```python
Pipeline([
    ('scaler', StandardScaler()),
    ('logistic', LogisticRegression(max_iter=5000))
])
```

**Why?**

- Data leakage నివారిస్తుంది.
- Training సమయంలో scaler నేర్చుకుంటుంది.
- Testing సమయంలో అదే scaling parameters ఉపయోగిస్తుంది.
- Code clean గా ఉంటుంది.

### 5. GridSearchCV

Best hyperparameter ని కనుగొనడానికి ఉపయోగిస్తాము.

```python
params = {
    'logistic__C': [0.01, 0.1, 1, 5, 10, 100]
}
```

**C Parameter:**

- Smaller C → Stronger Regularization
- Larger C → Weaker Regularization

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

వేర్వేరు C values ని పరీక్షించి, Cross-Validation లో మంచి F1 Score ఇచ్చిన parameter ని select చేస్తుంది.

### 6. 5-Fold Cross-Validation

Training dataset ని 5 equal folds గా విభజిస్తుంది.

<details>
<summary>🔄 5-Fold Cross-Validation Example</summary>

| Iteration | Training Folds | Validation Fold |
|---|---|---|
| 1 | 2, 3, 4, 5 | 1 |
| 2 | 1, 3, 4, 5 | 2 |
| 3 | 1, 2, 4, 5 | 3 |
| 4 | 1, 2, 3, 5 | 4 |
| 5 | 1, 2, 3, 4 | 5 |

ప్రతి fold ఒకసారి validation data గా ఉపయోగించబడుతుంది.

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

మన project కి అవసరమైన dataset loading, splitting, scaling, model building, hyperparameter tuning మరియు evaluation functions ని import చేస్తాము.

### Step 2: Load Dataset

```python
df = load_breast_cancer()

print(df.DESCR[:500])
```

**Why?**

Scikit-learn నుంచి Breast Cancer dataset load చేస్తాము.

`df.DESCR` ద్వారా dataset description తెలుసుకోవచ్చు.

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

Independent Features అంటే model కి ఇచ్చే input variables.

ఈ dataset లో 30 input features ఉన్నాయి.

`X.head()` మొదటి ఐదు records చూపిస్తుంది.

`X.shape` dataset rows మరియు columns సంఖ్య చూపిస్తుంది.

### Step 4: Create Dependent Feature (y)

```python
y = pd.Series(
    df['target'],
    name='Target'
)
```

**Why?**

Dependent Feature అంటే model predict చేయాల్సిన output.

మన project లో target:

- 0 = Malignant
- 1 = Benign

### Step 5: Check Target Value Counts

```python
val_count = y.value_counts()

print(val_count)
```

**Why?**

ప్రతి class లో ఎన్ని records ఉన్నాయో తెలుసుకోవడానికి ఉపయోగిస్తాము.

ఇది class imbalance ఉందా లేదా అని అర్థం చేసుకోవడానికి సహాయపడుతుంది.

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

Dataset ని training మరియు testing గా divide చేస్తాము.

`random_state=42` వల్ల repeat చేసినప్పుడు అదే split వస్తుంది.

`stratify=y` వల్ల class proportions maintain అవుతాయి.

### Step 7: Create Pipeline

```python
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logistic', LogisticRegression(max_iter=5000))
])
```

**Why?**

ముందుగా StandardScaler పని చేస్తుంది.

తర్వాత scaled data Logistic Regression కి వెళ్తుంది.

`max_iter=5000` అంటే model convergence కోసం గరిష్ఠ iterations సంఖ్యను పెంచడం.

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

Best C value ని కనుగొనడానికి GridSearchCV ఉపయోగిస్తాము.

`logistic__C` లో `logistic` అనేది Pipeline step name.

`C` అనేది Logistic Regression hyperparameter.

`scoring='f1'` అంటే default positive class అయిన 1 (Benign) కోసం F1 Score ఆధారంగా best model select చేస్తుంది.

`cv=5` అంటే 5-Fold Cross-Validation.

### Step 9: Model Training

```python
model.fit(X_train, y_train)

print(model.best_params_)
print(model.best_score_)
```

**Why?**

Training data తో GridSearchCV అన్ని candidate C values ని పరీక్షిస్తుంది.

తర్వాత best hyperparameter మరియు best cross-validation F1 Score ఇస్తుంది.

### Step 10: Model Prediction

```python
y_pred = model.predict(X_test)

print(y_pred)
```

**Why?**

Testing features ఆధారంగా model predictions ఇస్తుంది.

### Step 11: Model Evaluation

**1. Accuracy Score**

```python
accuracy = accuracy_score(y_test, y_pred)
```

Accuracy అంటే మొత్తం predictions లో correct predictions శాతం.

`Accuracy = Correct Predictions / Total Predictions`

**2. F1 Score**

```python
f1 = f1_score(y_test, y_pred)
```

Precision మరియు Recall మధ్య harmonic mean.

`F1 = 2 × (Precision × Recall) / (Precision + Recall)`

**3. Confusion Matrix**

```python
con_metric = confusion_matrix(y_test, y_pred)
```

Binary Classification లో:

| | Predicted 0 | Predicted 1 |
|---|---|---|
| Actual 0 | True Negative | False Positive |
| Actual 1 | False Negative | True Positive |

ఇక్కడ class 1 ని positive గా తీసుకున్నప్పుడు ఈ interpretation వర్తిస్తుంది.

**4. Classification Report**

```python
print(classification_report(
    y_test,
    y_pred,
    target_names=df['target_names']
))
```

ఈ report ద్వారా:

- Precision
- Recall
- F1 Score
- Support

వివరాలు తెలుసుకోవచ్చు.

**Medical Important Note:**

ఇక్కడ class 1 = Benign, class 0 = Malignant.

కాబట్టి default F1 Score Benign class పై ఆధారపడి ఉంటుంది. Malignant class ని ప్రత్యేకంగా optimize చేయాలంటే `pos_label=0` లేదా `scoring='recall_macro'` వంటి అవసరానికి సరిపోయే scoring strategy ఉపయోగించాలి. Medical applications లో malignant detection recall మరియు false negatives ని ప్రత్యేకంగా పరిశీలించాలి.

## 12. Model Evaluation

| Metric | Meaning |
|---|---|
| Accuracy | మొత్తం predictions లో correct predictions |
| Precision | Positive predictions లో నిజంగా positive అయినవి |
| Recall | Actual positives లో model గుర్తించినవి |
| F1 Score | Precision మరియు Recall యొక్క harmonic mean |
| Confusion Matrix | Correct మరియు incorrect classifications |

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
| Target | Target |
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

ఈ project లో Breast Cancer dataset ఉపయోగించి Logistic Regression Classification Model నిర్మించాము.

ముందుగా dataset load చేసి, Independent Features (X) మరియు Dependent Feature (y) గా విభజించాము.

తర్వాత Train-Test Split ద్వారా training మరియు testing data తయారు చేశాము.

StandardScaler ద్వారా feature scaling చేసి, Pipeline లో Logistic Regression ని combine చేశాము.

GridSearchCV మరియు 5-Fold Cross-Validation ద్వారా best C hyperparameter ని కనుగొన్నాము.

చివరగా testing data పై predictions చేసి Accuracy, F1 Score, Confusion Matrix మరియు Classification Report ద్వారా model performance ని evaluate చేశాము.

**ఈ విధంగా Logistic Regression ఉపయోగించి Binary Classification Machine Learning Project పూర్తి చేశాము.**

---

⭐ **Learning Path:** School Level → Statistical Level → Machine Learning Level → Python Implementation → Model Evaluation.
