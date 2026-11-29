# 📘 Linear Regression Algorithm – Machine Learning

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised-blue?style=for-the-badge)
![Algorithm](https://img.shields.io/badge/Algorithm-Linear%20Regression-green?style=for-the-badge)
![Problem](https://img.shields.io/badge/Problem-Regression-orange?style=for-the-badge)
![Python](https://img.shields.io/badge/Language-Python-yellow?style=for-the-badge)

## 📌 1. Linear Regression అంటే ఏమిటి?

**Linear Regression అనేది Supervised Machine Learning Algorithm. ఇది గతంలో ఉన్న డేటాను నేర్చుకొని, కొత్త Input ఆధారంగా ఒక Numerical Value ను Predict చేస్తుంది.**

సులభంగా చెప్పాలంటే, మన దగ్గర గత డేటా ఉంటుంది. ఆ డేటాలో Input మరియు Output మధ్య ఉన్న సంబంధాన్ని గుర్తించి, కొత్త Input ఇచ్చినప్పుడు దానికి సంబంధించిన Output ను అంచనా వేస్తుంది.

### 🎓 చిన్న ఉదాహరణ

ఒక విద్యార్థి చదివిన గంటలు మరియు వచ్చిన మార్కులు ఇలా ఉన్నాయని అనుకుందాం.

| చదివిన గంటలు (X) | వచ్చిన మార్కులు (Y) |
|---:|---:|
| 1 | 20 |
| 2 | 35 |
| 3 | 50 |
| 4 | 65 |
| 5 | 80 |

ఈ డేటాను గమనిస్తే, చదివే గంటలు పెరిగే కొద్దీ మార్కులు కూడా పెరుగుతున్నాయి.

ఇప్పుడు ఒక విద్యార్థి 6 గంటలు చదివితే ఎన్ని మార్కులు వస్తాయో అంచనా వేయాలి.

ఇలాంటి Numerical Prediction కోసం Linear Regression ఉపయోగిస్తాము.

## 🎯 2. Linear Regression ఎందుకు ఉపయోగిస్తాము?

గత డేటా ఆధారంగా భవిష్యత్తులో వచ్చే సంఖ్యా విలువలను అంచనా వేయడానికి Linear Regression ఉపయోగిస్తాము.

ఉదాహరణలు:

- 🏠 ఇంటి విస్తీర్ణం ఆధారంగా ఇంటి ధరను అంచనా వేయడం.
- 💰 ఉద్యోగి అనుభవం ఆధారంగా జీతాన్ని అంచనా వేయడం.
- 📚 చదివిన గంటల ఆధారంగా మార్కులను అంచనా వేయడం.
- 📈 గత అమ్మకాల ఆధారంగా భవిష్యత్తు Sales ను అంచనా వేయడం.
- 🌡️ వాతావరణ డేటా ఆధారంగా Temperature ను అంచనా వేయడం.

## 📐 3. Linear Regression Formula

Linear Regression యొక్క సాధారణ Formula:

\[
\hat{y} = b_0 + b_1x
\]

ఇక్కడ:

| Symbol | అర్థం |
|---|---|
| \(x\) | Input Feature |
| \(\hat{y}\) | Predicted Output |
| \(b_0\) | Intercept |
| \(b_1\) | Slope / Coefficient |

### 🔹 Intercept అంటే ఏమిటి?

Input విలువ \(x=0\) అయినప్పుడు Model అంచనా వేసే Output విలువను Intercept అంటారు.

### 🔹 Slope అంటే ఏమిటి?

Input ఒక Unit పెరిగినప్పుడు Predicted Output ఎంత మారుతుందో Slope తెలియజేస్తుంది.

### 🎓 ఉదాహరణ

మనకు ఈ Equation ఉందని అనుకుందాం:

\[
y = 15x + 5
\]

ఇక్కడ:

- Slope = 15
- Intercept = 5

విద్యార్థి 6 గంటలు చదివితే:

\[
y = 15(6) + 5
\]

\[
y = 95
\]

అంటే Model అంచనా వేసిన మార్కులు 95.

## 📈 4. Best-Fit Line అంటే ఏమిటి?

మన Dataset లో అనేక Data Points ఉంటాయి.

ఈ Points కు వీలైనంత దగ్గరగా ఉండే Straight Line ను **Best-Fit Line** అంటారు.

Linear Regression ఈ Line ను కనుగొనడానికి ప్రయత్నిస్తుంది.

ఈ Line ఆధారంగా కొత్త Input కోసం Output ను Predict చేస్తుంది.

## 📉 5. Residual అంటే ఏమిటి?

Actual Value మరియు Predicted Value మధ్య ఉన్న తేడాను Residual అంటారు.

Formula:

\[
Residual = Actual - Predicted
\]

ఉదాహరణ:

- Actual Marks = 80
- Predicted Marks = 75

\[
Residual = 80 - 75 = 5
\]

అంటే Prediction లో 5 మార్కుల తేడా ఉంది.

## 🧮 6. Least Squares Method అంటే ఏమిటి?

Linear Regression లో Best-Fit Line ను కనుగొనడానికి సాధారణంగా Ordinary Least Squares (OLS) పద్ధతిని ఉపయోగిస్తారు.

ఈ పద్ధతిలో:

1. Actual Values మరియు Predicted Values మధ్య తేడాను కనుగొంటాము.
2. ప్రతి Residual ను Square చేస్తాము.
3. అన్ని Squared Residuals ను కలుపుతాము.
4. ఈ మొత్తం వీలైనంత తక్కువగా ఉండే Line ను ఎంచుకుంటాము.

Formula:

\[
SSE = \sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

దీనిని **Sum of Squared Errors (SSE)** అంటారు.

## 🔍 7. Types of Linear Regression

### 1. Simple Linear Regression

ఒకే ఒక Input Feature ఆధారంగా Output ను Predict చేస్తుంది.

ఉదాహరణ:

- Input: Study Hours
- Output: Student Marks

Formula:

\[
y = b_0 + b_1x
\]

### 2. Multiple Linear Regression

రెండు లేదా అంతకంటే ఎక్కువ Input Features ఉపయోగించి Output ను Predict చేస్తుంది.

ఉదాహరణకు House Price Prediction:

- House Area
- Number of Bedrooms
- House Age
- Location

Formula:

\[
y = b_0+b_1x_1+b_2x_2+\cdots+b_nx_n
\]

## ⚙️ 8. Linear Regression Workflow

Linear Regression Model సాధారణంగా ఈ Steps అనుసరిస్తుంది.

1. 📥 **Data Collection:** అవసరమైన Dataset ను సేకరించడం.
2. 🧹 **Data Preprocessing:** డేటాలో సమస్యలను సరిచేయడం.
3. 🎯 **Feature Selection:** Input Features మరియు Target ను గుర్తించడం.
4. ✂️ **Train-Test Split:** Training మరియు Testing డేటాగా విభజించడం.
5. 🧠 **Model Creation:** Linear Regression Model ను సృష్టించడం.
6. 📚 **Model Training:** `fit()` ద్వారా Model కు Training Data ఇవ్వడం.
7. 🔮 **Prediction:** `predict()` ద్వారా కొత్త Output ను అంచనా వేయడం.
8. 📊 **Evaluation:** Evaluation Metrics తో Model పనితీరును పరీక్షించడం.

## 💻 9. Python Implementation

### Problem Statement

ఒక విద్యార్థి చదివిన గంటల ఆధారంగా అతనికి వచ్చే మార్కులను Predict చేయాలి.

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

ఇది విద్యార్థి చదివిన గంటల డేటా.

### Step 3: Create Target Data

```python
y = np.array([20, 35, 50, 65, 80])
```

ఇది విద్యార్థికి వచ్చిన మార్కుల డేటా.

### Step 4: Create Model

```python
model = LinearRegression()
```

Linear Regression Model ను సృష్టిస్తున్నాము.

### Step 5: Train Model

```python
model.fit(X, y)
```

`fit()` ఏమి చేస్తుంది?

- Input మరియు Output డేటాను పరిశీలిస్తుంది.
- వాటి మధ్య ఉన్న Linear Relationship ను నేర్చుకుంటుంది.
- Best-Fit Line కు అవసరమైన Coefficients ను కనుగొంటుంది.

### Step 6: Make Prediction

```python
prediction = model.predict([[6]])
```

ఇక్కడ 6 గంటలు చదివితే ఎన్ని మార్కులు వస్తాయో Predict చేయమని Model ను అడుగుతున్నాము.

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

### Expected Output

```text
Predicted Marks: [95.]
Intercept: 5.0
Slope: [15.]
```

మన Model నేర్చుకున్న Equation:

\[
y = 5 + 15x
\]

6 గంటలకు:

\[
y = 5 + 15(6) = 95
\]

## 📊 10. Model Evaluation Metrics

Model ఎంత బాగా Predict చేస్తుందో తెలుసుకోవడానికి Evaluation Metrics ఉపయోగిస్తాము.

| Metric | వివరణ |
|---|---|
| MAE | Absolute Errors యొక్క Average |
| MSE | Squared Errors యొక్క Average |
| RMSE | MSE యొక్క Square Root |
| R² Score | Model డేటాలోని Variation ను ఎంతవరకు వివరిస్తుందో తెలియజేస్తుంది |

### MAE – Mean Absolute Error

Actual మరియు Predicted Values మధ్య Absolute Difference యొక్క Average.

\[
MAE = \frac{1}{n}\sum |y_i-\hat{y}_i|
\]

### MSE – Mean Squared Error

Errors ను Square చేసి Average తీసుకుంటాము.

\[
MSE = \frac{1}{n}\sum (y_i-\hat{y}_i)^2
\]

### RMSE – Root Mean Squared Error

MSE యొక్క Square Root.

\[
RMSE = \sqrt{MSE}
\]

### R² Score

Model ఎంతవరకు Target Variation ను Explain చేస్తుందో సూచిస్తుంది.

- 1 = Perfect Fit
- 0 = Test Data Mean Prediction Baseline తో సమానం
- 0 కంటే తక్కువ = ఆ Baseline కంటే Model పనితీరు తక్కువగా ఉండవచ్చు

## ⚖️ 11. Advantages of Linear Regression

- ✅ అర్థం చేసుకోవడం సులభం.
- ✅ Training వేగంగా జరుగుతుంది.
- ✅ Numerical Prediction కు ఉపయోగకరం.
- ✅ Results ను Explain చేయడం సులభం.
- ✅ Baseline Model గా ఉపయోగించవచ్చు.

## ⚠️ 12. Disadvantages of Linear Regression

- ❌ Non-linear Relationships ను సరిగ్గా గుర్తించలేకపోవచ్చు.
- ❌ Outliers ప్రభావం చూపవచ్చు.
- ❌ సరైన Features ఎంచుకోవడం ముఖ్యం.
- ❌ Assumptions తప్పితే Model పనితీరు తగ్గవచ్చు.
- ❌ Features మధ్య ఎక్కువ Multicollinearity ఉంటే Coefficients అర్థం చేసుకోవడం కష్టం కావచ్చు.

## 📌 13. Assumptions of Linear Regression

1. **Linearity:** Input మరియు Output మధ్య Linear Relationship ఉండాలి.
2. **Independence:** Observations స్వతంత్రంగా ఉండాలి.
3. **Homoscedasticity:** Residuals యొక్క Variance సుమారుగా స్థిరంగా ఉండాలి.
4. **Normality of Residuals:** Statistical Inference కోసం Residuals సాధారణంగా Normal Distribution కు దగ్గరగా ఉండటం ఉపయోగకరం.
5. **No Perfect Multicollinearity:** Multiple Linear Regression లో Input Features మధ్య Perfect Linear Relationship ఉండకూడదు.

## 🔄 14. Linear Regression vs Logistic Regression

| Linear Regression | Logistic Regression |
|---|---|
| Regression Algorithm | Classification Algorithm |
| Numerical Values Predict చేస్తుంది | Classes Predict చేస్తుంది |
| Continuous Output | Categorical Output |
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

**Linear Regression అనేది గత డేటాలోని Linear Relationship ను నేర్చుకొని, కొత్త Input ఆధారంగా Numerical Output ను Predict చేసే Supervised Machine Learning Algorithm.**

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

**ఇదే Linear Regression Algorithm యొక్క ప్రాథమిక భావన మరియు Python Implementation.**