
# ============================================================
# LOGISTIC REGRESSION
# Project: Breast Cancer Classification
# Problem Type: Binary Classification
#
# Algorithm:
# 1. Logistic Regression
#
# Techniques:
# 1. Train-Test Split
# 2. Stratified Sampling
# 3. StandardScaler
# 4. Pipeline
# 5. GridSearchCV
# 6. Model Evaluation
# ============================================================


# ============================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================

import pandas as pd

# Load Breast Cancer dataset
from sklearn.datasets import load_breast_cancer

# Split dataset
from sklearn.model_selection import train_test_split

# Logistic Regression algorithm
from sklearn.linear_model import LogisticRegression

# Feature scaling
from sklearn.preprocessing import StandardScaler

# Combine scaling and model into one workflow
from sklearn.pipeline import Pipeline

# Hyperparameter tuning
from sklearn.model_selection import GridSearchCV

# Evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# STEP 2: LOAD DATASET
# ============================================================

# Load Breast Cancer dataset
df = load_breast_cancer()

# Display dataset information
print("Dataset Description:")
print(df.DESCR[:500])


# ============================================================
# STEP 3: CREATE INDEPENDENT FEATURES (X)
# ============================================================

# Convert dataset features into DataFrame
X = pd.DataFrame(
    df['data'],
    columns=df['feature_names']
)

# Display first five rows
print("\nIndependent Features (X):")
print(X.head())

# Display feature shape
print("\nX Shape:", X.shape)


# ============================================================
# STEP 4: CREATE DEPENDENT FEATURE (y)
# ============================================================

# Convert target values into Pandas Series
y = pd.Series(
    df['target'],
    name='Target'
)

# Display first five target values
print("\nDependent Feature (y):")
print(y.head())

# Display target shape
print("\ny Shape:", y.shape)


# ============================================================
# STEP 5: CHECK TARGET VALUE COUNTS
# ============================================================

# Count the number of samples in each class
val_count = y.value_counts()

print("\nTarget Value Counts:")
print(val_count)

# Dataset target labels:
# 0 = Malignant
# 1 = Benign


# ============================================================
# STEP 6: TRAIN-TEST SPLIT
# ============================================================

# Split dataset into training and testing data
#
# test_size=0.33:
# 33% testing data
# 67% training data
#
# random_state=42:
# Reproducible splitting
#
# stratify=y:
# Maintains class proportions in train and test data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42,
    stratify=y
)

# Display shapes
print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)


# ============================================================
# STEP 7: CREATE PIPELINE
# ============================================================

# Pipeline combines:
# 1. StandardScaler
# 2. Logistic Regression

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logistic', LogisticRegression(max_iter=5000))
])

# StandardScaler:
# Converts features to a similar scale.
#
# LogisticRegression:
# Performs binary classification.
#
# max_iter=5000:
# Allows enough iterations for model convergence.


# ============================================================
# STEP 8: HYPERPARAMETER TUNING
# ============================================================

# C controls regularization strength.
# Smaller C = stronger regularization.
# Larger C = weaker regularization.

params = {
    'logistic__C': [0.01, 0.1, 1, 5, 10, 100]
}

# GridSearchCV:
# Tests different C values.
#
# cv=5:
# Uses 5-Fold Cross-Validation.
#
# scoring='f1':
# Selects the model with the best F1 Score.
#
# n_jobs=-1:
# Uses available CPU cores.

model = GridSearchCV(
    pipeline,
    param_grid=params,
    scoring='f1',
    cv=5,
    n_jobs=-1
)


# ============================================================
# STEP 9: MODEL TRAINING
# ============================================================

# Train the pipeline and find the best C value
model.fit(X_train, y_train)

# Display best hyperparameter
print("\nBest Parameters:")
print(model.best_params_)

# Display best cross-validation F1 score
print("\nBest Cross-Validation F1 Score:")
print(model.best_score_)


# ============================================================
# STEP 10: MODEL PREDICTION
# ============================================================

# Predict target values using testing features
y_pred = model.predict(X_test)

# Display predicted values
print("\nPredicted Values:")
print(y_pred)


# ============================================================
# STEP 11: MODEL EVALUATION
# ============================================================

# Accuracy Score
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy Score:")
print(accuracy)


# F1 Score
f1 = f1_score(y_test, y_pred)

print("\nF1 Score:")
print(f1)


# Confusion Matrix
con_metric = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(con_metric)


# Classification Report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=df['target_names']
))


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Dataset          : Breast Cancer Dataset")

print("Problem Type     : Binary Classification")

print("Total Records    :", X.shape[0])

print("Total Features   :", X.shape[1])

print("Target Column    : Target")

print("\nTarget Classes:")
print("0 = Malignant")
print("1 = Benign")

print("\nAlgorithm Used:")
print("Logistic Regression")

print("\nTechniques Used:")
print("1. Train-Test Split")
print("2. Stratified Sampling")
print("3. StandardScaler")
print("4. Pipeline")
print("5. GridSearchCV")
print("6. 5-Fold Cross-Validation")

print("\nBest Hyperparameter:")
print(model.best_params_)

print("\nEvaluation Results:")
print("Accuracy Score:", round(accuracy, 4))
print("F1 Score      :", round(f1, 4))
print("Best CV F1    :", round(model.best_score_, 4))

print("\nImportant Functions:")
print("1. load_breast_cancer()")
print("2. train_test_split()")
print("3. StandardScaler()")
print("4. Pipeline()")
print("5. GridSearchCV()")
print("6. model.fit()")
print("7. model.predict()")
print("8. accuracy_score()")
print("9. f1_score()")
print("10. confusion_matrix()")
print("11. classification_report()")

print("\nMachine Learning Workflow:")
print("Load Dataset")
print("      ↓")
print("Separate X and y")
print("      ↓")
print("Check Target Counts")
print("      ↓")
print("Train-Test Split")
print("      ↓")
print("StandardScaler")
print("      ↓")
print("Logistic Regression")
print("      ↓")
print("GridSearchCV")
print("      ↓")
print("Model Training")
print("      ↓")
print("Prediction")
print("      ↓")
print("Model Evaluation")

print("\n========== PROGRAM COMPLETED ==========")
