
# ============================================================
# CALIFORNIA HOUSING PRICE PREDICTION
#
# Algorithms:
# 1. Linear Regression
# 2. Ridge Regression
# 3. Lasso Regression
#
# Techniques:
# 1. Train-Test Split
# 2. Cross-Validation
# 3. GridSearchCV
# 4. R2 Score
# ============================================================


# ============================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================

import numpy as np
import pandas as pd

# Import California Housing dataset
from sklearn.datasets import fetch_california_housing

# Split dataset into training and testing data
from sklearn.model_selection import train_test_split

# Import regression algorithms
from sklearn.linear_model import LinearRegression, Ridge, Lasso

# Cross-validation and hyperparameter tuning
from sklearn.model_selection import cross_val_score, GridSearchCV

# Model evaluation
from sklearn.metrics import r2_score


# ============================================================
# STEP 2: LOAD DATASET
# ============================================================

# Load California Housing dataset
dataset = fetch_california_housing()

# Convert dataset into a Pandas DataFrame
data_set = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

# Add target column
# Target represents median house value in units of $100,000
data_set['Price'] = dataset.target

# Display first five rows
print("Dataset:")
print(data_set.head())


# ============================================================
# STEP 3: SEPARATE FEATURES AND TARGET
# ============================================================

# Independent features (X)
# All columns except the last column
X = data_set.iloc[:, :-1]

# Dependent feature (y)
# Last column: Price
y = data_set.iloc[:, -1]

print("\nIndependent Features (X):")
print(X.head())

print("\nDependent Feature (y):")
print(y.head())

# Display dataset dimensions
print("\nX Shape:", X.shape)
print("y Shape:", y.shape)


# ============================================================
# STEP 4: TRAIN-TEST SPLIT
# ============================================================

# 67% data for training
# 33% data for testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42
)

print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)


# ============================================================
# STEP 5: LINEAR REGRESSION
# ============================================================

# Create Linear Regression model
lin_reg = LinearRegression()

# Train the model using training data
lin_reg.fit(X_train, y_train)

# Perform 5-Fold Cross-Validation
# scoring='neg_mean_squared_error' returns negative MSE values
mse = cross_val_score(
    lin_reg,
    X_train,
    y_train,
    scoring='neg_mean_squared_error',
    cv=5
)

print("\nLinear Regression Cross-Validation Scores:")
print(mse)

# Convert negative MSE into positive MSE
mean_mse = -np.mean(mse)

print("Mean Cross-Validation MSE:", mean_mse)


# ============================================================
# STEP 6: RIDGE REGRESSION
# ============================================================

# Create Ridge Regression model
ridge = Ridge()

# Different alpha values to test
# Alpha controls the strength of regularization
params = {
    'alpha': [1e-15, 1e-10, 1e-8, 1e-3, 1e-2, 1, 5, 10, 20]
}

# GridSearchCV tests different alpha values
# using 5-Fold Cross-Validation
ridge_regressor = GridSearchCV(
    ridge,
    params,
    scoring='neg_mean_squared_error',
    cv=5
)

# Train and find the best alpha value
ridge_regressor.fit(X_train, y_train)

print("\nRidge Regression Results:")

# Display best alpha value
print("Best Parameters:", ridge_regressor.best_params_)

# Display best cross-validation score
print("Best Negative MSE:", ridge_regressor.best_score_)


# ============================================================
# STEP 7: LASSO REGRESSION
# ============================================================

# Create Lasso model
# max_iter increases the maximum number of iterations
lasso = Lasso(max_iter=10000)

# Alpha values to test
params = {
    'alpha': [0.001, 0.01, 0.1, 1, 5, 10, 20, 30, 50, 100]
}

# GridSearchCV tests different alpha values
lasso_regressor = GridSearchCV(
    lasso,
    params,
    scoring='neg_mean_squared_error',
    cv=5,
    n_jobs=-1
)

# Train and find the best alpha value
lasso_regressor.fit(X_train, y_train)

print("\nLasso Regression Results:")

# Display best alpha value
print("Best Parameters:", lasso_regressor.best_params_)

# Display best cross-validation score
print("Best Negative MSE:", lasso_regressor.best_score_)


# ============================================================
# STEP 8: EVALUATE LASSO REGRESSION
# ============================================================

# Predict house prices using test data
lasso_pred = lasso_regressor.predict(X_test)

# Calculate R2 Score
lasso_r2 = r2_score(y_test, lasso_pred)

print("\nLasso Regression R2 Score:", lasso_r2)


# ============================================================
# STEP 9: EVALUATE RIDGE REGRESSION
# ============================================================

# Predict house prices using test data
ridge_pred = ridge_regressor.predict(X_test)

# Calculate R2 Score
ridge_r2 = r2_score(y_test, ridge_pred)

print("\nRidge Regression R2 Score:", ridge_r2)


# ============================================================
# STEP 10: EVALUATE LINEAR REGRESSION
# ============================================================

# Predict house prices using test data
linear_pred = lin_reg.predict(X_test)

# Calculate R2 Score
linear_r2 = r2_score(y_test, linear_pred)

print("\nLinear Regression R2 Score:", linear_r2)


# ============================================================
# STEP 11: COMPARE ALL THREE MODELS
# ============================================================

print("\n========== MODEL COMPARISON ==========")

print("Linear Regression R2 Score:", linear_r2)
print("Ridge Regression R2 Score:", ridge_r2)
print("Lasso Regression R2 Score:", lasso_r2)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Dataset       : California Housing Dataset")

print("Total Features:", X.shape[1])

print("Target        : Price")

print("Total Records :", X.shape[0])

print("\nAlgorithms Used:")
print("1. Linear Regression")
print("2. Ridge Regression")
print("3. Lasso Regression")

print("\nTechniques Used:")
print("1. Train-Test Split")
print("2. 5-Fold Cross-Validation")
print("3. GridSearchCV")
print("4. R2 Score")

print("\nImportant Functions:")
print("1. fetch_california_housing()")
print("2. train_test_split()")
print("3. model.fit()")
print("4. cross_val_score()")
print("5. GridSearchCV()")
print("6. model.predict()")
print("7. r2_score()")

print("\nFinal Model R2 Scores:")
print("Linear Regression:", round(linear_r2, 4))
print("Ridge Regression :", round(ridge_r2, 4))
print("Lasso Regression :", round(lasso_r2, 4))

print("\nMachine Learning Workflow:")
print("Load Dataset")
print("      ↓")
print("Separate X and y")
print("      ↓")
print("Train-Test Split")
print("      ↓")
print("Train Linear Regression")
print("      ↓")
print("Train Ridge Regression")
print("      ↓")
print("Train Lasso Regression")
print("      ↓")
print("Evaluate Models using R2 Score")
print("      ↓")
print("Compare Model Performance")

print("\n========== PROGRAM COMPLETED ==========")
