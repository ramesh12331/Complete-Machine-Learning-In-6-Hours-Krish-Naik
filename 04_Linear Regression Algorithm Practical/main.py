from sklearn.datasets import fetch_california_housing

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
dataset = fetch_california_housing()

# Create DataFrame
data_set = pd.DataFrame(dataset.data, columns=dataset.feature_names)

# Add target column
data_set['Price'] = dataset.target

# Independent and dependent features
X = data_set.iloc[:,:-1] ## independent feature
y = data_set.iloc[:,-1] ## dependent feature

# Print results
print("Independent Features (X):")
print(X.head())

print("\nDependent Feature (y):")
print(y.head())

print("\nX Shape:", X.shape)
print("y Shape:", y.shape)

# train test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.33, random_state=42)

## Linear Regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)
mse = cross_val_score(lin_reg, X_train, y_train, scoring='neg_mean_squared_error', cv = 5)
print(mse)
mean_mse = np.mean(mse)
print(mean_mse)

# Ridge Regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
ridge = Ridge()

params = {'alpha':[1e-15, 1e-10, 1e-8, 1e-3, 1e-2, 1, 5, 10, 20]}
ridge_regressor = GridSearchCV(ridge, params, scoring='neg_mean_squared_error', cv=5)
ridge_regressor.fit(X_train,y_train)

print("Ridge",ridge_regressor.best_params_)
print(ridge_regressor.best_score_)


# Lasso Regression
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV

lasso = Lasso(max_iter=10000)

params = {
    'alpha': [0.001, 0.01, 0.1, 1, 5, 10, 20, 30, 50, 100]
}

lasso_regressor = GridSearchCV(
    lasso,
    params,
    scoring='neg_mean_squared_error',
    cv=5,
    n_jobs=-1
)

lasso_regressor.fit(X_train, y_train)

print("Lasso Best Parameters:", lasso_regressor.best_params_)
print("Lasso Best Score:", lasso_regressor.best_score_)

# ========================================
y_pred = lasso_regressor.predict(X_test)

from sklearn.metrics import r2_score

r2_score1 = r2_score(y_test, y_pred)

print(r2_score1)

# ==================================
y_pred = ridge_regressor.predict(X_test)

from sklearn.metrics import r2_score

r2_score1 = r2_score(y_test, y_pred)

print(r2_score1)

# ==================================
y_pred = lin_reg.predict(X_test)

from sklearn.metrics import r2_score

r2_score1 = r2_score(y_test, y_pred)

print(r2_score1)

