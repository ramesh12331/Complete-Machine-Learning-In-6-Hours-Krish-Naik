

from sklearn.datasets import load_breast_cancer
import pandas as pd

# Load Dataset
df = load_breast_cancer()

# Independent Features
X = pd.DataFrame(
    df['data'],
    columns=df['feature_names']
)

print(X.head())

# Dependent Feature
y = pd.Series(df['target'], name='Target')

print(y.head())

# Target Value Counts
val_count = y.value_counts()
print(val_count)


# Train Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42,
    stratify=y
)


# Logistic Regression with StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logistic', LogisticRegression(max_iter=5000))
])


# Hyperparameter Tuning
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

# Model Training
model.fit(X_train, y_train)

print("Best Parameters:", model.best_params_)
print("Best Score:", model.best_score_)


# Prediction
y_pred = model.predict(X_test)


# Evaluation
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred))

print("F1 Score:", f1_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))

y_pred = model.predict(X_test)
print(y_pred)

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
con_metric = confusion_matrix(y_test, y_pred)
print(con_metric)

acc = accuracy_score(y_test, y_pred)
print(acc)

print(classification_report(y_test, y_pred))