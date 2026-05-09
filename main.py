import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# 1. Load Dataset
# -----------------------------
data = pd.read_csv("data/train_FD001.txt", sep=" ", header=None)

# Drop empty columns (important for this dataset)
data = data.dropna(axis=1)

print("✅ Data loaded successfully")
print(data.head())


# -----------------------------
# 2. Create RUL (Remaining Useful Life)
# -----------------------------
data['RUL'] = data.groupby(0)[1].transform(max) - data[1]


# -----------------------------
# 3. Create Target Label
# -----------------------------
# 1 = failure soon, 0 = normal
data['failure'] = data['RUL'].apply(lambda x: 1 if x < 30 else 0)


# -----------------------------
# 4. Select Features
# -----------------------------
X = data.iloc[:, 5:26]   # sensor columns
y = data['failure']


# -----------------------------
# 5. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -----------------------------
# 6. Train Model
# -----------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("✅ Model trained successfully")


# -----------------------------
# 7. Prediction 
# -----------------------------
pred = model.predict(X_test)


# -----------------------------
# 8. Accuracy
# -----------------------------
accuracy = accuracy_score(y_test, pred)
print("🎯 Accuracy:", accuracy)


# -----------------------------
# 9. Failure Probability
# -----------------------------
prob = model.predict_proba(X_test)

print("🔮 Sample Failure Probabilities:")
print(prob[:5]) 