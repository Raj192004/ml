# Experiment 4: Logistic Regression

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# Sample Dataset
data = pd.DataFrame({
    'Age': [22, 25, 47, 52, 46, 56, 48, 55, 60, 62],
    'Salary': [25000, 32000, 52000, 64000, 58000, 72000, 61000, 70000, 80000, 85000],
    'Purchased': [0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
})

# Features and Target
X = data[['Age', 'Salary']]
y = data['Purchased']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# Predict New Customer
new_data = [[40, 50000]]
prediction = model.predict(new_data)

print("Prediction for Age=40 Salary=50000 :", prediction[0])

# Visualization
sns.scatterplot(x='Age', y='Salary', hue='Purchased', data=data, s=100)
plt.title("Logistic Regression Dataset")
plt.show()