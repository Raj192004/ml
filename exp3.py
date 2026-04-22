# Experiment 3: Linear Regression

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Sample Dataset
data = pd.DataFrame({
    'Experience': [1, 2, 3, 4, 5, 6, 7, 8],
    'Salary': [25000, 30000, 35000, 40000, 45000, 50000, 55000, 60000]
})

# Features and Target
X = data[['Experience']]
y = data['Salary']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Results
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict New Value
exp = 10
predicted_salary = model.predict([[exp]])
print("Predicted Salary for", exp, "years experience =", predicted_salary[0])

# Graph
plt.scatter(X, y, color='blue')
plt.plot(X, model.predict(X), color='red')
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.title("Linear Regression")
plt.show()