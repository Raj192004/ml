import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
data1 = np.random.normal(20, 5, 4000)
data2 = np.random.normal(40, 5, 8000)
data = np.hstack((data1, data2)).reshape(-1, 1)
plt.hist(data, bins=50)
plt.title("Mixed Data")
plt.show()
model = GaussianMixture(n_components=2)
model.fit(data)
# Predict cluster labels
labels = model.predict(data)
print("First 20 labels:", labels[:20])
print("Last 20 labels:", labels[-20:])