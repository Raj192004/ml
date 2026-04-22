import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
df = pd.read_csv(url, names=[
    "sepal length", "sepal width", "petal length", "petal width", "target"
])
X = df.iloc[:, :-1]
X = StandardScaler().fit_transform(X)
pca = PCA(2)
X_pca = pca.fit_transform(X)
plt.scatter(X_pca[:,0], X_pca[:,1], c=pd.factorize(df["target"])[0])
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA - Iris")
plt.show()
print("Variance:", pca.explained_variance_ratio_)