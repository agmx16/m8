from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pandas as pd
import matplotlib.pyplot as plt

iris = load_iris()
X = StandardScaler().fit_transform(iris.data)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
df["Target"] = iris.target

for i, color in zip(range(3), ["red", "green", "blue"]):
    plt.scatter(df[df.Target == i].PC1,
                df[df.Target == i].PC2,
                color=color, label=iris.target_names[i], alpha=0.7)

plt.title("PCA on Iris Dataset (4 features to 2 features)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Species")
plt.grid()
plt.show()
