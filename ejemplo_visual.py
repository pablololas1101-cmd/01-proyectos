import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
# Generar datos simples en 2D
X, y = make_classification(
    n_samples=300,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_clusters_per_class=1,
    class_sep=1.5,
    random_state=42
)
# Graficar
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolor='k')
plt.title("Datos generados con make_classification()")
plt.xlabel("Variable 1")
plt.ylabel("Variable 2")
plt.show()
