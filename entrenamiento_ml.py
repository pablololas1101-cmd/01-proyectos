# entrenamiento_ml.py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1️⃣ Crear un dataset de ejemplo
x, y = make_classification(
    n_samples=500,      # número de filas
    n_features=2,       # columnas (para poder graficar)
    n_informative=2,
    n_redundant=0,
    random_state=42
)

# 2️⃣ Dividir en entrenamiento y prueba
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# 3️⃣ Entrenar el modelo
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(x_train, y_train)

# 4️⃣ Evaluar el modelo
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Precisión del modelo: {accuracy:.2f}")

# 5️⃣ Visualizar los datos y la frontera de decisión
plt.figure(figsize=(10, 6))
sns.scatterplot(x=x_test[:, 0], y=x_test[:, 1], hue=y_pred, palette="coolwarm", s=60, edgecolor='k')
plt.title("Predicciones del modelo Random Forest")
plt.xlabel("Característica 1")
plt.ylabel("Característica 2")
plt.show()

# 6️⃣ Mostrar matriz de confusión
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Matriz de Confusión")
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.show()

