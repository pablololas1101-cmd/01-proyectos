import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

# ==============================================
# 1️⃣ Dataset de ejemplo
# ==============================================
data = {
    'region': ['Norte','Centro','Sur','Norte','Centro','Sur','Norte','Centro','Sur','Norte'],
    'producto': ['Notebook','Notebook','Notebook','Tablet','Tablet','Tablet','Smartphone','Smartphone','Smartphone','Accesorios'],
    'ventas_2024': [125000,182000,99000,76000,121000,67000,155000,210000,130000,45000],
    'ventas_2025': [138000,190500,110500,82500,130000,70500,165000,225000,142000,50500],
    'clientes_2024': [85,120,70,60,88,55,95,140,90,40],
    'clientes_2025': [97,132,83,64,96,59,103,152,97,45]
}

df = pd.DataFrame(data)

# ==============================================
# 2️⃣ Convertir variables categóricas en numéricas
# ==============================================
df_encoded = pd.get_dummies(df, columns=['region','producto'], drop_first=True)

# ==============================================
# 3️⃣ Normalizar datos
# ==============================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_encoded)

# ==============================================
# 4️⃣ Reducir dimensionalidad (PCA)
# ==============================================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print("\nExplained variance ratio PCA:", pca.explained_variance_ratio_)

plt.scatter(X_pca[:,0], X_pca[:,1])
plt.title("PCA - Datos reducidos a 2 dimensiones")
plt.xlabel("Componente 1")
plt.ylabel("Componente 2")
plt.show()

# ==============================================
# 5️⃣ Detectar clusters (KMeans)
# ==============================================
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# Añadir cluster al DataFrame original y al codificado
df['cluster'] = clusters
df_encoded['cluster'] = clusters

# Visualizar clusters en PCA
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=clusters, palette='Set2', s=100)
plt.title("Clusters detectados con KMeans")
plt.show()

# ============================================

