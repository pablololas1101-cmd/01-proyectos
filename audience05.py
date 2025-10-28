import pandas as pd
import mysql.connector
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm

# ==============================================
# 1️⃣ Conexión a MySQL
# ==============================================
conn = mysql.connector.connect(
    host="localhost",        # Cambiar si es remoto
    user="root",             # Usuario MySQL
    password="Clarisse1101.",# Contraseña
    database="ventas_db"     # Nombre de la base de datos
)

# ==============================================
# 2️⃣ Leer tabla 'ventas' con pd.read_sql()
# ==============================================
query = "SELECT * FROM ventas"
df = pd.read_sql(query, conn)
conn.close()  # cerrar conexión

print("\n✅ Datos cargados desde MySQL:")
print(df.head())

# ==============================================
# 3️⃣ Medidas de tendencia y dispersión
# ==============================================
num_cols = ['ventas_2024','ventas_2025','clientes_2024','clientes_2025']

print("\n📊 Medidas de tendencia y dispersión:")
for col in num_cols:
    print(f"\nColumna: {col}")
    print("Media:", df[col].mean())
    print("Mediana:", df[col].median())
    print("Moda:", df[col].mode()[0])
    print("Desviación estándar:", df[col].std())
    print("Varianza:", df[col].var())
    print("Mínimo:", df[col].min())
    print("Máximo:", df[col].max())

# ==============================================
# 4️⃣ Correlaciones entre variables numéricas
# ==============================================
corr_matrix = df[num_cols].corr()
print("\n📈 Matriz de correlaciones:")
print(corr_matrix)

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title("Correlaciones entre variables")
plt.show()

# ==============================================
# 5️⃣ Patrones y relaciones visuales
# ==============================================
# Scatter plot ventas 2024 vs 2025
sns.scatterplot(x='ventas_2024', y='ventas_2025', hue='region', data=df, s=100)
plt.title("Ventas 2024 vs 2025 por región")
plt.show()

# Histograma de ventas_2024
sns.histplot(df['ventas_2024'], kde=True, bins=5)
plt.title("Distribución de ventas 2024")
plt.show()

# Boxplot de ventas_2024 por producto
sns.boxplot(x='producto', y='ventas_2024', data=df)
plt.title("Ventas 2024 por producto")
plt.show()

# ==============================================
# 6️⃣ Pruebas de hipótesis
# ==============================================
# Test t de muestras relacionadas: ventas_2024 vs ventas_2025
stat, p = stats.ttest_rel(df['ventas_2024'], df['ventas_2025'])
print("\n🔬 Prueba t de muestras relacionadas:")
print("t-statistic:", stat)
print("p-value:", p)
if p < 0.05:
    print("Resultado: Diferencia significativa entre ventas_2024 y ventas_2025")
else:
    print("Resultado: No hay diferencia significativa entre ventas_2024 y ventas_2025")

# ==============================================
# 7️⃣ Regresión lineal básica (ventas_2025 ~ ventas_2024)
# ==============================================
X = df['ventas_2024']
y = df['ventas_2025']

# Agregar constante para el intercepto
X_const = sm.add_constant(X)

model = sm.OLS(y, X_const).fit()  #-- Mínimos cuadrados ordinarios
print("\n📉 Resumen regresión lineal:")
print(model.summary())

# Gráfico de regresión
plt.scatter(X, y, color='blue', label='Datos')
plt.plot(X, model.predict(X_const), color='red', label='Regresión lineal')
plt.xlabel('Ventas 2024')
plt.ylabel('Ventas 2025')
plt.title('Regresión lineal: Ventas 2025 vs Ventas 2024')
plt.legend()
plt.show()
