import pandas as pd
import sqlite3

# ==============================================
# 1️⃣ Crear una base de datos SQLite de ejemplo
# ==============================================
conn = sqlite3.connect(':memory:')  # BD temporal en memoria

# Crear una tabla de ventas con algunos valores faltantes
data = {
    'region': ['Norte', 'Centro', 'Sur', 'Centro', 'Norte', 'Sur', None],
    'producto': ['Notebook', 'Tablet', 'Smartphone', 'Tablet', None, 'Notebook', 'Smartphone'],
    'ventas_2024': [125000, 182000, 99000, None, 121000, 67000, 155000],
    'ventas_2025': [138000, 190500, 110500, 82500, None, 70500, 165000],
    'clientes_2024': [85, 120, 70, 60, 88, None, 95]
}

df_original = pd.DataFrame(data)
df_original.to_sql('ventas', conn, index=False, if_exists='replace')

# ==============================================
# 2️⃣ Leer datos desde SQL usando pd.read_sql()
# ==============================================
query = "SELECT * FROM ventas"
df = pd.read_sql(query, conn)

print("\n✅ Datos cargados desde la base de datos:")
print(df.head())

# ==============================================
# 3️⃣ Diagnóstico de estructura y calidad
# ==============================================
print("\n📊 Diagnóstico de estructura y calidad:")
print(df.info())             # estructura del DataFrame
print(df.describe())         # resumen estadístico
print("\nValores faltantes por columna:")
print(df.isnull().sum())     # conteo de nulos por columna

# ==============================================
# 4️⃣ Tratamiento de valores faltantes
# ==============================================

# Reemplazar valores nulos de 'ventas_2024' y 'ventas_2025' con la media
df['ventas_2024'].fillna(df['ventas_2024'].mean(), inplace=True)
df['ventas_2025'].fillna(df['ventas_2025'].mean(), inplace=True)

# Eliminar filas donde 'producto' o 'region' sean nulos
df.dropna(subset=['producto', 'region'], inplace=True)

print("\n🧹 Datos luego del tratamiento de nulos:")
print(df)

# ==============================================
# 5️⃣ Agregaciones y resúmenes
# ==============================================

# Calcular ventas promedio por región
resumen_region = df.groupby('region')[['ventas_2024', 'ventas_2025']].mean().reset_index()

# Calcular crecimiento promedio de ventas por producto
df['crecimiento_%'] = ((df['ventas_2025'] - df['ventas_2024']) / df['ventas_2024']) * 100
resumen_producto = df.groupby('producto')['crecimiento_%'].agg(['mean', 'count']).reset_index()

print("\n📈 Promedio de ventas por región:")
print(resumen_region)

print("\n📈 Crecimiento promedio de ventas por producto:")
print(resumen_producto)

# ==============================================
# 6️⃣ Cerrar la conexión
# ==============================================
conn.close()
