import pandas as pd
import mysql.connector

# ==============================================
# 1️⃣ Conexión a la base de datos MySQL
# ==============================================
conn = mysql.connector.connect(
    host="localhost",        # Cambia si tu servidor MySQL está en otra máquina
    user="root",             # Tu usuario MySQL
    password="Clarisse1101.",# Tu contraseña
    database="ventas_db"     # Nombre de la base de datos
)

# ==============================================
# 2️⃣ Leer datos desde la tabla 'ventas'
# ==============================================
query = "SELECT  id, region, producto, ventas_2024, ventas_2025, clientes_2024, clientes_2025 FROM ventas"
df = pd.read_sql(query, conn)

print("\n✅ Datos cargados desde MySQL:")
print(df.head())

# ==============================================
# 3️⃣ Diagnóstico de estructura y calidad
# ==============================================
print("\n📊 Diagnóstico de estructura y calidad:")
print(df.info())
print(df.describe())
print("\nValores faltantes por columna:")
print(df.isnull().sum())

# ==============================================
# 4️⃣ Tratamiento de valores faltantes
# ==============================================
# Reemplazar nulos numéricos con la media
num_cols = df.select_dtypes(include='number').columns
for col in num_cols:
    df[col].fillna(df[col].mean(), inplace=True)

# Eliminar filas donde 'region' o 'producto' sean nulas
df.dropna(subset=['region','producto'], inplace=True)

print("\n🧹 Datos luego del tratamiento de nulos:")
print(df)

# ==============================================
# 5️⃣ Agregaciones y resúmenes
# ==============================================
# Promedio de ventas por región
resumen_region = df.groupby('region')[['ventas_2024','ventas_2025']].mean().reset_index()

# Crecimiento promedio de ventas por producto
df['crecimiento_%'] = ((df['ventas_2025'] - df['ventas_2024']) / df['ventas_2024']) * 100
resumen_producto = df.groupby('producto')['crecimiento_%'].agg(['mean','count']).reset_index()

print("\n📈 Promedio de ventas por región:")
print(resumen_region)

print("\n📈 Crecimiento promedio de ventas por producto:")
print(resumen_producto)

# ==============================================
# 6️⃣ Cerrar conexión
# ==============================================
conn.close()
