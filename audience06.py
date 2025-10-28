import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sqlalchemy import create_engine

# ==============================================
# 1️⃣ Conexión a MySQL usando SQLAlchemy
# ==============================================
user = "root"
password = "Clarisse1101."
host = "localhost"
database = "ventas_db"

engine = create_engine(f"mysql+pymysql://{user}:{password}@{host}/{database}")

# Leer tabla ventas
df = pd.read_sql("SELECT * FROM ventas", con=engine)

# ==============================================
# 2️⃣ Cálculos clave
# ==============================================
# Total ventas por año
total_ventas_2024 = df['ventas_2024'].sum()
total_ventas_2025 = df['ventas_2025'].sum()
crecimiento_total = ((total_ventas_2025 - total_ventas_2024) / total_ventas_2024) * 100

# Ventas por región
ventas_region = df.groupby('region')[['ventas_2024','ventas_2025']].sum()
ventas_region['crecimiento_%'] = ((ventas_region['ventas_2025'] - ventas_region['ventas_2024']) / ventas_region['ventas_2024']) * 100

# Producto con mayor crecimiento
df['crecimiento_%'] = ((df['ventas_2025'] - df['ventas_2024']) / df['ventas_2024']) * 100
top_producto = df.groupby('producto')['crecimiento_%'].mean().idxmax()
top_crecimiento = df.groupby('producto')['crecimiento_%'].mean().max()

# ==============================================
# 3️⃣ Storytelling automático
# ==============================================
print("📊 STORYTELLING DE VENTAS AUTOMÁTICO\n")
print(f"Las ventas totales aumentaron de {total_ventas_2024:,.0f} en 2024 a {total_ventas_2025:,.0f} en 2025, un crecimiento total de {crecimiento_total:.2f}%.\n")

print("Por región:")
for idx, row in ventas_region.iterrows():
    print(f"- {idx}: {row['ventas_2024']:,.0f} → {row['ventas_2025']:,.0f} ({row['crecimiento_%']:.2f}%)")

print(f"\nEl producto con mayor crecimiento promedio es '{top_producto}' con un incremento de {top_crecimiento:.2f}%.\n")

# ==============================================
# 4️⃣ Gráficos
# ==============================================
sns.set_style("whitegrid")

# a) Barras por región
ventas_region[['ventas_2024','ventas_2025']].plot(kind='bar', figsize=(8,5))
plt.title("Ventas por región: 2024 vs 2025")
plt.ylabel("Ventas")
plt.show()

# b) Crecimiento por producto
plt.figure(figsize=(8,5))
sns.barplot(x='producto', y='crecimiento_%', data=df, errorbar=None)
plt.title("Crecimiento % de ventas por producto")
plt.ylabel("Crecimiento (%)")
plt.show()

# c) Scatter ventas_2024 vs ventas_2025
plt.figure(figsize=(8,5))
sns.scatterplot(x='ventas_2024', y='ventas_2025', hue='region', s=100, data=df)
plt.title("Ventas 2024 vs 2025 por región")
plt.xlabel("Ventas 2024")
plt.ylabel("Ventas 2025")
plt.show()
