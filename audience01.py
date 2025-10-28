import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

# 1. Cargar datos
df = pd.read_csv('ventas.csv')

# 2. Resumen general
print(df.describe())
print(df.isnull().sum())

# 3. Correlaciones (solo numéricas)
sns.heatmap(df.select_dtypes(include='number').corr(), annot=True, cmap='coolwarm')
plt.show()

# 4. Prueba estadística
stat, p = stats.ttest_ind(df['ventas_2024'], df['ventas_2025'])
print("p-value:", p)

# 5. Conclusión
if p < 0.05:
    print("Existe diferencia significativa entre ambos años.")
else:
    print("No se observa diferencia significativa.")

