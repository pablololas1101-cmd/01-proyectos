# xgboost_example.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import numpy as np

# -------------------------
# Dataset sintético (mismo esquema que antes)
# -------------------------
data = {
    'region': ['Norte','Centro','Sur','Norte','Centro','Sur','Norte','Centro','Sur','Norte'],
    'producto': ['Notebook','Notebook','Notebook','Tablet','Tablet','Tablet','Smartphone','Smartphone','Smartphone','Accesorios'],
    'ventas_2024': [125000,182000,99000,76000,121000,67000,155000,210000,130000,45000],
    'ventas_2025': [138000,190500,110500,82500,130000,70500,165000,225000,142000,50500],
    'clientes_2024': [85,120,70,60,88,55,95,140,90,40],
    'clientes_2025': [97,132,83,64,96,59,103,152,97,45]
}
df = pd.DataFrame(data)

# Feature engineering: crecimiento %
df['crecimiento_%'] = (df['ventas_2025'] - df['ventas_2024']) / df['ventas_2024'] * 100

# Objetivo binario: 1 si crecimiento > mediana, 0 otherwise
median_growth = df['crecimiento_%'].median()
df['high_growth'] = (df['crecimiento_%'] > median_growth).astype(int)

# One-hot encode categóricas
df_enc = pd.get_dummies(df.drop(columns=['crecimiento_%']), columns=['region','producto'], drop_first=True)

# Separar X,y
X = df_enc.drop(columns=['high_growth'])
y = df_enc['high_growth']

# Escalado
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42, stratify=y)

# XGBoost classifier
# model = xgb.XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss', random_state=42)
model = xgb.XGBClassifier(n_estimators=100, eval_metric='logloss', random_state=42)
model.fit(X_train, y_train)

# Predicciones y evaluación
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=1))

# Feature importance (por gain)
importances = model.get_booster().get_score(importance_type='gain')
# map feature indices to names
feature_names = X.columns.tolist()
# xgboost returns f0, f1... keys
feat_imp = {feature_names[int(k[1:])]: v for k, v in importances.items()}
print("Feature importance (gain):", feat_imp)
