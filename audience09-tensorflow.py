# tensorflow_example.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, accuracy_score

# -------------------------
# Dataset (idéntico)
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
df['crecimiento_%'] = (df['ventas_2025'] - df['ventas_2024']) / df['ventas_2024'] * 100
median_growth = df['crecimiento_%'].median()
df['high_growth'] = (df['crecimiento_%'] > median_growth).astype(int)
df_enc = pd.get_dummies(df.drop(columns=['crecimiento_%']), columns=['region','producto'], drop_first=True)

X = df_enc.drop(columns=['high_growth'])
y = df_enc['high_growth']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42, stratify=y)

# Construir modelo Keras
input_dim = X_train.shape[1]
model = models.Sequential([
    layers.Input(shape=(input_dim,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')  # salida binaria
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Entrenar
history = model.fit(X_train, y_train, epochs=80, batch_size=4, validation_split=0.2, verbose=0)

# Evaluación
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"TensorFlow - Test accuracy: {acc:.4f}, loss: {loss:.4f}")

# Predicción y reporte
y_prob = model.predict(X_test).ravel()
y_pred = (y_prob >= 0.5).astype(int)
print(classification_report(y_test, y_pred))
