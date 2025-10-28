import pandas as pd
import mysql.connector

# Conexión
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Clarisse1101.",
    database="ventas_db"
)

# Leer tabla con pandas
df = pd.read_sql("SELECT * FROM ventas", conn)
print(df.head())

conn.close()
