import pandas as pd
import os

# Ruta al archivo de Friday Morning (Botnet)
archivo = "data/Friday-WorkingHours-Morning.pcap_ISCX.csv"

print("📂 Cargando archivo...")
df = pd.read_csv(archivo)

print(f"\n✅ Filas: {df.shape[0]:,}")
print(f"✅ Columnas: {df.shape[1]}")

print("\n📋 Nombres de las primeras 10 columnas:")
for col in df.columns[:10]:
    print(f"  - {col}")

print("\n🔍 Buscando 'Flow IAT Max' y 'Bwd Packets/s':")
iat_col = [c for c in df.columns if "IAT" in c and "Max" in c]
bwd_col = [c for c in df.columns if "Bwd Packets/s" in c]

print(f"  Flow IAT Max encontrada: {iat_col}")
print(f"  Bwd Packets/s encontrada: {bwd_col}")

print("\n🏷️ Valores únicos en la columna de etiqueta (Label):")
print(df[' Label'].value_counts())

print("\n📊 Muestra de datos (primeras 3 filas):")
print(df.head(3))