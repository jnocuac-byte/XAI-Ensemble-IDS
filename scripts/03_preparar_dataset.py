import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def preparar_dataset():
    print("📂 Cargando archivo Friday-Morning (Botnet)...")
    df = pd.read_csv("data/Friday-WorkingHours-Morning.pcap_ISCX.csv")
    
    print(f"Shape original: {df.shape}")
    
    # Limpiar nombres de columnas (quitar espacios al inicio/final)
    df.columns = df.columns.str.strip()
    
    # Seleccionar solo las columnas que nos interesan + la etiqueta
    columnas_necesarias = ['Flow IAT Max', 'Bwd Packets/s', 'Label']
    
    # Verificar que existan
    for col in columnas_necesarias:
        if col not in df.columns:
            raise ValueError(f"❌ Columna {col} no encontrada")
    
    df_filtrado = df[columnas_necesarias].copy()
    
    print(f"Shape filtrado: {df_filtrado.shape}")
    
    # Codificar etiquetas: BENIGN -> 0, Bot -> 1
    df_filtrado['Label'] = df_filtrado['Label'].map({'BENIGN': 0, 'Bot': 1})
    
    # Verificar que no haya valores nulos
    print(f"\nValores nulos por columna:")
    print(df_filtrado.isnull().sum())
    
    # Eliminar filas con nulos si los hay
    antes = len(df_filtrado)
    df_filtrado = df_filtrado.dropna()
    print(f"Filas eliminadas por nulos: {antes - len(df_filtrado)}")
    
    # Ver distribución de clases
    print(f"\nDistribución de clases:")
    print(df_filtrado['Label'].value_counts())
    print(f"Proporción Botnet: {df_filtrado['Label'].mean()*100:.2f}%")
    
    # Guardar dataset procesado
    df_filtrado.to_csv("data/botnet_dataset_filtrado.csv", index=False)
    print(f"\n✅ Dataset guardado en data/botnet_dataset_filtrado.csv")
    
    # También crear versión balanceada por sobremuestreo (opcional)
    df_benign = df_filtrado[df_filtrado['Label'] == 0]
    df_bot = df_filtrado[df_filtrado['Label'] == 1]
    
    # Sobremuestrear Botnet para que sea ~5% en lugar de 1%
    n_bot_deseado = int(len(df_benign) * 0.05)  # 5% de la clase benigna
    if len(df_bot) < n_bot_deseado:
        df_bot_sobremuestreado = df_bot.sample(n=n_bot_deseado, replace=True, random_state=42)
    else:
        df_bot_sobremuestreado = df_bot
    
    df_balanceado = pd.concat([df_benign, df_bot_sobremuestreado])
    df_balanceado = df_balanceado.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"\nDataset balanceado shape: {df_balanceado.shape}")
    print(f"Nueva proporción Botnet: {df_balanceado['Label'].mean()*100:.2f}%")
    
    df_balanceado.to_csv("data/botnet_dataset_balanceado.csv", index=False)
    print("✅ Dataset balanceado guardado")
    
    return df_filtrado, df_balanceado

if __name__ == "__main__":
    preparar_dataset()