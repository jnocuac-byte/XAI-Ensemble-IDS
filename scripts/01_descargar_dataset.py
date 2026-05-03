"""Paso 1: Descargar dataset CIC-IDS2017 desde Kaggle"""
import kagglehub
import os
import shutil

def descargar_dataset():
    print("Descargando dataset...")
    # Descargar última versión
    path_origen = kagglehub.dataset_download("chethuhn/network-intrusion-dataset")
    print(f"Dataset descargado en: {path_origen}")
    
    # Ver qué archivos hay
    print("\nArchivos disponibles:")
    for f in os.listdir(path_origen):
        print(f"  - {f}")
    
    # Copiar a nuestra carpeta data/
    destino = "data/"
    os.makedirs(destino, exist_ok=True)
    
    for archivo in os.listdir(path_origen):
        origen_path = os.path.join(path_origen, archivo)
        destino_path = os.path.join(destino, archivo)
        if os.path.isfile(origen_path):
            shutil.copy(origen_path, destino_path)
            print(f"Copiado: {archivo} -> data/")
    
    return path_origen

if __name__ == "__main__":
    descargar_dataset()