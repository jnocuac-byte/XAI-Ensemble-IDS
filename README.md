# XAI-Ensemble-IDS  
**Framework de Consenso Explicable (XAI-Ensemble) para Detección de Botnets en CIC-IDS2017**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![XAI](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME%20%7C%20Attention-orange)](#-métodos-xai)

> Un framework que combina **múltiples modelos** y **múltiples técnicas de explicabilidad** para generar un **consenso** sobre *por qué* un flujo de red es clasificado como Botnet.

---

## ✨ Resumen

Este proyecto implementa un **Framework de Consenso XAI** para detectar Botnets en tráfico de red usando el dataset **CIC-IDS2017**.  
En lugar de depender de un único modelo y una única explicación, aquí:

- Entrenamos **3 modelos**: Random Forest, XGBoost, MLP  
- Generamos explicaciones con **3 enfoques XAI**: SHAP, LIME y Atención  
- **Normalizamos** las explicaciones para compararlas “en la misma escala”  
- **Ponderamos** la importancia por la *confianza/rendimiento* del modelo  
- Construimos un **consenso final** y lo mostramos en un dashboard

---

## 🎯 Objetivo del Proyecto

Probar que la detección de Botnets no depende de “una sola variable suelta”, sino de un patrón:  
la interacción entre:

- `Flow IAT Max` (máximo tiempo entre paquetes en un flujo)
- `Bwd Packets/s` (paquetes por segundo en dirección de retorno)

---

## 🧾 Resultado Principal (Consenso)

| Feature | Importancia (Consenso) |
|--------|--------------------------|
| **Flow IAT Max** | **90.0%** |
| `Bwd Packets/s` | 10.0% |

**Interpretación:** El *tiempo máximo entre paquetes* aporta ~9× más evidencia que el *volumen de retorno* para detectar Botnets en este setup.

---

## 🧠 Métodos XAI

| Método | ¿Qué explica? | Ideal para |
|-------|----------------|-----------|
| **SHAP** | Contribución de features (global y local) basada en teoría de juegos | Explicaciones consistentes y comparables |
| **LIME** | Aproxima un modelo local simple para explicar una predicción puntual | Explicaciones rápidas por instancia |
| **Atención** | “Enfoque” interno (principalmente en redes) hacia features relevantes | Cuando se usa deep learning / MLP |

---

## 🗂️ Estructura del Repositorio

```text
XAI-Ensemble-IDS/
├── data/                           # Datasets y artefactos generados
│   ├── botnet_dataset_filtrado.csv
│   ├── botnet_dataset_balanceado.csv
│   ├── modelos_entrenados.pkl      # RF, XGB, MLP
│   ├── scaler.pkl                  # Escalador (MLP)
│   ├── explicaciones.pkl           # SHAP, LIME, Atención
│   ├── dashboard_consenso.png
│   ├── dashboard_completo.html
│   └── resultados_consenso.csv
│
├── notebooks/
│   └── 01_exploracion.ipynb
│
├── scripts/
│   ├── 01_descargar_dataset.py
│   ├── 02_explorar_botnet.py
│   ├── 03_preparar_dataset.py
│   ├── 04_entrenar_modelos.py
│   ├── 05_generar_explicaciones.py
│   └── 06_dashboard_consenso.py
│
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## ✅ Requisitos

- **Python >= 3.12**
- Dependencias en `requirements.txt`

Principales librerías:
- `pandas`, `numpy`
- `scikit-learn`, `xgboost`
- `shap`, `lime`
- `plotly`, `matplotlib`
- `joblib`, `jupyter`
- `kagglehub` (descarga del dataset)

---

## 🚀 Instalación

### 1) Clonar el repo
```bash
git clone https://github.com/jnocuac-byte/XAI-Ensemble-IDS.git
cd XAI-Ensemble-IDS
```

### 2) Crear y activar entorno virtual

**Linux / macOS**
```bash
python -m venv .venv
source .venv/bin/activate
```

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3) Instalar dependencias
```bash
pip install -r requirements.txt
```

---

## 🔑 Configurar Kaggle (descarga del CIC-IDS2017)

Este proyecto incluye un script para descargar el dataset desde Kaggle.

1. Crear cuenta en Kaggle  
2. Ir a **Settings → API → Create New Token**  
3. Descargar `kaggle.json` y ubicarlo en:

- Linux/macOS: `~/.kaggle/kaggle.json`
- Windows: `%USERPROFILE%\.kaggle\kaggle.json`

Asegúrate de que el archivo tenga permisos correctos (Linux/macOS):
```bash
chmod 600 ~/.kaggle/kaggle.json
```

---

## 🧪 Ejecución (pipeline completo)

### Opción A — Ejecutar scripts en orden
```bash
# 1. Descargar dataset (solo la primera vez)
python scripts/01_descargar_dataset.py

# 2. Exploración inicial
python scripts/02_explorar_botnet.py

# 3. Limpieza y balanceo
python scripts/03_preparar_dataset.py

# 4. Entrenamiento de modelos
python scripts/04_entrenar_modelos.py

# 5. Generar explicaciones XAI
python scripts/05_generar_explicaciones.py

# 6. Consenso + dashboard
python scripts/06_dashboard_consenso.py
```

### Opción B — Notebook
```bash
jupyter notebook notebooks/01_exploracion.ipynb
```

### Opción C — Ver resultados ya generados
```bash
# Dashboard interactivo (abre en navegador)
open data/dashboard_completo.html

# Imagen estática (para informe)
open data/dashboard_consenso.png

# Tabla final
cat data/resultados_consenso.csv
```

> En Windows, puedes abrir los archivos HTML/PNG haciendo doble clic o usando `start`.

---

## 📊 Resultados (resumen)

### Rendimiento de modelos (ejemplo)
| Modelo | F1-Score | MCC | Tiempo (s) |
|-------|----------|-----|------------|
| Random Forest | 0.7692 | 0.7808 | 6.53 |
| XGBoost | 0.7393 | 0.7503 | 0.51 |
| MLP | 0.3666 | 0.4485 | 72.17 |

### Importancias normalizadas (ejemplo)
| Feature | SHAP_RF | SHAP_XGB | LIME | Atención |
|--------|---------|----------|------|---------|
| Flow IAT Max | 1.00 | 1.00 | 0.00 | 1.00 |
| Bwd Packets/s | 0.00 | 0.00 | 1.00 | 0.00 |

### Consenso final (ponderado)
| Feature | Importancia |
|--------|-------------|
| Flow IAT Max | 90.0% |
| Bwd Packets/s | 10.0% |

---

## 📈 Visualizaciones

Artefactos generados en `data/`:

- `dashboard_fig1_comparacion.html`: comparación de métodos XAI  
- `dashboard_fig2_consenso.html`: consenso final ponderado  
- `dashboard_fig3_heatmap.html`: heatmap de contribuciones  
- `dashboard_completo.html`: dashboard unificado  
- `dashboard_consenso.png`: versión estática para informes  

---

## 📚 Dataset

**CIC-IDS2017** (Canadian Institute for Cybersecurity), tráfico real capturado durante 5 días (3–7 Julio 2017). Contiene:
- Tráfico normal (Lunes)
- Brute Force (Martes)
- DoS/DDoS (Miércoles)
- Web Attacks (Jueves mañana)
- Infiltration (Jueves tarde)
- **Botnet (Viernes mañana)** ← foco del proyecto
- Port Scan (Viernes tarde)

Referencia clásica:
- Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*. ICISSP 2018.

---

## 👥 Autores

| Autor | Rol |
|-------|-----|
| **Juan Nocua** ([@jnocuac-byte](https://github.com/jnocuac-byte)) | Entorno, descarga de datos, entrenamiento, SHAP, LIME |
| **David Heredia** ([@juanHerediaPro](https://github.com/juanHerediaPro)) | Preparación de datos, Atención (MLP), dashboard, documentación |

**Asignatura:** Laboratorio Taller – Proyecto Final  
**Semestre:** 7mo  
**Fecha:** Mayo 2026

---

## 📝 Licencia

MIT. Ver archivo [`LICENSE`](LICENSE).

---

## 📬 Contacto / Contribución

Si encuentras un bug, tienes una idea o quieres mejorar el framework:
- Abre un **Issue** en el repositorio
- O contacta a los autores (puedes añadir correos/enlaces aquí)

---

## 🙏 Agradecimientos

- Canadian Institute for Cybersecurity (CIC) por CIC-IDS2017  
- Scott Lundberg & Su-In Lee por SHAP  
- Marco Tulio Ribeiro y equipo por LIME  
- Profesor Santiago por la guía del proyecto  

---

> “Si esto detecta una Botnet, es un milagro; si compila, es una bendición.”
