import pandas as pd
import numpy as np
import joblib
import shap
import lime
import lime.lime_tabular
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("🔍 GENERANDO EXPLICACIONES CON SHAP, LIME Y ATENCIÓN")
print("="*60)

# Cargar datos y modelos
print("\n📂 Cargando datos y modelos...")
df = pd.read_csv("data/botnet_dataset_balanceado.csv")
X = df[['Flow IAT Max', 'Bwd Packets/s']].values
y = df['Label'].values

scaler = joblib.load('data/scaler.pkl')
X_scaled = scaler.transform(X)

modelos = joblib.load('data/modelos_entrenados.pkl')
rf = modelos['Random Forest']
xgb = modelos['XGBoost']
mlp = modelos['MLP']

# Usar subconjunto pequeño
np.random.seed(42)
indices_muestra = np.random.choice(len(X), size=500, replace=False)
X_muestra = X[indices_muestra]
X_muestra_scaled = X_scaled[indices_muestra]
y_muestra = y[indices_muestra]

feature_names = ['Flow IAT Max', 'Bwd Packets/s']

print(f"📊 Usando {len(X_muestra)} muestras para explicaciones")

# ============================================
# 1. SHAP
# ============================================
print("\n" + "="*50)
print("📊 SHAP - Explicaciones")
print("="*50)

# Random Forest
explainer_rf = shap.TreeExplainer(rf)
shap_values_rf = explainer_rf.shap_values(X_muestra)

# Manejar formato SHAP
if isinstance(shap_values_rf, list):
    shap_rf = shap_values_rf[1]  # clase Botnet
else:
    shap_rf = shap_values_rf[:, :, 1] if len(shap_values_rf.shape) == 3 else shap_values_rf

shap_rf_imp = np.abs(shap_rf).mean(axis=0)

# XGBoost
explainer_xgb = shap.TreeExplainer(xgb)
shap_values_xgb = explainer_xgb.shap_values(X_muestra)

if isinstance(shap_values_xgb, list):
    shap_xgb = shap_values_xgb[1]
else:
    shap_xgb = shap_values_xgb

shap_xgb_imp = np.abs(shap_xgb).mean(axis=0)

print(f"  RF   → Flow IAT Max: {shap_rf_imp[0]:.4f} | Bwd Packets/s: {shap_rf_imp[1]:.4f}")
print(f"  XGBoost → Flow IAT Max: {shap_xgb_imp[0]:.4f} | Bwd Packets/s: {shap_xgb_imp[1]:.4f}")

# ============================================
# 2. LIME
# ============================================
print("\n" + "="*50)
print("📊 LIME - Explicaciones")
print("="*50)

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    X_muestra,
    feature_names=feature_names,
    class_names=['Benigno', 'Botnet'],
    mode='classification',
    random_state=42
)

# Procesar varias muestras Botnet
botnet_indices = np.where(y_muestra == 1)[0]
print(f"  Encontradas {len(botnet_indices)} muestras Botnet")

lime_importancias = {'Flow IAT Max': [], 'Bwd Packets/s': []}

for idx in botnet_indices[:10]:  # primeras 10
    exp = lime_explainer.explain_instance(X_muestra[idx], rf.predict_proba, num_features=2)
    for feature, weight in exp.as_list():
        if 'Flow IAT Max' in feature:
            lime_importancias['Flow IAT Max'].append(weight)
        elif 'Bwd Packets/s' in feature:
            lime_importancias['Bwd Packets/s'].append(weight)

lime_imp = [
    np.mean(lime_importancias['Flow IAT Max']) if lime_importancias['Flow IAT Max'] else 0,
    np.mean(lime_importancias['Bwd Packets/s']) if lime_importancias['Bwd Packets/s'] else 0
]

print(f"  LIME → Flow IAT Max: {lime_imp[0]:.4f} | Bwd Packets/s: {lime_imp[1]:.4f}")

# ============================================
# 3. Atención (gradientes MLP)
# ============================================
print("\n" + "="*50)
print("📊 ATENCIÓN (basada en pesos del MLP)")
print("="*50)

pesos_mlp = mlp.coefs_[0]
atencion_imp = np.abs(pesos_mlp).mean(axis=1)
atencion_imp = atencion_imp / atencion_imp.sum()

print(f"  Atención → Flow IAT Max: {atencion_imp[0]:.4f} | Bwd Packets/s: {atencion_imp[1]:.4f}")

# ============================================
# 4. Guardar resultados
# ============================================
print("\n" + "="*50)
print("💾 GUARDANDO EXPLICACIONES")
print("="*50)

explicaciones = {
    'shap_rf': shap_rf_imp.tolist(),
    'shap_xgb': shap_xgb_imp.tolist(),
    'lime': lime_imp,
    'atencion': atencion_imp.tolist(),
    'feature_names': feature_names
}

joblib.dump(explicaciones, 'data/explicaciones.pkl')
print("✅ Explicaciones guardadas en data/explicaciones.pkl")

# Resumen final
print("\n" + "="*50)
print("📋 RESUMEN DE EXPLICACIONES (Importancia para Botnet)")
print("="*50)
resumen = pd.DataFrame({
    'Feature': feature_names,
    'SHAP_RF': shap_rf_imp,
    'SHAP_XGB': shap_xgb_imp,
    'LIME': lime_imp,
    'Atención': atencion_imp
})
print(resumen.round(4))

# Calcular consenso simple
print("\n" + "="*50)
print("🤝 CONSENSO SIMPLE (Promedio)")
print("="*50)
consenso = (np.array(shap_rf_imp) + np.array(shap_xgb_imp) + np.array(lime_imp) + np.array(atencion_imp)) / 4
print(f"  Flow IAT Max: {consenso[0]:.4f}")
print(f"  Bwd Packets/s: {consenso[1]:.4f}")