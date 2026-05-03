import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.preprocessing import StandardScaler
import time
import warnings
warnings.filterwarnings('ignore')

print("📂 Cargando dataset balanceado...")
df = pd.read_csv("data/botnet_dataset_balanceado.csv")

X = df[['Flow IAT Max', 'Bwd Packets/s']].values
y = df['Label'].values

# Escalar características (importante para MLP)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📊 Dataset:")
print(f"  Entrenamiento: {X_train.shape[0]} muestras")
print(f"  Prueba: {X_test.shape[0]} muestras")

resultados = {}
modelos = {}

# 1. Random Forest
print("\n🌲 Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
start = time.time()
rf.fit(X_train, y_train)
rf_time = time.time() - start
rf_pred = rf.predict(X_test)
resultados['Random Forest'] = {
    'f1': f1_score(y_test, rf_pred),
    'mcc': matthews_corrcoef(y_test, rf_pred),
    'time': rf_time
}
modelos['Random Forest'] = rf
print(f"  F1: {resultados['Random Forest']['f1']:.4f} | MCC: {resultados['Random Forest']['mcc']:.4f}")

# 2. XGBoost
print("\n🚀 XGBoost...")
xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
start = time.time()
xgb.fit(X_train, y_train)
xgb_time = time.time() - start
xgb_pred = xgb.predict(X_test)
resultados['XGBoost'] = {
    'f1': f1_score(y_test, xgb_pred),
    'mcc': matthews_corrcoef(y_test, xgb_pred),
    'time': xgb_time
}
modelos['XGBoost'] = xgb
print(f"  F1: {resultados['XGBoost']['f1']:.4f} | MCC: {resultados['XGBoost']['mcc']:.4f}")

# 3. MLP - versión más simple y con más iteraciones
print("\n🧠 MLP (con capas más grandes)...")
mlp = MLPClassifier(
    hidden_layer_sizes=(200, 100),  # capas más grandes
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20
)
start = time.time()
mlp.fit(X_train, y_train)
mlp_time = time.time() - start
mlp_pred = mlp.predict(X_test)
resultados['MLP'] = {
    'f1': f1_score(y_test, mlp_pred),
    'mcc': matthews_corrcoef(y_test, mlp_pred),
    'time': mlp_time
}
modelos['MLP'] = mlp
print(f"  F1: {resultados['MLP']['f1']:.4f} | MCC: {resultados['MLP']['mcc']:.4f}")

print("\n" + "="*50)
print("📈 RESUMEN")
print("="*50)
print(pd.DataFrame(resultados).T.round(4))

# Guardar modelos y el scaler (necesario para predicciones futuras)
import joblib
joblib.dump(modelos, 'data/modelos_entrenados.pkl')
joblib.dump(scaler, 'data/scaler.pkl')
print("\n✅ Modelos y scaler guardados en data/")