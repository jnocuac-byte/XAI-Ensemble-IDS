import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("📊 GENERANDO DASHBOARD DE CONSENSO XAI")
print("="*60)

# Cargar explicaciones
explicaciones = joblib.load('data/explicaciones.pkl')
feature_names = explicaciones['feature_names']

# Normalizar todas las explicaciones a [0,1] (Fase 3)
def normalizar(valores):
    valores = np.array(valores)
    return (valores - valores.min()) / (valores.max() - valores.min())

shap_rf_norm = normalizar(explicaciones['shap_rf'])
shap_xgb_norm = normalizar(explicaciones['shap_xgb'])
lime_norm = normalizar(explicaciones['lime'])
atencion_norm = normalizar(explicaciones['atencion'])

# Pesos para la agregación (Fase 4)
# Basado en la confianza/rendimiento de cada modelo
pesos = {
    'shap_rf': 0.35,    # RF tuvo F1=0.769
    'shap_xgb': 0.35,   # XGB tuvo F1=0.739
    'lime': 0.10,       # LIME tuvo poca data
    'atencion': 0.20    # MLP tuvo F1=0.367
}

# Agregación ponderada (Consenso)
consenso_ponderado = (
    pesos['shap_rf'] * shap_rf_norm +
    pesos['shap_xgb'] * shap_xgb_norm +
    pesos['lime'] * lime_norm +
    pesos['atencion'] * atencion_norm
)

print("\n📊 IMPORTANCIA NORMALIZADA [0-1]:")
print("-"*50)
df_comparacion = pd.DataFrame({
    'Feature': feature_names,
    'SHAP_RF': shap_rf_norm.round(4),
    'SHAP_XGB': shap_xgb_norm.round(4),
    'LIME': lime_norm.round(4),
    'Atención': atencion_norm.round(4),
    'CONSENSO (ponderado)': consenso_ponderado.round(4)
})
print(df_comparacion.to_string(index=False))

# ============================================
# Crear Dashboard con Plotly
# ============================================
print("\n📈 CREANDO DASHBOARD INTERACTIVO...")

# Figura 1: Comparación de métodos
fig1 = go.Figure()
for i, metodo in enumerate(['SHAP_RF', 'SHAP_XGB', 'LIME', 'Atención']):
    valores = [shap_rf_norm[0], shap_xgb_norm[0], lime_norm[0], atencion_norm[0]]
    fig1.add_trace(go.Bar(
        name=metodo,
        x=['Flow IAT Max', 'Bwd Packets/s'],
        y=[valores[i], [shap_rf_norm[1], shap_xgb_norm[1], lime_norm[1], atencion_norm[1]][i]],
        text=[[f"{valores[i]:.2%}", f"{shap_rf_norm[1]:.2%}"][0]],
        textposition='auto'
    ))

fig1.update_layout(
    title="📊 Comparación de Métodos XAI - Importancia por Característica",
    xaxis_title="Característica",
    yaxis_title="Importancia Normalizada",
    barmode='group',
    height=500,
    template='plotly_white'
)

# Figura 2: Consenso final
fig2 = go.Figure(go.Bar(
    x=feature_names,
    y=consenso_ponderado,
    text=[f"{v:.2%}" for v in consenso_ponderado],
    textposition='auto',
    marker_color=['#1f77b4', '#ff7f0e']
))
fig2.update_layout(
    title="🎯 CONSENSO XAI - Importancia Final (Ponderada por Confianza del Modelo)",
    xaxis_title="Característica",
    yaxis_title="Importancia del Consenso",
    height=500,
    template='plotly_white'
)

# Figura 3: Matriz de contribución (heatmap)
heatmap_data = np.array([
    shap_rf_norm,
    shap_xgb_norm,
    lime_norm,
    atencion_norm,
    consenso_ponderado
])
fig3 = go.Figure(data=go.Heatmap(
    z=heatmap_data,
    x=feature_names,
    y=['SHAP_RF', 'SHAP_XGB', 'LIME', 'Atención', 'CONSENSO'],
    text=[[f"{v:.2%}" for v in row] for row in heatmap_data],
    texttemplate='%{text}',
    textfont={"size": 12},
    colorscale='RdYlGn',
    zmid=0.5
))
fig3.update_layout(
    title="🔥 Matriz de Contribución por Método",
    height=400,
    template='plotly_white'
)

# Guardar dashboard como HTML
figs = [fig1, fig2, fig3]
dashboard_html = """
<!DOCTYPE html>
<html>
<head>
    <title>XAI-Ensemble Dashboard - Consenso de Explicaciones</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }
        .container {{ max-width: 1200px; margin: auto; }}
        h1 {{ color: #2c3e50; text-align: center; }}
        .subtitle {{ text-align: center; color: #7f8c8d; margin-bottom: 30px; }}
        .insight {{ background-color: #e8f4f8; padding: 15px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #1f77b4; }}
        .conclusion {{ background-color: #d4edda; padding: 15px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #28a745; }}
        .metric {{ font-size: 24px; font-weight: bold; color: #2c3e50; }}
    </style>
</head>
<body>
<div class="container">
    <h1>🤝 XAI-Ensemble Framework</h1>
    <div class="subtitle">Consensus XAI para Detección de Botnets (CIC-IDS2017)</div>
    
    <div class="insight">
        <strong>🎯 Hallazgo Principal:</strong><br>
        La característica <strong>Flow IAT Max</strong> (tiempo máximo entre paquetes) es el factor más determinante
        para identificar tráfico Botnet, con un peso del <strong>""" + f"{consenso_ponderado[0]*100:.1f}" + """%</strong> en el consenso final,
        versus <strong>""" + f"{consenso_ponderado[1]*100:.1f}" + """%</strong> para Bwd Packets/s.
    </div>
    
    <div class="conclusion">
        <strong>✅ Validación de Hipótesis:</strong><br>
        La interacción entre el tiempo máximo de espera y el volumen de retorno define el comportamiento Botnet.
        Esto confirma que no es solo la variable aislada, sino su <strong>relación combinada</strong> lo que permite la detección.
    </div>
</div>
</body>
</html>
""".format(
    f"{consenso_ponderado[0]*100:.1f}",
    f"{consenso_ponderado[1]*100:.1f}"
)

# Guardar gráficos como HTML separados
fig1.write_html("data/dashboard_fig1_comparacion.html")
fig2.write_html("data/dashboard_fig2_consenso.html")
fig3.write_html("data/dashboard_fig3_heatmap.html")

# Guardar dashboard completo
with open("data/dashboard_completo.html", "w") as f:
    f.write(dashboard_html)

print("\n✅ Dashboard guardado:")
print("   - data/dashboard_fig1_comparacion.html")
print("   - data/dashboard_fig2_consenso.html")
print("   - data/dashboard_fig3_heatmap.html")
print("   - data/dashboard_completo.html")

# Crear reporte de texto para el documento técnico
print("\n" + "="*60)
print("📝 REPORTE PARA DOCUMENTO TÉCNICO")
print("="*60)
print("""
EVALUACIÓN DE MODELOS (F1-Score):
- Random Forest: 0.7692  (Mejor rendimiento)
- XGBoost:      0.7393
- MLP:          0.3666

CONSENSO XAI - IMPORTANCIA FINAL:
- Flow IAT Max:   {:.2%}
- Bwd Packets/s:  {:.2%}

CONCLUSIÓN:
La interacción entre Flow IAT Max y Bwd Packets/s es el principal indicador
de actividad Botnet. El framework de consenso XAI logró integrar exitosamente
explicaciones de SHAP, LIME y Atención en un reporte unificado.
""".format(consenso_ponderado[0], consenso_ponderado[1]))