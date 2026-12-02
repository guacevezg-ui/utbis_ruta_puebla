import os
import json
import requests
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="RUTA Puebla | Monitor Inteligente de Demanda",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    [data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        padding: 15px 18px;
        border-radius: 10px;
    }
    .header-box {
        background: linear-gradient(90deg, #0F172A 0%, #1E293B 100%);
        border-left: 5px solid #2563EB;
        padding: 18px 24px;
        border-radius: 8px;
        margin-bottom: 20px;
    }
    .header-title { color: #F8FAFC; font-size: 1.55rem; font-weight: 700; margin: 0; }
    .header-sub { color: #94A3B8; font-size: 0.92rem; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="header-box">
    <p class="header-title">🚌 Sistema Predictivo de Movilidad Urbana — RUTA Puebla</p>
    <p class="header-sub">Universidad Tecnológica Bilingüe Internacional y Sustentable de Puebla (UTBIS) • Arquitectura Híbrida ML en AWS</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Arquitectura Cloud")
    st.markdown("""
    - **Almacenamiento:** AWS S3 (`Bronze / Silver`)
    - **Motor ML:** Isolation Forest + Random Forest
    - **Backend:** FastAPI REST
    - **Persistencia:** PostgreSQL (ORM)
    """)
    st.divider()
    try:
        health = requests.get(f"{API_URL}/schema", timeout=3)
        if health.status_code == 200:
            st.success("API FastAPI: En línea")
        else:
            st.error("API FastAPI: Error de respuesta")
    except Exception:
        st.error("API FastAPI: Desconectada")

@st.cache_data(ttl=60)
def load_schema():
    try:
        res = requests.get(f"{API_URL}/schema", timeout=5)
        if res.status_code == 200:
            return res.json()
    except Exception:
        return None
    return None

schema = load_schema()

tab_simulador, tab_exploracion, tab_historial = st.tabs([
    "🎯 Simulador de Saturación",
    "📊 Exploración Datos Abiertos",
    "🗄️ Bitácora PostgreSQL"
])

with tab_simulador:
    st.markdown("#### Parámetros Operativos de la Red RUTA")
    if schema:
        feature_cols = schema["feature_columns"]
        cat_mappings = schema["category_mappings"]
        stats = schema["feature_stats"]

        input_payload = {}
        selected_labels = {}
        cols = st.columns(min(3, len(feature_cols)))

        for idx, col_name in enumerate(feature_cols):
            with cols[idx % len(cols)]:
                label_clean = col_name.replace("_", " ").capitalize()
                if col_name in cat_mappings:
                    mapping = cat_mappings[col_name]
                    options_dict = {v: int(k) for k, v in mapping.items()}
                    selected_label = st.selectbox(label_clean, options=list(options_dict.keys()), key=f"in_{col_name}")
                    input_payload[col_name] = float(options_dict[selected_label])
                    selected_labels[col_name] = selected_label
                else:
                    min_v = float(stats[col_name]["min"])
                    max_v = float(stats[col_name]["max"])
                    mean_v = float(stats[col_name]["mean"])
                    if min_v == max_v:
                        max_v = min_v + 10.0
                    val = st.number_input(
                        label_clean,
                        min_value=float(min_v),
                        max_value=float(max_v * 1.5),
                        value=float(round(mean_v, 0)),
                        step=1.0,
                        key=f"in_{col_name}"
                    )
                    input_payload[col_name] = float(val)
                    selected_labels[col_name] = val

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Evaluar Escenario y Registrar en Base de Datos", type="primary", use_container_width=True):
            with st.spinner("Ejecutando inferencia híbrida en AWS EC2..."):
                res = requests.post(f"{API_URL}/predict", json={"features": input_payload}, timeout=10)
                if res.status_code == 200:
                    pred_res = res.json()
                    prob_pct = pred_res["probabilidad_saturacion"] * 100

                    st.divider()
                    st.markdown("#### Diagnóstico del Modelo Híbrido")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Probabilidad de Saturación", f"{prob_pct:.2f}%")
                    m2.metric("Índice de Anomalía (IsolationForest)", f"{pred_res['indice_anomalia']:.4f}")
                    m3.metric("Nivel de Riesgo", pred_res["nivel_alerta"])

                    df_ref = pd.read_csv("data/ruta_puebla_bronze.csv")
                    target_col = schema["target_metric_col"]
                    vueltas_por_franja = 10.0
                    umbral_unidad = 160.0
                    unidades_sim = max(float(selected_labels.get("unidades_operando", 20.0)), 1.0)

                    df_filtrado = df_ref.copy()
                    if "linea_ruta" in df_filtrado.columns and "linea_ruta" in selected_labels:
                        df_filtrado = df_filtrado[df_filtrado["linea_ruta"] == selected_labels["linea_ruta"]]
                    if "dia_de_la_semana" in df_filtrado.columns and "dia_de_la_semana" in selected_labels:
                        df_dia = df_filtrado[df_filtrado["dia_de_la_semana"] == selected_labels["dia_de_la_semana"]]
                        if len(df_dia) >= 10:
                            df_filtrado = df_dia

                    df_escenario = df_filtrado.copy()
                    if "mes_del_año" in df_escenario.columns and "mes_del_año" in selected_labels:
                        df_mes = df_escenario[df_escenario["mes_del_año"] == selected_labels["mes_del_año"]]
                        if len(df_mes) >= 5:
                            df_escenario = df_mes

                    viajes_franja_sel = df_escenario[target_col].mean()
                    if "franja_horaria" in df_escenario.columns and "franja_horaria" in selected_labels:
                        df_franja_exacta = df_escenario[df_escenario["franja_horaria"] == selected_labels["franja_horaria"]]
                        if len(df_franja_exacta) > 0:
                            viajes_franja_sel = df_franja_exacta[target_col].mean()

                    pasajeros_por_bus_est = (viajes_franja_sel / vueltas_por_franja) / unidades_sim
                    unidades_requeridas = int(np.ceil((viajes_franja_sel / vueltas_por_franja) / umbral_unidad))
                    refuerzo_necesario = max(0, unidades_requeridas - int(unidades_sim))

                    if refuerzo_necesario > 0 and prob_pct > 50:
                        st.error(f"🚨 **Alerta Crítica (Registro #{pred_res['id_registro']}):** Carga estimada de **{pasajeros_por_bus_est:.0f} pas/unidad** (límite: 160). **Acción sugerida:** Despachar **+{refuerzo_necesario} unidades de refuerzo** (total: {unidades_requeridas} unidades).")
                    elif prob_pct > 35:
                        st.warning(f"⚠️ **Precaución — Riesgo Medio (Registro #{pred_res['id_registro']}):** Carga estimada de **{pasajeros_por_bus_est:.0f} pas/unidad** (límite: 160). Operación cercana al límite; mantener unidades de reserva en patio.")
                    else:
                        st.success(f"✅ **Operación Normal (Registro #{pred_res['id_registro']}):** Carga estimada de **{pasajeros_por_bus_est:.0f} pas/unidad**, dentro de la capacidad física instalada (160 pas/unidad).")

                    col_gauge, col_bar = st.columns([1, 1.3])
                    with col_gauge:
                        fig_gauge = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=prob_pct,
                            number={"suffix": "%", "font": {"size": 42, "color": "#F8FAFC"}},
                            title={"text": "Índice de Saturación", "font": {"size": 16, "color": "#94A3B8"}},
                            gauge={
                                "axis": {"range": list((0, 100)), "tickcolor": "#94A3B8"},
                                "bar": {"color": "#2563EB"},
                                "bgcolor": "#161B22",
                                "steps": [
                                    {"range": list((0, 35)), "color": "rgba(16, 185, 129, 0.25)"},
                                    {"range": list((35, 65)), "color": "rgba(245, 158, 11, 0.25)"},
                                    {"range": list((65, 100)), "color": "rgba(239, 68, 68, 0.30)"}
                                ],
                                "threshold": {"line": {"color": "#EF4444", "width": 3}, "thickness": 0.75, "value": 65}
                            }
                        ))
                        fig_gauge.update_layout(paper_bgcolor="#0E1117", font={"color": "#F8FAFC"}, height=340, margin=dict(t=55, b=20, l=25, r=25))
                        st.plotly_chart(fig_gauge, use_container_width=True)

                    with col_bar:
                        linea_tag = selected_labels.get("linea_ruta", "RUTA").split("(")[0].strip()
                        dia_tag = selected_labels.get("dia_de_la_semana", "")
                        titulo_grafica = f"Pasajeros/Unidad: Histórico vs. Escenario ({linea_tag} - {dia_tag})"

                        df_filtrado = df_filtrado.copy()
                        if "unidades_operando" in df_filtrado.columns:
                            df_filtrado["carga_hist"] = (df_filtrado[target_col] / vueltas_por_franja) / df_filtrado["unidades_operando"].clip(lower=1)
                        else:
                            df_filtrado["carga_hist"] = df_filtrado[target_col] / vueltas_por_franja

                        agrupador = "franja_horaria" if "franja_horaria" in df_filtrado.columns else df_filtrado.select_dtypes(include=["object"]).columns[0]
                        df_comp = df_filtrado.groupby(agrupador, as_index=False).agg(
                            viajes_prom=(target_col, "mean"),
                            carga_hist=("carga_hist", "mean")
                        )
                        df_comp["carga_simulada"] = (df_comp["viajes_prom"] / vueltas_por_franja) / unidades_sim
                        df_comp = df_comp.sort_values(by="carga_simulada", ascending=False)
                        df_comp["Franja"] = df_comp[agrupador].str.split(" ").str[0] + " " + df_comp[agrupador].str.split(" ").str[1].fillna("")

                        max_y = max(df_comp["carga_simulada"].max(), df_comp["carga_hist"].max(), umbral_unidad)

                        fig_pred = go.Figure()
                        fig_pred.add_trace(go.Bar(
                            name="Promedio Histórico",
                            x=df_comp["Franja"],
                            y=df_comp["carga_hist"].round(0),
                            marker_color="#38BDF8",
                            text=df_comp["carga_hist"].round(0),
                            textposition="outside"
                        ))
                        fig_pred.add_trace(go.Bar(
                            name=f"Tu Escenario ({int(unidades_sim)} unid.)",
                            x=df_comp["Franja"],
                            y=df_comp["carga_simulada"].round(0),
                            marker_color="#10B981" if prob_pct <= 35 else ("#F59E0B" if prob_pct <= 65 else "#EF4444"),
                            text=df_comp["carga_simulada"].round(0),
                            textposition="outside"
                        ))
                        fig_pred.add_hline(
                            y=umbral_unidad,
                            line_dash="dash",
                            line_color="#EF4444",
                            annotation_text="Capacidad Máxima (160 pas/unid)",
                            annotation_position="top left"
                        )
                        fig_pred.update_layout(
                            barmode="group",
                            title=titulo_grafica,
                            paper_bgcolor="#0E1117",
                            plot_bgcolor="#161B22",
                            font=dict(color="#F8FAFC"),
                            height=340,
                            margin=dict(t=60, b=30, l=20, r=20),
                            yaxis=dict(title="Pasajeros / Unidad", range=[0, max_y * 1.22]),
                            xaxis_title="",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                        )
                        st.plotly_chart(fig_pred, use_container_width=True)
    else:
        st.warning("No se pudo obtener el esquema desde FastAPI. Verifica que el servicio esté ejecutándose.")

with tab_exploracion:
    st.markdown("#### Distribución Operativa — Datos Abiertos Puebla")
    bronze_file = "data/ruta_puebla_bronze.csv"
    if os.path.exists(bronze_file):
        df_bronze = pd.read_csv(bronze_file)
        c1, c2, c3 = st.columns(3)
        c1.metric("Registros Ingeridos (Bronze)", f"{len(df_bronze):,}")
        c2.metric("Variables Analizadas", f"{len(df_bronze.columns)}")
        if schema:
            c3.metric("Umbral Crítico (Percentil 85)", f"{schema['umbral_critico']:,.0f}")

        st.dataframe(df_bronze.head(15), use_container_width=True)

        cat_cols = [c for c in df_bronze.select_dtypes(include=["object"]).columns if "record" not in c.lower()]
        if cat_cols and schema and schema["target_metric_col"] in df_bronze.columns:
            group_col = st.selectbox("Agrupar demanda por dimensión:", cat_cols)
            target_col = schema["target_metric_col"]
            df_grouped = df_bronze.groupby(group_col, as_index=False)[target_col].mean().sort_values(by=target_col, ascending=False)
            fig_bar = px.bar(
                df_grouped,
                x=group_col,
                y=target_col,
                color=target_col,
                color_continuous_scale="Blues",
                title=f"Promedio de {target_col} por {group_col}"
            )
            fig_bar.update_layout(paper_bgcolor="#0E1117", plot_bgcolor="#161B22", font={"color": "#F8FAFC"})
            st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("Ejecuta primero `python src/train.py` para poblar la capa Bronze.")

with tab_historial:
    st.markdown("#### Registro Transaccional de Inferencias (PostgreSQL)")
    if st.button("Actualizar Registros desde PostgreSQL"):
        try:
            hist_res = requests.get(f"{API_URL}/historial?limit=25", timeout=5)
            if hist_res.status_code == 200:
                records = hist_res.json()
                if records:
                    df_hist = pd.DataFrame(records)
                    df_hist["probabilidad_saturacion"] = (df_hist["probabilidad_saturacion"] * 100).round(2).astype(str) + "%"
                    st.dataframe(df_hist, use_container_width=True)
                else:
                    st.info("Aún no hay evaluaciones registradas en la base de datos.")
        except Exception as e:
            st.error(f"Error consultando historial: {e}")
