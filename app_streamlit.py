import streamlit as st
import requests
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="RUTA Puebla // Sistema Predictivo",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    div[data-testid="metric-container"] {
        background-color: #1F2328;
        border: 2px solid #F4F1EA;
        box-shadow: 4px 4px 0px #FF6B35;
        padding: 15px 20px;
        border-radius: 2px;
    }
    div.stButton > button {
        background-color: #FF6B35;
        color: #141619;
        font-weight: bold;
        border: 2px solid #F4F1EA;
        box-shadow: 4px 4px 0px #F4F1EA;
        border-radius: 2px;
        transition: all 0.1s ease-in-out;
    }
    div.stButton > button:hover {
        transform: translate(2px, 2px);
        box-shadow: 2px 2px 0px #F4F1EA;
        color: #141619;
    }
    .retro-banner {
        background-color: #1F2328;
        border: 2px solid #FF6B35;
        box-shadow: 6px 6px 0px #FF6B35;
        padding: 20px;
        margin-bottom: 25px;
    }
    .retro-banner h1 {
        color: #FF6B35;
        margin: 0 0 8px 0;
        font-size: 1.8rem;
    }
    .retro-banner p {
        color: #F4F1EA;
        margin: 0;
        font-size: 0.95rem;
    }
    button[data-baseweb="tab"] {
        font-weight: bold;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="retro-banner">
    <h1>🚌 RUTA PUEBLA // MONITOR PREDICTIVO DE SATURACIÓN</h1>
    <p><strong>UTBIS Puebla • Criterios SEAES (Responsabilidad Social e Inclusión)</strong><br>
    Arquitectura Cloud AWS (S3 + EC2 + PostgreSQL) | Datos Abiertos Carreteras de Cuota Puebla</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("### ⚙️ NODO CLOUD AWS")
ec2_ip = st.sidebar.text_input("Host Backend FastAPI", value="localhost")
base_url = f"http://{ec2_ip}:8000"
st.sidebar.markdown("---")
st.sidebar.caption("ESTADO: PRODUCCIÓN // PUERTO 8501")

tab1, tab2, tab3 = st.tabs([
    "[01] SIMULADOR DE DEMANDA",
    "[02] DATOS ABIERTOS PUEBLA",
    "[03] BITÁCORA POSTGRESQL"
])

with tab1:
    st.markdown("#### > PARÁMETROS DEL ESCENARIO OPERATIVO")
    try:
        schema_res = requests.get(f"{base_url}/schema", timeout=5)
        if schema_res.status_code == 200:
            schema = schema_res.json()
            feature_cols = schema["feature_columns"]
            cat_mappings = schema["category_mappings"]
            stats = schema["feature_stats"]

            st.info(f"MÉTRICA OBJETIVO: **{schema['target_metric_col']}** | UMBRAL CRÍTICO: **≥ {schema['umbral_critico']:,.0f} viajes**")

            user_inputs = {}
            selected_labels = {}
            cols = st.columns(2)

            for idx, col_name in enumerate(feature_cols):
                with cols[idx % 2]:
                    if col_name in cat_mappings:
                        mapping = cat_mappings[col_name]
                        label_to_code = {v: int(k) for k, v in mapping.items()}
                        selected_label = st.selectbox(f"{col_name.upper()}", list(label_to_code.keys()))
                        user_inputs[col_name] = float(label_to_code[selected_label])
                        selected_labels[col_name] = selected_label
                    else:
                        min_v = float(stats[col_name]["min"])
                        max_v = float(stats[col_name]["max"])
                        mean_v = float(stats[col_name]["mean"])
                        val = st.number_input(
                            f"{col_name.upper()}", min_value=min_v, max_value=max_v * 1.5, value=mean_v
                        )
                        user_inputs[col_name] = val
                        selected_labels[col_name] = val

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("▶ EJECUTAR INFERENCIA Y GUARDAR EN BD"):
                pred_res = requests.post(f"{base_url}/predict", json={"features": user_inputs}, timeout=5)
                if pred_res.status_code == 200:
                    res = pred_res.json()
                    st.success(f"REGISTRO #{res['id_registro']} PERSISTIDO EN POSTGRESQL.")

                    c1, c2, c3 = st.columns(3)
                    c1.metric("PROB. SATURACIÓN", f"{res['probabilidad_saturacion']*100:.2f}%")
                    c2.metric("ÍNDICE ANOMALÍA", f"{res['indice_anomalia']}")
                    c3.metric("NIVEL ALERTA", res["nivel_alerta"])

                    st.markdown("<br>", unsafe_allow_html=True)
                    if res["es_saturacion_critica"]:
                        st.error("🚨 **ALERTA CRÍTICA:** Despachar unidades articuladas de refuerzo en estaciones troncales.")
                    else:
                        st.info("🟢 **OPERACIÓN NORMAL:** Demanda proyectada dentro de la capacidad instalada.")

                    st.markdown("---")
                    st.markdown("#### > ANÁLISIS COMPARATIVO ORDENADO DEL ESCENARIO")
                    try:
                        df_ref = pd.read_csv("data/ruta_puebla_bronze.csv")
                        target_col = schema["target_metric_col"]
                        umbral = schema["umbral_critico"]

                        if "linea_ruta" in df_ref.columns and "linea_ruta" in selected_labels:
                            linea_sel = selected_labels["linea_ruta"]
                            df_filtrado = df_ref[df_ref["linea_ruta"] == linea_sel]
                            titulo_grafica = f"DEMANDA PROMEDIO ORDENADA POR FRANJA — {linea_sel.upper()}"
                        else:
                            df_filtrado = df_ref
                            titulo_grafica = "DEMANDA PROMEDIO ORDENADA POR CATEGORÍA"

                        agrupador = "franja_horaria" if "franja_horaria" in df_filtrado.columns else df_filtrado.select_dtypes(include=["object"]).columns[0]

                        df_sorted = (
                            df_filtrado.groupby(agrupador, as_index=False)[target_col]
                            .mean()
                            .sort_values(by=target_col, ascending=True)
                        )
                        df_sorted[target_col] = df_sorted[target_col].round(0)

                        fig_pred = px.bar(
                            df_sorted,
                            x=target_col,
                            y=agrupador,
                            orientation="h",
                            text=target_col,
                            color=target_col,
                            color_continuous_scale=["#4ECDC4", "#FFE66D", "#FF6B35"],
                            title=titulo_grafica
                        )
                        fig_pred.add_vline(
                            x=umbral,
                            line_dash="dash",
                            line_color="#FF6B35",
                            annotation_text=f"UMBRAL CRÍTICO ({umbral:,.0f})",
                            annotation_position="top left"
                        )
                        fig_pred.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
                        fig_pred.update_layout(
                            paper_bgcolor="#141619",
                            plot_bgcolor="#1F2328",
                            font=dict(family="monospace", color="#F4F1EA"),
                            coloraxis_showscale=False,
                            xaxis_title="VIAJES PROMEDIO ESTIMADOS",
                            yaxis_title=""
                        )
                        st.plotly_chart(fig_pred, use_container_width=True)
                    except Exception as chart_err:
                        st.warning(f"No se pudo renderizar la gráfica comparativa: {chart_err}")
        else:
            st.warning("No se pudo obtener el esquema desde FastAPI.")
    except Exception as e:
        st.error(f"Error conectando con FastAPI en {base_url}: {e}")

with tab2:
    st.markdown("#### > EXPLORACIÓN DE DATASET OFICIAL (CAPA BRONZE)")
    try:
        df_bronze = pd.read_csv("data/ruta_puebla_bronze.csv")
        st.write(f"Registros cargados: **{len(df_bronze)}**")
        st.dataframe(df_bronze.head(20), use_container_width=True)

        cat_cols = df_bronze.select_dtypes(include=["object"]).columns.tolist()
        num_cols = df_bronze.select_dtypes(include=["number"]).columns.tolist()

        if cat_cols and num_cols:
            c_x, c_y = st.columns(2)
            with c_x:
                col_x = st.selectbox("AGRUPAR POR:", cat_cols, index=0)
            with c_y:
                col_y = st.selectbox("MÉTRICA NUMÉRICA:", num_cols, index=len(num_cols)-1)
            df_tab2_sorted = df_bronze.groupby(col_x, as_index=False)[col_y].sum().sort_values(by=col_y, ascending=False)
            fig = px.bar(
                df_tab2_sorted,
                x=col_x, y=col_y, color=col_x,
                template="plotly_dark",
                color_discrete_sequence=["#FF6B35", "#F4F1EA", "#4ECDC4", "#FFE66D"],
                title=f"DISTRIBUCIÓN ORDENADA DE {col_y.upper()} POR {col_x.upper()}"
            )
            fig.update_layout(
                paper_bgcolor="#141619",
                plot_bgcolor="#1F2328",
                font=dict(family="monospace", color="#F4F1EA")
            )
            st.plotly_chart(fig, use_container_width=True)
    except FileNotFoundError:
        st.warning("Ejecuta primero `python src/train.py` para generar el dataset.")

with tab3:
    st.markdown("#### > HISTORIAL DE EVALUACIONES EN POSTGRESQL")
    if st.button("↻ SINCRONIZAR TABLA SQL"):
        try:
            hist_res = requests.get(f"{base_url}/historial", timeout=5)
            if hist_res.status_code == 200 and len(hist_res.json()) > 0:
                df_hist = pd.DataFrame(hist_res.json()).sort_values(by="probabilidad_saturacion", ascending=False)
st.dataframe(df_hist, use_container_width=True)
else:
st.info("Aún no existen registros almacenados.")
except Exception as e:
st.error(f"Error consultando historial: {e}")
