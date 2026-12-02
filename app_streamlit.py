import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="RUTA Puebla | Monitor Inteligente de Movilidad",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    div[data-testid="metric-container"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        padding: 16px 20px;
        border-radius: 8px;
    }
    div.stButton > button {
        background-color: #2563EB;
        color: #FFFFFF;
        font-weight: 600;
        border: none;
        padding: 0.6rem 1.2rem;
        border-radius: 6px;
        width: 100%;
    }
    div.stButton > button:hover {
        background-color: #1D4ED8;
        color: #FFFFFF;
    }
    .exec-header {
        background: linear-gradient(90deg, #161B22 0%, #1E293B 100%);
        border: 1px solid #30363D;
        border-left: 5px solid #2563EB;
        padding: 22px 26px;
        border-radius: 8px;
        margin-bottom: 24px;
    }
    .exec-header h1 {
        color: #F8FAFC;
        margin: 0 0 6px 0;
        font-size: 1.75rem;
        font-weight: 700;
    }
    .exec-header p {
        color: #94A3B8;
        margin: 0;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="exec-header">
    <h1>🚌 Sistema Predictivo de Demanda y Saturación — RUTA Puebla</h1>
    <p><strong>UTBIS Puebla</strong> • Ingeniería en Desarrollo y Gestión de Software • Criterios SEAES (Responsabilidad Social e Inclusión)</p>
</div>
""", unsafe_allow_html=True)

# Barra lateral ejecutiva
with st.sidebar:
    st.markdown("### 🏛️ Información del Sistema")
    st.success("● Servicios Cloud Activos (AWS)")
    st.markdown("""
    **Fuente de Datos:**  
    Carreteras de Cuota Puebla (Datos Abiertos)

    **Arquitectura:**  
    * **Data Warehouse:** AWS S3 (Bronze/Silver)
    * **Modelo:** IsolationForest + RandomForest
    * **Base de Datos:** PostgreSQL en EC2
    """)
    st.markdown("---")
    with st.expander("⚙️ Configuración Avanzada de Red"):
        ec2_ip = st.text_input("Host API Backend", value="localhost")
    base_url = f"http://{ec2_ip}:8000"

tab1, tab2, tab3 = st.tabs([
    "📊 Simulador Operativo",
    "🗂️ Exploración Datos Abiertos",
    "🗄️ Bitácora PostgreSQL"
])

with tab1:
    try:
        schema_res = requests.get(f"{base_url}/schema", timeout=5)
        if schema_res.status_code == 200:
            schema = schema_res.json()
            feature_cols = schema["feature_columns"]
            cat_mappings = schema["category_mappings"]
            stats = schema["feature_stats"]

            st.caption(f"Métrica evaluada: **{schema['target_metric_col']}** | Umbral de saturación crítica: **≥ {schema['umbral_critico']:,.0f} viajes**")

            with st.container(border=True):
                st.subheader("Configuración del Escenario Operativo")
                user_inputs = {}
                selected_labels = {}
                cols = st.columns(2)

                for idx, col_name in enumerate(feature_cols):
                    etiqueta = col_name.replace("_", " ").capitalize()
                    with cols[idx % 2]:
                        if col_name in cat_mappings:
                            mapping = cat_mappings[col_name]
                            label_to_code = {v: int(k) for k, v in mapping.items()}
                            selected_label = st.selectbox(etiqueta, list(label_to_code.keys()))
                            user_inputs[col_name] = float(label_to_code[selected_label])
                            selected_labels[col_name] = selected_label
                        else:
                            min_v = float(stats[col_name]["min"])
                            max_v = float(stats[col_name]["max"])
                            mean_v = float(stats[col_name]["mean"])
                            val = st.number_input(etiqueta, min_value=min_v, max_value=max_v * 1.5, value=mean_v)
                            user_inputs[col_name] = val
                            selected_labels[col_name] = val

                st.markdown("<br>", unsafe_allow_html=True)
                ejecutar = st.button("Evaluar Escenario y Registrar en Base de Datos")

            if ejecutar:
                pred_res = requests.post(f"{base_url}/predict", json={"features": user_inputs}, timeout=5)
                if pred_res.status_code == 200:
                    res = pred_res.json()
                    prob_pct = res["probabilidad_saturacion"] * 100

                    st.markdown("### Diagnóstico del Modelo Híbrido")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Probabilidad de Saturación", f"{prob_pct:.2f}%")
                    c2.metric("Índice de Anomalía (IsolationForest)", f"{res['indice_anomalia']}")
                    c3.metric("Nivel de Riesgo", res["nivel_alerta"])

                    if res["es_saturacion_critica"]:
                        st.error(f"🚨 **Alerta Crítica (Registro #{res['id_registro']}):** Se recomienda despachar unidades articuladas de refuerzo en estaciones troncales.")
                    else:
                        st.success(f"✅ **Operación Normal (Registro #{res['id_registro']}):** La demanda proyectada se mantiene dentro de la capacidad instalada.")

                    col_gauge, col_bar = st.columns([1, 1.4])

                    with col_gauge:
                        fig_gauge = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=prob_pct,
                            number={"suffix": "%", "font": {"color": "#F8FAFC"}},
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
                                "threshold": {"line": {"color": "#EF4444", "width": 3}, "value": 65}
                            }
                        ))
                        fig_gauge.update_layout(paper_bgcolor="#0E1117", height=320, margin=dict(t=50, b=20, l=25, r=25))
                        st.plotly_chart(fig_gauge, use_container_width=True)

                    with col_bar:
                        df_ref = pd.read_csv("data/ruta_puebla_bronze.csv")
                        target_col = schema["target_metric_col"]

                        if "linea_ruta" in df_ref.columns and "linea_ruta" in selected_labels:
                            linea_sel = selected_labels["linea_ruta"]
                            df_filtrado = df_ref[df_ref["linea_ruta"] == linea_sel].copy()
                            titulo_grafica = f"Carga por Unidad: Histórico vs. Escenario ({linea_sel.split()[0]} {linea_sel.split()[1]})"
                        else:
                            df_filtrado = df_ref.copy()
                            titulo_grafica = "Carga por Unidad: Histórico vs. Escenario"

                        vueltas_por_franja = 10.0
                        if "unidades_operando" in df_filtrado.columns and "unidades_operando" in selected_labels:
                            df_filtrado["carga_hist"] = (df_filtrado[target_col] / vueltas_por_franja) / df_filtrado["unidades_operando"].clip(lower=1)
                            unidades_sim = max(float(selected_labels["unidades_operando"]), 1.0)
                        else:
                            df_filtrado["carga_hist"] = df_filtrado[target_col] / vueltas_por_franja
                            unidades_sim = 1.0

                        agrupador = "franja_horaria" if "franja_horaria" in df_filtrado.columns else df_filtrado.select_dtypes(include=["object"]).columns[0]
                        df_comp = df_filtrado.groupby(agrupador, as_index=False).agg(
                            viajes_prom=(target_col, "mean"),
                            carga_hist=("carga_hist", "mean")
                        )
                        df_comp["carga_simulada"] = (df_comp["viajes_prom"] / vueltas_por_franja) / unidades_sim
                        df_comp = df_comp.sort_values(by="carga_simulada", ascending=False)
                        df_comp["Franja"] = df_comp[agrupador].str.split(" ").str[0] + " " + df_comp[agrupador].str.split(" ").str[1].fillna("")

                        umbral_unidad = 160.0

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
                            marker_color="#F59E0B" if prob_pct <= 65 else "#EF4444",
                            text=df_comp["carga_simulada"].round(0),
                            textposition="outside"
                        ))
                        fig_pred.add_hline(
                            y=umbral_unidad,
                            line_dash="dash",
                            line_color="#EF4444",
                            annotation_text=f"Límite Crítico ({umbral_unidad:,.0f} pas/unid)",
                            annotation_position="top right"
                        )
                        fig_pred.update_layout(
                            barmode="group",
                            title=titulo_grafica,
                            paper_bgcolor="#0E1117",
                            plot_bgcolor="#161B22",
                            font=dict(color="#F8FAFC"),
                            height=340,
                            margin=dict(t=55, b=30, l=20, r=20),
                            yaxis_title="Pasajeros / Unidad",
                            xaxis_title="",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                        )
                        st.plotly_chart(fig_pred, use_container_width=True)
        else:
            st.warning("No se pudo obtener el esquema desde FastAPI.")
    except Exception as e:
        st.error(f"Error de conexión con el servicio FastAPI: {e}")

with tab2:
    st.subheader("Exploración del Conjunto de Datos Oficial (Capa Bronze)")
    try:
        df_bronze = pd.read_csv("data/ruta_puebla_bronze.csv")
        st.caption(f"Total de registros procesados: **{len(df_bronze):,}**")
        st.dataframe(df_bronze.head(20), use_container_width=True, hide_index=True)

        cat_cols = df_bronze.select_dtypes(include=["object"]).columns.tolist()
        num_cols = df_bronze.select_dtypes(include=["number"]).columns.tolist()
        if cat_cols and num_cols:
            c_x, c_y = st.columns(2)
            with c_x:
                col_x = st.selectbox("Agrupar análisis por:", cat_cols, index=0)
            with c_y:
                col_y = st.selectbox("Métrica numérica:", num_cols, index=len(num_cols)-1)
            df_tab2 = df_bronze.groupby(col_x, as_index=False)[col_y].sum().sort_values(by=col_y, ascending=False)
            fig = px.bar(
                df_tab2, x=col_x, y=col_y, color=col_x, template="plotly_dark",
                color_discrete_sequence=px.colors.qualitative.Safe,
                title=f"Distribución Ordenada de {col_y.replace('_', ' ').title()}"
            )
            fig.update_layout(paper_bgcolor="#0E1117", plot_bgcolor="#161B22", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    except FileNotFoundError:
        st.warning("Ejecuta primero python src/train.py")

with tab3:
    st.subheader("Bitácora de Auditoría en PostgreSQL")
    if st.button("Actualizar Registros desde PostgreSQL"):
        try:
            hist_res = requests.get(f"{base_url}/historial", timeout=5)
            if hist_res.status_code == 200 and len(hist_res.json()) > 0:
                df_hist = pd.DataFrame(hist_res.json()).sort_values(by="id", ascending=False)
                df_hist["probabilidad_saturacion"] = (df_hist["probabilidad_saturacion"] * 100).round(2).astype(str) + "%"
                df_vista = df_hist[["id", "fecha_registro", "probabilidad_saturacion", "indice_anomalia", "nivel_alerta", "es_saturacion_critica"]].rename(columns={
                    "id": "ID",
                    "fecha_registro": "Fecha (UTC)",
                    "probabilidad_saturacion": "Probabilidad",
                    "indice_anomalia": "Índice Anomalía",
                    "nivel_alerta": "Nivel de Alerta",
                    "es_saturacion_critica": "¿Saturación Crítica?"
                })
                st.dataframe(df_vista, use_container_width=True, hide_index=True)
            else:
                st.info("Aún no existen evaluaciones registradas en la base de datos.")
        except Exception as e:
            st.error(f"Error consultando historial: {e}")
