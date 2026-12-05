import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import os

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(
    page_title="Dashboard Retail - Segmentación de Clientes",
    page_icon="🛍️",
    layout="wide"
)

# --- DICCIONARIO DE CLÚSTERES (DESCRIPCIÓN Y OFERTA) ---
cluster_info = {
    0: {"Perfil": "Cliente Regular / Promedio", "Descripción": "Patrón de compra estándar con comportamiento balanceado.", "Oferta": "Descuentos regulares del 10% en próximas compras."},
    1: {"Perfil": "Cliente en Riesgo", "Descripción": "Alta recencia (muchos días sin comprar) y baja interacción.", "Oferta": "Campaña Win-back: 30% OFF o envío gratis para reactivación."},
    2: {"Perfil": "Cliente Frecuente", "Descripción": "Compras recurrentes y estables, buena lealtad al negocio.", "Oferta": "Programa de puntos de lealtad doble por este mes."},
    3: {"Perfil": "Cliente Muy Activo", "Descripción": "Interacción constante y fidelidad fuerte con la marca.", "Oferta": "Acceso anticipado a colecciones y eventos exclusivos."},
    4: {"Perfil": "Cliente Premium VIP", "Descripción": "Genera muy altos ingresos, volumen moderado pero ticket muy alto.", "Oferta": "Servicio de Concierge personal y regalos de cumpleaños."}
}

# --- CARGA DE DATOS Y ARTEFACTOS ---
@st.cache_data
def load_data():
    if os.path.exists('clientes_clusterizados.csv'):
        return pd.read_csv('clientes_clusterizados.csv')
    return pd.DataFrame()

@st.cache_resource
def cargar_artefactos():
    try:
        imputer = joblib.load('IMPUTADOR.JOBLIB')
        encoder = joblib.load('CODIFICADOR.JOBLIB')
        minmax_scaler = joblib.load('NORMALIZADOR.JOBLIB')
        std_scaler = joblib.load('ESTADARIZADOR.JOBLIB')
        model = joblib.load('MODELO.JOBLIB')
        return imputer, encoder, minmax_scaler, std_scaler, model
    except Exception as e:
        st.error(f"Error al cargar los modelos: {e}")
        return None, None, None, None, None

df = load_data()
imputer, encoder, minmax_scaler, std_scaler, model = cargar_artefactos()

# --- PANEL LATERAL (FILTROS) ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3141/3141113.png", width=100)
st.sidebar.title("Filtros Globales")

if not df.empty:
    segmentos_disp = sorted(df['Cluster'].dropna().unique())
    segmentos = st.sidebar.multiselect("Segmento / Clúster", options=segmentos_disp, default=segmentos_disp)
    paises = st.sidebar.multiselect("País", options=df['Pais'].dropna().unique(), default=df['Pais'].dropna().unique())
    categorias = st.sidebar.multiselect("Categoría Favorita", options=df['Categoria_Favorita'].dropna().unique(), default=df['Categoria_Favorita'].dropna().unique())
    canales = st.sidebar.multiselect("Canal Principal", options=df['Canal_Principal'].dropna().unique(), default=df['Canal_Principal'].dropna().unique())

    min_gasto, max_gasto = float(df['Gasto_Total_USD'].min()), float(df['Gasto_Total_USD'].max())
    gasto_rango = st.sidebar.slider("Gasto Total (USD)", min_value=min_gasto, max_value=max_gasto, value=(min_gasto, max_gasto))

    min_recencia, max_recencia = int(df['Recencia_Dias'].min()), int(df['Recencia_Dias'].max())
    recencia_rango = st.sidebar.slider("Recencia (Días)", min_value=min_recencia, max_value=max_recencia, value=(min_recencia, max_recencia))

    # Aplicación de los filtros
    df_filtered = df[
        (df['Cluster'].isin(segmentos)) &
        (df['Pais'].isin(paises)) &
        (df['Categoria_Favorita'].isin(categorias)) &
        (df['Canal_Principal'].isin(canales)) &
        (df['Gasto_Total_USD'] >= gasto_rango[0]) & (df['Gasto_Total_USD'] <= gasto_rango[1]) &
        (df['Recencia_Dias'] >= recencia_rango[0]) & (df['Recencia_Dias'] <= recencia_rango[1])
    ]

    csv_download = df_filtered.to_csv(index=False).encode('utf-8')
    st.sidebar.download_button(label="📥 Descargar Datos Filtrados (CSV)", data=csv_download, file_name="clientes_filtrados.csv", mime="text/csv")
else:
    df_filtered = pd.DataFrame()
    st.sidebar.warning("⚠️ No se encontró la base de datos (clientes_clusterizados.csv).")


# --- CUERPO PRINCIPAL (TABS) ---
st.title("🛍️ Plataforma de Segmentación Andes Retail")
tab1, tab2, tab3 = st.tabs(["📊 Resumen Ejecutivo y KPIs", "📈 Exploración Visual", "🤖 Clasificador de Clientes"])

# TABS 1: Resumen y KPIs
with tab1:
    st.markdown("### 💡 Resumen Ejecutivo y Métricas de Rendimiento")
    if not df_filtered.empty:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("👥 Total Clientes (Filtrados)", f"{len(df_filtered):,}")
        col2.metric("💰 Gasto Promedio (USD)", f"${df_filtered['Gasto_Total_USD'].mean():.2f}")
        col3.metric("📅 Recencia Media (Días)", f"{df_filtered['Recencia_Dias'].mean():.1f}")
        col4.metric("⭐ Satisfacción Promedio", f"{df_filtered['Puntaje_Satisfaccion'].mean():.2f}/5")
        
        st.markdown("---")
        c_izq, c_der = st.columns([1.5, 1])
        
        with c_izq:
            st.subheader("Composición del Segmento")
            opcion_grafico = st.radio("Ver composición por:", ["País", "Categoría Favorita"], horizontal=True)
            var_compo = "Pais" if opcion_grafico == "País" else "Categoria_Favorita"
            fig_pie = px.pie(df_filtered, names=var_compo, hole=0.3, color_discrete_sequence=px.colors.sequential.RdBu)
            st.plotly_chart(fig_pie, use_container_width=True)
            
        with c_der:
            st.subheader("Tabla Comparativa por Clúster")
            df_info = pd.DataFrame.from_dict(cluster_info, orient='index')
            df_info.index.name = "Clúster"
            st.dataframe(df_info, use_container_width=True)
    else:
        st.info("Ajusta los filtros para visualizar la información o asegúrate de haber generado el archivo CSV.")

# TABS 2: Exploración Visual de Clústeres
with tab2:
    st.markdown("### 🔍 Explorador Dinámico 2D")
    st.write("Selecciona las variables numéricas que deseas cruzar para analizar la distribución espacial de los segmentos asignados.")
    
    if not df_filtered.empty:
        num_cols_disp = ['Antiguedad_Meses', 'Recencia_Dias', 'Frecuencia_Compras', 'Gasto_Total_USD', 'Articulos_Por_Orden', 'Descuento_Promedio_Pct', 'Puntaje_Satisfaccion']
        cx, cy = st.columns(2)
        with cx:
            x_eje = st.selectbox("Variable para Eje X", num_cols_disp, index=3) # Gasto
        with cy:
            y_eje = st.selectbox("Variable para Eje Y", num_cols_disp, index=1) # Recencia
            
        fig_scatter = px.scatter(
            df_filtered, x=x_eje, y=y_eje, 
            color=df_filtered['Cluster'].astype(str), 
            color_discrete_sequence=px.colors.qualitative.Set1,
            hover_data=['Pais', 'Categoria_Favorita'],
            title=f"{x_eje} vs {y_eje} diferenciado por Clúster"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.info("No hay datos para explorar.")

# TABS 3: Clasificador de Nuevos Clientes (Modelo Predictivo)
with tab3:
    st.markdown("### 🪄 Asistente Comercial: Simulador Predictivo")
    st.write("Ingresa el comportamiento del nuevo usuario. El algoritmo aplicará el escalamiento, la imputación y te sugerirá la oferta ideal.")
    
    with st.form("clasificador_form"):
        c1, c2, c3 = st.columns(3)
        nuevo_pais = c1.selectbox("País", ["Argentina", "Chile", "Colombia", "México", "Perú"])
        nuevo_cat = c2.selectbox("Categoría Favorita", ["Deportes", "Hogar y Decoración", "Moda y Accesorios", "Salud y Belleza", "Tecnología"])
        nuevo_canal = c3.selectbox("Canal Principal", ["App Móvil", "Social Commerce", "Web Desktop"])

        c4, c5, c6 = st.columns(3)
        ant = c4.number_input("Antigüedad (Meses)", min_value=1, max_value=80, value=12)
        rec = c5.number_input("Recencia (Días)", min_value=1, max_value=1000, value=30)
        fre = c6.number_input("Frecuencia (Compras)", min_value=1, max_value=50, value=5)

        c7, c8, c9, c10 = st.columns(4)
        gast = c7.number_input("Gasto Total (USD)", min_value=10.0, value=150.0)
        art = c8.number_input("Artículos por Orden", min_value=1.0, value=2.0)
        desc = c9.number_input("Descuento Promedio (%)", min_value=0.1, value=5.0)
        sat = c10.number_input("Puntaje de Satisfacción", min_value=1.0, max_value=5.0, value=4.0, step=0.1)

        enviado = st.form_submit_button("✨ Predecir Segmento")

    if enviado and model is not None:
        # Preparación igual al notebook
        df_input = pd.DataFrame({
            'Pais': [nuevo_pais], 'Categoria_Favorita': [nuevo_cat], 'Canal_Principal': [nuevo_canal],
            'Antiguedad_Meses': [float(ant)], 'Recencia_Dias': [float(rec)], 'Frecuencia_Compras': [float(fre)],
            'Gasto_Total_USD': [float(gast)], 'Articulos_Por_Orden': [float(art)], 'Descuento_Promedio_Pct': [float(desc)], 
            'Puntaje_Satisfaccion': [float(sat)]
        })
        
        # 1. Imputación
        num_cols = ['Antiguedad_Meses', 'Recencia_Dias', 'Frecuencia_Compras', 'Gasto_Total_USD', 'Articulos_Por_Orden', 'Descuento_Promedio_Pct', 'Puntaje_Satisfaccion']
        df_input[num_cols] = imputer.transform(df_input[num_cols])
        
        # 2. Codificación One-Hot
        cat_cols = ['Pais', 'Categoria_Favorita', 'Canal_Principal']
        encoded_array = encoder.transform(df_input[cat_cols])
        encoded_cols_names = encoder.get_feature_names_out(cat_cols)
        df_encoded = pd.DataFrame(encoded_array, columns=encoded_cols_names, index=df_input.index)
        df_final = pd.concat([df_input.drop(columns=cat_cols), df_encoded], axis=1)
        
        # 3. Escalado Múltiple
        df_scaled = df_final.copy()
        minmax_col = ['Descuento_Promedio_Pct']
        std_cols = ['Antiguedad_Meses', 'Recencia_Dias', 'Frecuencia_Compras', 'Gasto_Total_USD', 'Articulos_Por_Orden', 'Puntaje_Satisfaccion']
        
        df_scaled[minmax_col] = minmax_scaler.transform(df_scaled[minmax_col])
        df_scaled[std_cols] = std_scaler.transform(df_scaled[std_cols])
        
        # Ordenamiento de Columnas Crítico para Predict
        orden_entrenamiento = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else df_scaled.columns
        df_scaled_final = df_scaled[orden_entrenamiento]
        
        # 4. Predicción
        pred = model.predict(df_scaled_final)[0]
        info_sugerida = cluster_info.get(pred, {"Perfil": "N/A", "Descripción": "N/A", "Oferta": "N/A"})

        # Despliegue del resultado visualmente llamativo
        st.success("Análisis Completado.")
        r_col1, r_col2 = st.columns([1, 2.5])
        with r_col1:
            st.metric(label="Clúster Asignado", value=f"Nº {pred}")
        with r_col2:
            st.markdown(f"**👤 Perfil Detectado:** {info_sugerida['Perfil']}")
            st.markdown(f"**📝 Descripción:** {info_sugerida['Descripción']}")
            st.info(f"**🎁 Oferta Comercial Recomendada:** {info_sugerida['Oferta']}")
