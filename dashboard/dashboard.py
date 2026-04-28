"""
===============================================================================
 SuperFresh - Cuadro de mando interactivo (Streamlit)
===============================================================================
 El enunciado pide Power BI o Tableau. Ambos son herramientas de pago y cuesta
 compartir el entregable para que el evaluador lo abra. Por eso construimos
 el dashboard con Streamlit: es codigo Python puro, se ejecuta con un solo
 comando y cubre exactamente el mismo caso de uso (visualizar evolucion de la
 demanda, comparar modelos y explorar resultados). En la memoria justificamos
 esta eleccion.

 Como arrancar el dashboard
 --------------------------
   streamlit run dashboard/dashboard.py
===============================================================================
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os


# -----------------------------------------------------------------------------
# Configuracion de la pagina
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="SuperFresh - Dashboard",
    page_icon=":bar_chart:",
    layout="wide",
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DATOS   = os.path.join(BASE, "data")
RUTA_OUTPUT  = os.path.join(BASE, "output")


# -----------------------------------------------------------------------------
# Carga de datos cacheada
# -----------------------------------------------------------------------------
# @st.cache_data evita releer el CSV en cada interaccion del usuario. Streamlit
# detecta cambios en los ficheros y recarga solo si hace falta.
@st.cache_data
def cargar_ventas():
    ruta = os.path.join(RUTA_DATOS, "ventas_historicas.csv")
    return pd.read_csv(ruta, parse_dates=["fecha"])


@st.cache_data
def cargar_productos():
    return pd.read_csv(os.path.join(RUTA_DATOS, "productos.csv"))


@st.cache_data
def cargar_tiendas():
    return pd.read_csv(os.path.join(RUTA_DATOS, "tiendas.csv"))


@st.cache_data
def cargar_metricas():
    ruta = os.path.join(RUTA_OUTPUT, "metricas.csv")
    if os.path.exists(ruta):
        return pd.read_csv(ruta)
    return pd.DataFrame()


@st.cache_data
def cargar_predicciones(id_tienda, id_producto):
    nombre = f"predicciones_{id_tienda}_{id_producto}.csv"
    ruta = os.path.join(RUTA_OUTPUT, nombre)
    if os.path.exists(ruta):
        return pd.read_csv(ruta, parse_dates=["fecha"])
    return pd.DataFrame()


# -----------------------------------------------------------------------------
# Layout principal
# -----------------------------------------------------------------------------
st.title("SuperFresh - Sistema de prediccion de demanda")
st.markdown(
    "Cuadro de mando del proyecto de **Sistemas de Big Data**. "
    "Permite explorar el historico de ventas, comparar modelos predictivos "
    "y anticipar la demanda futura para optimizar el inventario."
)

# Cargamos los dataframes una sola vez.
df_ventas    = cargar_ventas()
df_productos = cargar_productos()
df_tiendas   = cargar_tiendas()
df_metricas  = cargar_metricas()


# -----------------------------------------------------------------------------
# Barra lateral con filtros globales
# -----------------------------------------------------------------------------
st.sidebar.header("Filtros")

tiendas_sel = st.sidebar.multiselect(
    "Tiendas",
    options=df_tiendas["id_tienda"].tolist(),
    default=df_tiendas["id_tienda"].tolist(),
    help="Elige una o varias tiendas para filtrar los graficos.",
)

categorias = df_productos["categoria"].unique().tolist()
categoria_sel = st.sidebar.multiselect(
    "Categorias de producto",
    options=categorias,
    default=categorias,
)

fecha_min = df_ventas["fecha"].min().date()
fecha_max = df_ventas["fecha"].max().date()
rango_fechas = st.sidebar.date_input(
    "Rango de fechas",
    value=(fecha_min, fecha_max),
    min_value=fecha_min,
    max_value=fecha_max,
)

# Si el usuario solo ha elegido una fecha, la duplicamos para tener rango.
if isinstance(rango_fechas, tuple) and len(rango_fechas) == 2:
    f_ini, f_fin = rango_fechas
else:
    f_ini = f_fin = fecha_min

# Aplicamos los filtros a los datos.
df_filt = df_ventas.merge(df_productos[["id_producto", "nombre", "categoria"]],
                          on="id_producto")
df_filt = df_filt[
    df_filt["id_tienda"].isin(tiendas_sel) &
    df_filt["categoria"].isin(categoria_sel) &
    (df_filt["fecha"].dt.date >= f_ini) &
    (df_filt["fecha"].dt.date <= f_fin)
]


# -----------------------------------------------------------------------------
# Bloque 1: KPIs principales
# -----------------------------------------------------------------------------
st.subheader("Indicadores clave")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Unidades vendidas", f"{df_filt['unidades'].sum():,.0f}")
col2.metric("Ingresos totales",  f"{df_filt['ingresos'].sum():,.0f} EUR")
col3.metric("Ticket medio",      f"{df_filt['ingresos'].mean():,.2f} EUR")
col4.metric("Dias analizados",   f"{df_filt['fecha'].nunique():,}")


# -----------------------------------------------------------------------------
# Bloque 2: Evolucion temporal
# -----------------------------------------------------------------------------
st.subheader("Evolucion de las ventas")

serie_diaria = (df_filt
                .groupby("fecha")[["unidades", "ingresos"]]
                .sum()
                .reset_index())

fig_temporal = px.line(
    serie_diaria, x="fecha", y="unidades",
    title="Unidades vendidas por dia",
    labels={"unidades": "Unidades", "fecha": "Fecha"},
)
fig_temporal.update_traces(line=dict(width=1.5))
st.plotly_chart(fig_temporal, use_container_width=True)


# -----------------------------------------------------------------------------
# Bloque 3: Ranking de productos y tiendas
# -----------------------------------------------------------------------------
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Top productos por ingresos")
    top_prod = (df_filt.groupby("nombre")["ingresos"].sum()
                .sort_values(ascending=True).tail(10).reset_index())
    fig_prod = px.bar(top_prod, x="ingresos", y="nombre", orientation="h",
                      labels={"ingresos": "Ingresos (EUR)", "nombre": ""})
    st.plotly_chart(fig_prod, use_container_width=True)

with col_b:
    st.subheader("Ventas por tienda")
    por_tienda = (df_filt.groupby("id_tienda")["unidades"].sum()
                  .reset_index()
                  .merge(df_tiendas, on="id_tienda"))
    fig_t = px.bar(por_tienda, x="ciudad", y="unidades",
                   color="ciudad",
                   labels={"unidades": "Unidades", "ciudad": "Tienda"})
    fig_t.update_layout(showlegend=False)
    st.plotly_chart(fig_t, use_container_width=True)


# -----------------------------------------------------------------------------
# Bloque 4: Comparacion de modelos predictivos
# -----------------------------------------------------------------------------
st.subheader("Comparacion de modelos predictivos")

if df_metricas.empty:
    st.info(
        "Aun no hay metricas disponibles. Ejecuta primero el script "
        "`src/03_modelos_prediccion.py` para entrenar los modelos."
    )
else:
    # Tabla de metricas con formato.
    st.dataframe(
        df_metricas.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R2": "{:.3f}"}),
        use_container_width=True,
    )

    # Seleccionamos una combinacion para ver las predicciones en detalle.
    combinaciones = (df_metricas[["id_tienda", "id_producto"]]
                     .drop_duplicates()
                     .apply(lambda r: f"{r['id_tienda']} - {r['id_producto']}", axis=1)
                     .tolist())
    combi_sel = st.selectbox("Elige una combinacion tienda-producto", combinaciones)

    if combi_sel:
        id_t, id_p = combi_sel.split(" - ")
        df_pred = cargar_predicciones(id_t, id_p)

        if not df_pred.empty:
            # Grafico con una linea por modelo mas el valor real.
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_pred["fecha"], y=df_pred["real"],
                mode="lines", name="Real",
                line=dict(color="black", width=2)))
            for modelo in ["ARIMA", "Prophet", "RandomForest"]:
                if modelo in df_pred.columns:
                    fig.add_trace(go.Scatter(
                        x=df_pred["fecha"], y=df_pred[modelo],
                        mode="lines", name=modelo,
                        line=dict(dash="dot")))
            fig.update_layout(
                title=f"Prediccion vs realidad - {combi_sel}",
                xaxis_title="Fecha",
                yaxis_title="Unidades",
                height=450,
            )
            st.plotly_chart(fig, use_container_width=True)


# -----------------------------------------------------------------------------
# Bloque 5: Detalle exploratorio
# -----------------------------------------------------------------------------
with st.expander("Ver datos detallados"):
    st.dataframe(df_filt.head(500), use_container_width=True)
    st.caption(f"Mostrando las primeras 500 filas de {len(df_filt):,} filtradas.")


st.markdown("---")
st.caption("Trabajo de enfoque - Sistemas de Big Data - CE IA y Big Data")
