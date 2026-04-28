"""
===============================================================================
 SuperFresh - Modelos de prediccion de demanda
===============================================================================
 Entrenamos y comparamos tres enfoques muy distintos:

   ARIMA         -> estadistico clasico para series temporales univariantes.
   Prophet       -> aditivo, desarrollado por Meta. Maneja estacionalidades
                    multiples y festivos con poca configuracion.
   Random Forest -> ensemble de arboles. Permite incorporar variables
                    externas (temperatura, lluvia, promociones, lags) y
                    capturar interacciones no lineales.

 Metricas usadas
 ---------------
   MAE   -> error medio absoluto. Interpretable en unidades del producto.
   RMSE  -> raiz del error cuadratico medio. Penaliza errores grandes.
   R2    -> coeficiente de determinacion. Cuanto mejora el modelo frente
            a predecir siempre la media.

 Para cada producto elegimos una tienda (T01 Madrid) y entrenamos las tres
 tecnicas. Los resultados se persisten para el dashboard y la API.
===============================================================================
"""

import pandas as pd
import numpy as np
import pickle
import warnings
import os

from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Prophet y statsmodels son verbosos; silenciamos los warnings para ver la
# salida util de nuestro script.
warnings.filterwarnings("ignore")

# Proporcion de datos que usamos para entrenamiento. El resto queda para test.
# 80/20 es una particion clasica para series temporales cortas.
TRAIN_RATIO = 0.8


def cargar_serie(ruta_csv, id_tienda, id_producto):
    """
    Carga el CSV procesado, filtra por tienda y producto y devuelve una
    serie temporal diaria lista para modelar.
    """
    df = pd.read_csv(ruta_csv, parse_dates=["fecha"])
    df = df[(df["id_tienda"] == id_tienda) &
            (df["id_producto"] == id_producto)].copy()
    df = df.sort_values("fecha").reset_index(drop=True)
    return df


def dividir_train_test(df, ratio=TRAIN_RATIO):
    """Corte temporal: el futuro nunca puede filtrarse al pasado."""
    corte = int(len(df) * ratio)
    return df.iloc[:corte].copy(), df.iloc[corte:].copy()


def evaluar(y_real, y_pred, nombre_modelo):
    """Imprime las metricas y las devuelve como diccionario."""
    mae  = mean_absolute_error(y_real, y_pred)
    rmse = np.sqrt(mean_squared_error(y_real, y_pred))
    r2   = r2_score(y_real, y_pred)
    print(f"   {nombre_modelo:<15} MAE={mae:7.2f}  RMSE={rmse:7.2f}  R2={r2:6.3f}")
    return {"modelo": nombre_modelo, "MAE": mae, "RMSE": rmse, "R2": r2}


# -----------------------------------------------------------------------------
# Modelo 1: ARIMA
# -----------------------------------------------------------------------------
def entrenar_arima(train, test):
    """
    ARIMA(p, d, q):
        p = orden autorregresivo (cuantos lags usamos).
        d = numero de diferenciaciones para hacer la serie estacionaria.
        q = orden de la media movil.

    En un proyecto real usariamos auto_arima de pmdarima para encontrar la
    mejor combinacion. Aqui fijamos (5, 1, 0) porque funciona razonablemente
    bien en series de ventas diarias con cierta autocorrelacion.
    """
    serie_train = train.set_index("fecha")["unidades"].asfreq("D").fillna(0)
    modelo = ARIMA(serie_train, order=(5, 1, 0))
    modelo_ajustado = modelo.fit()

    # Prediccion a horizonte igual al tamano del test.
    pred = modelo_ajustado.forecast(steps=len(test))
    pred.index = test["fecha"].values
    return pred.values, modelo_ajustado


# -----------------------------------------------------------------------------
# Modelo 2: Prophet
# -----------------------------------------------------------------------------
def entrenar_prophet(train, test):
    """
    Prophet espera columnas llamadas 'ds' (fecha) e 'y' (valor). Activamos
    estacionalidad diaria y anual; desactivamos la mensual porque en nuestras
    series no aporta. Los festivos espanoles podriamos anadirlos con
    add_country_holidays('ES'), pero lo dejamos comentado para simplificar.
    """
    df_train = train[["fecha", "unidades"]].rename(
        columns={"fecha": "ds", "unidades": "y"})

    modelo = Prophet(
        yearly_seasonality=True,    # captura ciclos anuales (verano/invierno)
        weekly_seasonality=True,    # captura el efecto fin de semana
        daily_seasonality=False,
        changepoint_prior_scale=0.05,  # flexibilidad de los cambios de tendencia
    )
    # modelo.add_country_holidays(country_name="ES")
    modelo.fit(df_train)

    # Preparamos el futuro: mismas fechas que el test.
    futuro = test[["fecha"]].rename(columns={"fecha": "ds"})
    forecast = modelo.predict(futuro)
    # Prophet puede predecir valores negativos; los recortamos a 0 porque
    # no tiene sentido vender menos de cero unidades.
    return np.maximum(forecast["yhat"].values, 0), modelo


# -----------------------------------------------------------------------------
# Modelo 3: Random Forest
# -----------------------------------------------------------------------------
# Variables explicativas que usara el bosque. Todas estan disponibles tanto
# en entrenamiento como en inferencia (no leakage).
FEATURES_RF = [
    "temperatura", "llueve", "en_promocion", "es_finde",
    "mes", "dia_semana",
    "unidades_lag_1", "unidades_lag_7",
    "media_movil_7d", "media_movil_30d",
    "mes_sin", "mes_cos", "dow_sin", "dow_cos",
]


def entrenar_random_forest(train, test):
    """
    Random Forest tabular estandar. Elegimos 200 arboles como compromiso
    entre precision y tiempo. max_depth limitado evita sobreajuste.
    """
    X_train = train[FEATURES_RF]
    y_train = train["unidades"]
    X_test  = test[FEATURES_RF]

    modelo = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=3,
        n_jobs=-1,           # usa todos los cores disponibles
        random_state=42,     # reproducibilidad
    )
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    return pred, modelo


# -----------------------------------------------------------------------------
# Orquestacion
# -----------------------------------------------------------------------------
def procesar_combinacion(ruta_csv, id_tienda, id_producto, ruta_modelos):
    """
    Corre los tres modelos para una combinacion tienda-producto y devuelve
    un resumen con las metricas y las predicciones.
    """
    print(f"\n>> Tienda={id_tienda}  Producto={id_producto}")

    df = cargar_serie(ruta_csv, id_tienda, id_producto)
    train, test = dividir_train_test(df)

    resultados = []
    predicciones = {"fecha": test["fecha"].values,
                    "real":  test["unidades"].values}

    # ARIMA
    pred_arima, modelo_arima = entrenar_arima(train, test)
    resultados.append(evaluar(test["unidades"].values, pred_arima, "ARIMA"))
    predicciones["ARIMA"] = pred_arima

    # Prophet
    pred_prophet, modelo_prophet = entrenar_prophet(train, test)
    resultados.append(evaluar(test["unidades"].values, pred_prophet, "Prophet"))
    predicciones["Prophet"] = pred_prophet

    # Random Forest
    pred_rf, modelo_rf = entrenar_random_forest(train, test)
    resultados.append(evaluar(test["unidades"].values, pred_rf, "RandomForest"))
    predicciones["RandomForest"] = pred_rf

    # Persistimos el Random Forest porque es el que usara la API. Los modelos
    # ARIMA y Prophet tambien se podrian guardar, pero para la demo con uno
    # es suficiente.
    nombre_fichero = f"rf_{id_tienda}_{id_producto}.pkl"
    ruta_pkl = os.path.join(ruta_modelos, nombre_fichero)
    with open(ruta_pkl, "wb") as f:
        pickle.dump(modelo_rf, f)

    return resultados, predicciones


def main():
    ruta_base = os.path.join(os.path.dirname(__file__), "..")
    # El CSV producido por Spark queda dentro de una carpeta con nombre
    # autogenerado; aqui usamos directamente la version no procesada por
    # comodidad. En el pipeline real se leeria el Parquet.
    ruta_csv = os.path.join(ruta_base, "data", "ventas_historicas.csv")

    ruta_modelos = os.path.join(ruta_base, "models")
    os.makedirs(ruta_modelos, exist_ok=True)
    ruta_output = os.path.join(ruta_base, "output")
    os.makedirs(ruta_output, exist_ok=True)

    # Cargamos primero el CSV bruto y le aplicamos el mismo enriquecimiento
    # que hizo Spark, pero en pandas (para no depender de la salida de Spark
    # cuando corremos solo este script).
    df_bruto = pd.read_csv(ruta_csv, parse_dates=["fecha"])
    df_bruto = df_bruto.sort_values(["id_tienda", "id_producto", "fecha"])
    df_bruto["unidades_lag_1"] = df_bruto.groupby(
        ["id_tienda", "id_producto"])["unidades"].shift(1)
    df_bruto["unidades_lag_7"] = df_bruto.groupby(
        ["id_tienda", "id_producto"])["unidades"].shift(7)
    df_bruto["media_movil_7d"] = df_bruto.groupby(
        ["id_tienda", "id_producto"])["unidades"].transform(
            lambda s: s.rolling(7, min_periods=1).mean())
    df_bruto["media_movil_30d"] = df_bruto.groupby(
        ["id_tienda", "id_producto"])["unidades"].transform(
            lambda s: s.rolling(30, min_periods=1).mean())
    df_bruto["mes_sin"] = np.sin(2 * np.pi * df_bruto["mes"] / 12)
    df_bruto["mes_cos"] = np.cos(2 * np.pi * df_bruto["mes"] / 12)
    df_bruto["dow_sin"] = np.sin(2 * np.pi * df_bruto["dia_semana"] / 7)
    df_bruto["dow_cos"] = np.cos(2 * np.pi * df_bruto["dia_semana"] / 7)
    df_bruto = df_bruto.dropna().reset_index(drop=True)

    # Guardamos el CSV enriquecido para que el script siga trabajando con
    # un unico fichero de entrada.
    ruta_enriquecido = os.path.join(ruta_base, "data", "ventas_enriquecidas.csv")
    df_bruto.to_csv(ruta_enriquecido, index=False)

    # Elegimos una seleccion representativa de combinaciones para no
    # multiplicar los tiempos de entrenamiento. En produccion entrenariamos
    # uno por cada (tienda, producto).
    combinaciones = [
        ("T01", "P001"),  # Madrid, Leche       -> demanda estable
        ("T01", "P003"),  # Madrid, Helado      -> muy estacional
        ("T05", "P004"),  # Torrevieja, Paraguas-> depende del clima
        ("T02", "P006"),  # Valencia, Turron    -> pico en diciembre
    ]

    resumen_global = []
    for id_tienda, id_producto in combinaciones:
        resultados, predicciones = procesar_combinacion(
            ruta_enriquecido, id_tienda, id_producto, ruta_modelos)

        for r in resultados:
            r["id_tienda"]   = id_tienda
            r["id_producto"] = id_producto
            resumen_global.append(r)

        # Guardamos las predicciones del test set para el dashboard.
        nombre = f"predicciones_{id_tienda}_{id_producto}.csv"
        pd.DataFrame(predicciones).to_csv(
            os.path.join(ruta_output, nombre), index=False)

    # Tabla resumen con las metricas de todos los modelos.
    df_metricas = pd.DataFrame(resumen_global)
    df_metricas.to_csv(os.path.join(ruta_output, "metricas.csv"), index=False)

    print("\nResumen global de metricas")
    print("=" * 70)
    print(df_metricas.to_string(index=False))


if __name__ == "__main__":
    main()
