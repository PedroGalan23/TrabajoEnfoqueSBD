"""
===============================================================================
 SuperFresh - API de predicciones con FastAPI
===============================================================================
 Expone los modelos entrenados para que cualquier cliente (el dashboard, el
 ERP de la cadena, una app movil de los gerentes, etc.) pueda pedir
 predicciones en tiempo real sin saber nada de Python ni de Scikit-Learn.

 Endpoints
 ---------
   GET  /              -> mensaje de bienvenida y estado.
   GET  /productos     -> lista de combinaciones disponibles.
   POST /predecir      -> predice unidades dadas las variables de contexto.
   GET  /historico/... -> devuelve ultimas N ventas de una serie.

 Como arrancarla
 ---------------
   uvicorn api.app:app --reload --port 8000

 La documentacion interactiva (Swagger UI) queda en:
   http://localhost:8000/docs
===============================================================================
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import pickle
import os

# Creamos la aplicacion FastAPI con metadatos que aparecen en la documentacion
# autogenerada (/docs). Es importante mantenerla descriptiva: es la puerta de
# entrada para los desarrolladores que integren este servicio.
app = FastAPI(
    title="SuperFresh Prediction API",
    description="Servicio de predicciones de demanda basado en modelos de ML.",
    version="1.0.0",
)

# Ruta base del proyecto, calculada relativa a este fichero.
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_MODELOS = os.path.join(BASE, "models")
RUTA_DATOS   = os.path.join(BASE, "data", "ventas_enriquecidas.csv")

# Cargamos los modelos en memoria una sola vez, al arrancar la API. Asi no
# pagamos el coste de deserializar el pickle en cada peticion.
MODELOS = {}
for nombre in os.listdir(RUTA_MODELOS) if os.path.exists(RUTA_MODELOS) else []:
    if nombre.startswith("rf_") and nombre.endswith(".pkl"):
        # Nombre tipo: rf_T01_P001.pkl  ->  clave "T01_P001"
        clave = nombre.replace("rf_", "").replace(".pkl", "")
        with open(os.path.join(RUTA_MODELOS, nombre), "rb") as f:
            MODELOS[clave] = pickle.load(f)


class PeticionPrediccion(BaseModel):
    """
    Esquema de la peticion. Pydantic valida automaticamente los tipos y
    devuelve un 422 si el cliente manda datos mal formados.
    """
    id_tienda:       str   = Field(..., example="T01")
    id_producto:     str   = Field(..., example="P001")
    temperatura:     float = Field(..., example=22.5)
    llueve:          int   = Field(..., ge=0, le=1, example=0)
    en_promocion:    int   = Field(..., ge=0, le=1, example=0)
    es_finde:        int   = Field(..., ge=0, le=1, example=1)
    mes:             int   = Field(..., ge=1, le=12, example=7)
    dia_semana:      int   = Field(..., ge=0, le=6, example=5)
    unidades_lag_1:  float = Field(..., example=120.0)
    unidades_lag_7:  float = Field(..., example=115.0)
    media_movil_7d:  float = Field(..., example=118.5)
    media_movil_30d: float = Field(..., example=122.3)


class RespuestaPrediccion(BaseModel):
    """Esquema de la respuesta. Devolvemos el numero estimado y metadatos."""
    id_tienda:          str
    id_producto:        str
    unidades_estimadas: float
    intervalo_bajo:     float
    intervalo_alto:     float
    modelo_usado:       str


@app.get("/")
def raiz():
    """Endpoint de salud. Devuelve estado y modelos cargados."""
    return {
        "servicio": "SuperFresh Prediction API",
        "estado":   "activo",
        "modelos_cargados": list(MODELOS.keys()),
        "total_modelos":    len(MODELOS),
    }


@app.get("/productos")
def listar_productos():
    """Devuelve las combinaciones tienda-producto disponibles."""
    if not MODELOS:
        raise HTTPException(
            status_code=503,
            detail="No hay modelos cargados. Ejecuta primero el script de entrenamiento.",
        )
    return {"combinaciones": list(MODELOS.keys())}


@app.post("/predecir", response_model=RespuestaPrediccion)
def predecir(peticion: PeticionPrediccion):
    """
    Predice las unidades que se venderan manana dados los datos actuales.
    Devolvemos tambien un intervalo de confianza aproximado a partir de la
    dispersion entre los arboles del bosque.
    """
    clave = f"{peticion.id_tienda}_{peticion.id_producto}"
    if clave not in MODELOS:
        raise HTTPException(
            status_code=404,
            detail=f"No existe modelo para {clave}. Opciones: {list(MODELOS.keys())}",
        )

    modelo = MODELOS[clave]

    # Construimos el vector de features respetando el mismo orden que se uso
    # en entrenamiento. Cualquier desalineacion aqui daria predicciones
    # sin sentido.
    vector = pd.DataFrame([{
        "temperatura":     peticion.temperatura,
        "llueve":          peticion.llueve,
        "en_promocion":    peticion.en_promocion,
        "es_finde":        peticion.es_finde,
        "mes":             peticion.mes,
        "dia_semana":      peticion.dia_semana,
        "unidades_lag_1":  peticion.unidades_lag_1,
        "unidades_lag_7":  peticion.unidades_lag_7,
        "media_movil_7d":  peticion.media_movil_7d,
        "media_movil_30d": peticion.media_movil_30d,
        "mes_sin":         np.sin(2 * np.pi * peticion.mes / 12),
        "mes_cos":         np.cos(2 * np.pi * peticion.mes / 12),
        "dow_sin":         np.sin(2 * np.pi * peticion.dia_semana / 7),
        "dow_cos":         np.cos(2 * np.pi * peticion.dia_semana / 7),
    }])

    # Prediccion puntual y prediccion por cada arbol para calcular intervalo.
    prediccion = modelo.predict(vector)[0]
    predicciones_arboles = np.array([
        arbol.predict(vector)[0] for arbol in modelo.estimators_
    ])

    # Intervalo empirico: percentiles 10 y 90 de las predicciones de los
    # arboles individuales. Es una aproximacion; para un intervalo formal
    # deberiamos usar quantile forests o bootstrap.
    intervalo_bajo = float(np.percentile(predicciones_arboles, 10))
    intervalo_alto = float(np.percentile(predicciones_arboles, 90))

    return RespuestaPrediccion(
        id_tienda=peticion.id_tienda,
        id_producto=peticion.id_producto,
        unidades_estimadas=round(float(prediccion), 1),
        intervalo_bajo=round(max(0, intervalo_bajo), 1),
        intervalo_alto=round(intervalo_alto, 1),
        modelo_usado="RandomForestRegressor",
    )


@app.get("/historico/{id_tienda}/{id_producto}")
def historico(id_tienda: str, id_producto: str, n: int = 30):
    """
    Devuelve las ultimas N ventas reales de una serie. Util para que el
    dashboard pueda pintar historico y prediccion en el mismo grafico.
    """
    if not os.path.exists(RUTA_DATOS):
        raise HTTPException(status_code=503,
                            detail="No hay datos historicos disponibles.")

    df = pd.read_csv(RUTA_DATOS, parse_dates=["fecha"])
    df = df[(df["id_tienda"] == id_tienda) &
            (df["id_producto"] == id_producto)]
    if df.empty:
        raise HTTPException(status_code=404, detail="Serie no encontrada.")

    df = df.sort_values("fecha").tail(n)
    return {
        "id_tienda":   id_tienda,
        "id_producto": id_producto,
        "historico": [
            {"fecha": f.strftime("%Y-%m-%d"), "unidades": int(u)}
            for f, u in zip(df["fecha"], df["unidades"])
        ],
    }
