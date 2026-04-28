# SuperFresh - Sistema de prediccion de demanda

Proyecto del modulo **Sistemas de Big Data** del Curso de Especializacion en
Inteligencia Artificial y Big Data.

## Que hace este proyecto

Construye un pipeline completo que, partiendo del historico de ventas de una
cadena de supermercados, predice la demanda futura de cada producto en cada
tienda. El objetivo es optimizar el nivel de stock y evitar tanto las roturas
como el exceso de inventario.

## Arquitectura

```
    CSV bruto
       |
       v
  [01] Generacion / ingestion
       |
       v
  [02] Limpieza y enriquecimiento con PySpark
       |
       v
  [03] Entrenamiento de modelos (ARIMA, Prophet, Random Forest)
       |
       +----> [api] FastAPI para consumir predicciones en tiempo real
       |
       +----> [dashboard] Streamlit para visualizacion
```

## Estructura de carpetas

```
superfresh/
    data/                    CSV de entrada y Parquet generado
    src/
        01_generar_datos.py         Genera dataset sintetico de 3 anos
        02_preprocesamiento_spark.py Limpieza y features con PySpark
        03_modelos_prediccion.py    ARIMA + Prophet + Random Forest
    models/                  Modelos entrenados serializados en pickle
    output/                  Metricas y predicciones CSV
    api/app.py               API FastAPI
    dashboard/dashboard.py   Cuadro de mando Streamlit
    requirements.txt
```

## Como ejecutar el pipeline

### 1. Instalar dependencias

```bash
python -m venv venv
source venv/bin/activate        # En Windows:  venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Ejecutar el pipeline

```bash
python src/01_generar_datos.py
python src/02_preprocesamiento_spark.py
python src/03_modelos_prediccion.py
```

### 3. Levantar la API

```bash
uvicorn api.app:app --reload --port 8000
```

Documentacion interactiva en http://localhost:8000/docs

### 4. Lanzar el dashboard

```bash
streamlit run dashboard/dashboard.py
```

## Modelos usados

| Modelo        | Tipo                          | Variables que usa                 |
|---------------|-------------------------------|-----------------------------------|
| ARIMA         | Estadistico clasico           | Solo la serie temporal            |
| Prophet       | Descomposicion aditiva        | Tendencia y estacionalidad        |
| Random Forest | Ensemble de arboles           | Clima, promociones, lags, etc.    |

## Metricas

- **MAE**  (Error absoluto medio)
- **RMSE** (Raiz del error cuadratico medio)
- **R2**   (Coeficiente de determinacion)

## Licencia

Proyecto academico. Uso libre con atribucion.
