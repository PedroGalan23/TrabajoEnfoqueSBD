"""
===============================================================================
 SuperFresh - Generador de datos sinteticos de ventas
===============================================================================
 Autor: [Nombre del alumno]
 Modulo: Sistemas de Big Data
 Curso:  Especializacion en Inteligencia Artificial y Big Data

 Proposito
 ---------
 Como SuperFresh no nos ha proporcionado sus datos reales por cuestiones de
 confidencialidad, generamos un dataset sintetico que imita el comportamiento
 tipico de una cadena de supermercados: estacionalidad anual, efecto fin de
 semana, promociones, influencia del clima y eventos puntuales.

 Este fichero es el punto de entrada del pipeline. Todo lo que viene despues
 (Spark, modelos ARIMA/Prophet/Random Forest, API y dashboard) se alimenta del
 CSV que produce este script.

 Salida
 ------
 data/ventas_historicas.csv   -> ventas diarias por tienda y producto
 data/productos.csv           -> catalogo de productos
 data/tiendas.csv             -> catalogo de tiendas
===============================================================================
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

# Fijamos la semilla para que los resultados sean reproducibles.
# Si no lo hicieramos, cada ejecucion generaria un dataset distinto y seria
# imposible comparar modelos entre ellos de forma justa.
np.random.seed(42)

# -----------------------------------------------------------------------------
# 1. Parametros generales del dataset
# -----------------------------------------------------------------------------
# Tres anos de historico son suficientes para que los modelos estacionales
# (ARIMA, Prophet) aprendan al menos dos ciclos anuales completos.
FECHA_INICIO = datetime(2022, 1, 1)
FECHA_FIN    = datetime(2024, 12, 31)

# Catalogo de tiendas. Elegimos ciudades con climas diferentes para que la
# variable "temperatura" aporte informacion util al modelo.
TIENDAS = [
    {"id_tienda": "T01", "ciudad": "Madrid",     "tipo": "urbana"},
    {"id_tienda": "T02", "ciudad": "Valencia",   "tipo": "urbana"},
    {"id_tienda": "T03", "ciudad": "Sevilla",    "tipo": "urbana"},
    {"id_tienda": "T04", "ciudad": "Bilbao",     "tipo": "urbana"},
    {"id_tienda": "T05", "ciudad": "Torrevieja", "tipo": "costera"},
]

# Catalogo de productos. Incluimos productos con estacionalidades muy
# distintas a proposito para que los modelos tengan que capturar patrones
# complejos (helados en verano, paraguas cuando llueve, turron en diciembre).
PRODUCTOS = [
    {"id_producto": "P001", "nombre": "Leche entera 1L",     "categoria": "Lacteos",    "precio": 1.20},
    {"id_producto": "P002", "nombre": "Pan de molde",        "categoria": "Panaderia",  "precio": 1.50},
    {"id_producto": "P003", "nombre": "Helado de vainilla",  "categoria": "Congelados", "precio": 4.90},
    {"id_producto": "P004", "nombre": "Paraguas plegable",   "categoria": "Bazar",      "precio": 9.95},
    {"id_producto": "P005", "nombre": "Agua mineral 1.5L",   "categoria": "Bebidas",    "precio": 0.60},
    {"id_producto": "P006", "nombre": "Turron de Jijona",    "categoria": "Navidad",    "precio": 7.80},
    {"id_producto": "P007", "nombre": "Cerveza 6 pack",      "categoria": "Bebidas",    "precio": 4.50},
    {"id_producto": "P008", "nombre": "Chocolate con leche", "categoria": "Dulces",     "precio": 2.10},
]


def generar_temperatura(fecha, ciudad):
    """
    Devuelve una temperatura diaria verosimil segun la ciudad y la fecha.

    Usamos una funcion senoidal centrada en el dia mas frio del ano (enero).
    La amplitud (diferencia entre verano e invierno) y la media las ajustamos
    por ciudad a partir de datos reales aproximados de AEMET.
    """
    dia_del_ano = fecha.timetuple().tm_yday

    # Cada ciudad tiene su propio perfil termico (media anual, amplitud).
    perfiles = {
        "Madrid":     (15, 12),
        "Valencia":   (18, 10),
        "Sevilla":    (19, 12),
        "Bilbao":     (14,  7),
        "Torrevieja": (19,  9),
    }
    media, amplitud = perfiles[ciudad]

    # Formula estacional: el maximo se alcanza hacia el 15 de agosto (dia 227).
    temp_base = media + amplitud * np.sin(2 * np.pi * (dia_del_ano - 80) / 365)

    # Anadimos ruido gaussiano para simular variabilidad real del dia a dia.
    return round(temp_base + np.random.normal(0, 2.5), 1)


def generar_lluvia(fecha, ciudad):
    """
    Devuelve 1 si ese dia llovio en esa ciudad, 0 en caso contrario.
    La probabilidad depende de la ciudad (Bilbao llueve mas que Sevilla) y del
    mes (en invierno llueve mas que en verano).
    """
    mes = fecha.month
    probabilidades_base = {
        "Madrid": 0.15, "Valencia": 0.10, "Sevilla": 0.08,
        "Bilbao": 0.40, "Torrevieja": 0.08,
    }
    prob = probabilidades_base[ciudad]

    # Ajuste estacional: meses frios mas lluviosos, meses calidos mas secos.
    if mes in [11, 12, 1, 2]:
        prob *= 1.5
    elif mes in [6, 7, 8]:
        prob *= 0.4

    return int(np.random.random() < prob)


def factor_estacional(producto_id, fecha):
    """Multiplicador que aplica el efecto estacionalluviosos del mes."""
    mes = fecha.month

    if producto_id == "P003":  # Helado
        # Maximo en verano, minimo en invierno.
        return 1 + 2.5 * np.sin(2 * np.pi * (mes - 4) / 12)

    if producto_id == "P006":  # Turron
        # Solo se vende de verdad en noviembre y diciembre.
        if mes == 12: return 8.0
        if mes == 11: return 3.0
        return 0.15

    if producto_id == "P007":  # Cerveza
        # Sube en verano y fines de semana.
        factor_verano = 1.5 if mes in [6, 7, 8] else 1.0
        return factor_verano

    if producto_id == "P004":  # Paraguas
        # Muy dependiente de la lluvia, lo tratamos aparte en la funcion
        # principal de ventas.
        return 1.0

    # Resto de productos tienen una estacionalidad suave.
    return 1 + 0.15 * np.sin(2 * np.pi * mes / 12)


def generar_ventas():
    """
    Bucle principal. Para cada combinacion (fecha, tienda, producto) calcula
    el numero de unidades vendidas a partir de los factores de contexto.
    """
    registros = []
    rango_fechas = pd.date_range(FECHA_INICIO, FECHA_FIN, freq="D")
    print(f"Generando ventas desde {FECHA_INICIO.date()} hasta {FECHA_FIN.date()}")
    print(f"Total de dias a simular: {len(rango_fechas)}")

    for fecha in rango_fechas:
        # Los findes suben las ventas aproximadamente un 40 por ciento.
        es_finde = fecha.weekday() >= 5
        factor_finde = 1.4 if es_finde else 1.0

        for tienda in TIENDAS:
            temp = generar_temperatura(fecha, tienda["ciudad"])
            llueve = generar_lluvia(fecha, tienda["ciudad"])

            for producto in PRODUCTOS:
                # Base media de unidades vendidas. Ajustada por producto para
                # que los volumenes tengan sentido (se vende mas pan que
                # paraguas).
                base = {
                    "P001": 120, "P002": 80, "P003": 45, "P004": 8,
                    "P005": 200, "P006": 25, "P007": 60, "P008": 55,
                }[producto["id_producto"]]

                # Aplicamos los factores de contexto uno a uno.
                unidades = base * factor_estacional(producto["id_producto"], fecha) * factor_finde
                # Aseguramos que unidades nunca sea negativa tras los factores.
                unidades = max(0.0, unidades)

                # El paraguas solo se vende de verdad cuando llueve.
                if producto["id_producto"] == "P004":
                    unidades *= 4 if llueve else 0.3

                # Promociones aleatorias que aumentan las ventas un 60 por ciento.
                # En el dataset real las promociones estarian registradas, aqui
                # las sorteamos con una probabilidad del 5 por ciento diario.
                en_promocion = int(np.random.random() < 0.05)
                if en_promocion:
                    unidades *= 1.6

                # Ruido gaussiano para simular la variabilidad propia del
                # comportamiento del consumidor (que nunca es determinista).
                # scale debe ser >= 0, por eso forzamos un minimo.
                ruido = np.random.normal(0, max(unidades * 0.1, 0.1))
                unidades = max(0, int(unidades + ruido))

                registros.append({
                    "fecha":        fecha.strftime("%Y-%m-%d"),
                    "id_tienda":    tienda["id_tienda"],
                    "id_producto":  producto["id_producto"],
                    "unidades":     unidades,
                    "precio":       producto["precio"],
                    "ingresos":     round(unidades * producto["precio"], 2),
                    "temperatura":  temp,
                    "llueve":       llueve,
                    "en_promocion": en_promocion,
                    "es_finde":     int(es_finde),
                    "mes":          fecha.month,
                    "dia_semana":   fecha.weekday(),
                })

    return pd.DataFrame(registros)


def main():
    """Funcion principal: genera los tres CSV y los guarda en disco."""
    ruta_salida = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(ruta_salida, exist_ok=True)

    # Guardamos catalogos (pequenos) y hechos (grandes) por separado, como
    # se haria en un modelo en estrella de un data warehouse.
    pd.DataFrame(TIENDAS).to_csv(
        os.path.join(ruta_salida, "tiendas.csv"), index=False)
    pd.DataFrame(PRODUCTOS).to_csv(
        os.path.join(ruta_salida, "productos.csv"), index=False)

    df_ventas = generar_ventas()
    ruta_ventas = os.path.join(ruta_salida, "ventas_historicas.csv")
    df_ventas.to_csv(ruta_ventas, index=False)

    print(f"\nResumen del dataset generado")
    print("-" * 50)
    print(f"Registros totales: {len(df_ventas):,}")
    print(f"Unidades vendidas: {df_ventas['unidades'].sum():,}")
    print(f"Ingresos totales:  {df_ventas['ingresos'].sum():,.2f} euros")
    print(f"Periodo:           {df_ventas['fecha'].min()} a {df_ventas['fecha'].max()}")
    print(f"Fichero guardado:  {ruta_ventas}")


if __name__ == "__main__":
    main()
