"""
===============================================================================
 SuperFresh - Preprocesamiento con Apache Spark (PySpark)
===============================================================================
 Este script cubre el requisito de usar una herramienta de Big Data para el
 procesamiento de grandes volumenes de datos. Aunque nuestro CSV quepa
 comodamente en memoria, la sintaxis de PySpark es la misma si manana
 escalamos a cientos de millones de filas sobre un cluster.

 Que hace este script
 --------------------
 1. Inicia una SparkSession local.
 2. Lee el CSV de ventas como un DataFrame de Spark.
 3. Limpia nulos, tipos y outliers.
 4. Enriquece los datos con variables derivadas utiles para los modelos
    (medias moviles, retardos, agregados por mes, etc.).
 5. Guarda el resultado en formato Parquet (mas rapido y compacto que CSV).
===============================================================================
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import os


def crear_sesion_spark():
    """
    Crea la SparkSession. En un cluster real cambiariamos 'local[*]' por la
    URL del master de YARN o Kubernetes; aqui usamos todos los nucleos de
    la maquina local.
    """
    return (SparkSession.builder
            .appName("SuperFresh_Preprocesamiento")
            # Usamos todos los cores disponibles en la maquina local.
            .master("local[*]")
            # 4 GB de memoria para el driver; suficiente para este dataset.
            .config("spark.driver.memory", "4g")
            # Silenciamos los logs INFO, que son muy ruidosos.
            .config("spark.sql.shuffle.partitions", "8")
            .getOrCreate())


def cargar_datos(spark, ruta_datos):
    """
    Lee los tres CSV y hace el join en estrella. El resultado es un unico
    DataFrame "ancho" con toda la informacion denormalizada, que es como
    suelen trabajar los motores de Big Data (penalizan los joins repetidos).
    """
    ventas = (spark.read
              .option("header", True)
              .option("inferSchema", True)
              .csv(os.path.join(ruta_datos, "ventas_historicas.csv")))

    productos = (spark.read
                 .option("header", True)
                 .option("inferSchema", True)
                 .csv(os.path.join(ruta_datos, "productos.csv")))

    tiendas = (spark.read
               .option("header", True)
               .option("inferSchema", True)
               .csv(os.path.join(ruta_datos, "tiendas.csv")))

    # Join en estrella: hechos (ventas) + dimensiones (productos, tiendas).
    df = (ventas
          .join(productos, "id_producto", "left")
          .join(tiendas, "id_tienda", "left"))

    return df


def limpiar(df):
    """
    Limpieza basica: convertir tipos, descartar nulos y filtrar outliers.
    En un proyecto real gran parte del tiempo se va en esta fase; aqui el
    dataset ya viene razonablemente limpio por ser sintetico.
    """
    # Aseguramos que la fecha es un tipo date, no string.
    df = df.withColumn("fecha", F.to_date("fecha", "yyyy-MM-dd"))

    # Quitamos filas con fecha nula (corruptas).
    df = df.filter(F.col("fecha").isNotNull())

    # Descartamos ventas negativas (imposibles) y outliers extremos. Usamos
    # el percentil 99 como umbral: todo lo que lo supere lo recortamos.
    p99 = df.approxQuantile("unidades", [0.99], 0.01)[0]
    df = df.filter((F.col("unidades") >= 0) & (F.col("unidades") <= p99 * 1.5))

    return df


def crear_variables_derivadas(df):
    """
    Anade variables que los modelos suelen aprovechar bien. Las calculamos
    con funciones de ventana de Spark, que son equivalentes a los window
    functions de SQL.
    """
    # Ventana ordenada por fecha y particionada por tienda+producto. Esto
    # nos permite calcular retardos (lags) y medias moviles sin mezclar
    # series de distintos productos.
    ventana = (Window
               .partitionBy("id_tienda", "id_producto")
               .orderBy("fecha"))

    # Retardo de 1 dia: ventas del dia anterior.
    df = df.withColumn("unidades_lag_1", F.lag("unidades", 1).over(ventana))

    # Retardo de 7 dias: ventas del mismo dia de la semana anterior. Muy util
    # cuando hay un patron semanal marcado.
    df = df.withColumn("unidades_lag_7", F.lag("unidades", 7).over(ventana))

    # Media movil de 7 dias. rangeBetween(-6, 0) incluye el dia actual y los
    # seis anteriores. Suaviza el ruido diario y hace visibles las tendencias.
    ventana_7d = ventana.rowsBetween(-6, 0)
    df = df.withColumn("media_movil_7d", F.avg("unidades").over(ventana_7d))

    # Media movil de 30 dias. Capta la tendencia de medio plazo.
    ventana_30d = ventana.rowsBetween(-29, 0)
    df = df.withColumn("media_movil_30d", F.avg("unidades").over(ventana_30d))

    # Variables cicloides para el mes y dia de la semana. Convertir una
    # variable ciclica (enero=1, diciembre=12) a seno/coseno evita que el
    # modelo aprenda que diciembre esta "muy lejos" de enero.
    df = df.withColumn("mes_sin", F.sin(2 * F.lit(3.14159) * F.col("mes") / 12))
    df = df.withColumn("mes_cos", F.cos(2 * F.lit(3.14159) * F.col("mes") / 12))
    df = df.withColumn("dow_sin", F.sin(2 * F.lit(3.14159) * F.col("dia_semana") / 7))
    df = df.withColumn("dow_cos", F.cos(2 * F.lit(3.14159) * F.col("dia_semana") / 7))

    # Descartamos las primeras filas de cada serie, donde los lags son nulos.
    df = df.filter(F.col("unidades_lag_7").isNotNull())

    return df


def generar_agregados(df, ruta_salida):
    """
    Crea tablas agregadas que consumira el dashboard. Son mucho mas pequenas
    que la tabla de hechos y permiten que Power BI responda al instante.
    """
    # Ventas agregadas por dia y categoria (evolucion temporal).
    agg_dia_categoria = (df
                         .groupBy("fecha", "categoria")
                         .agg(F.sum("unidades").alias("unidades"),
                              F.sum("ingresos").alias("ingresos"))
                         .orderBy("fecha", "categoria"))

    # Ventas agregadas por tienda y mes (comparativa de tiendas).
    agg_tienda_mes = (df
                      .withColumn("anio_mes", F.date_format("fecha", "yyyy-MM"))
                      .groupBy("id_tienda", "ciudad", "anio_mes")
                      .agg(F.sum("unidades").alias("unidades"),
                           F.sum("ingresos").alias("ingresos"))
                      .orderBy("anio_mes", "id_tienda"))

    # Top productos por ingresos (ranking).
    top_productos = (df
                     .groupBy("id_producto", "nombre", "categoria")
                     .agg(F.sum("unidades").alias("unidades"),
                          F.sum("ingresos").alias("ingresos"))
                     .orderBy(F.desc("ingresos")))

    # Guardamos en CSV por comodidad del dashboard; en Parquet para el
    # pipeline interno (mas rapido de releer desde Python).
    agg_dia_categoria.toPandas().to_csv(
        os.path.join(ruta_salida, "agg_dia_categoria.csv"), index=False)
    agg_tienda_mes.toPandas().to_csv(
        os.path.join(ruta_salida, "agg_tienda_mes.csv"), index=False)
    top_productos.toPandas().to_csv(
        os.path.join(ruta_salida, "top_productos.csv"), index=False)

    print("Agregados generados correctamente.")


def main():
    """Orquesta el pipeline completo."""
    ruta_base = os.path.join(os.path.dirname(__file__), "..")
    ruta_datos = os.path.join(ruta_base, "data")

    print("Iniciando SparkSession...")
    spark = crear_sesion_spark()
    spark.sparkContext.setLogLevel("ERROR")

    print("\n1. Cargando datos...")
    df = cargar_datos(spark, ruta_datos)
    print(f"   Filas iniciales: {df.count():,}")

    print("\n2. Limpiando...")
    df = limpiar(df)
    print(f"   Filas tras limpieza: {df.count():,}")

    print("\n3. Creando variables derivadas...")
    df = crear_variables_derivadas(df)

    print("\n4. Persistiendo dataset enriquecido en Parquet...")
    # Parquet es columnar, comprimido y mucho mas rapido que CSV para lectura.
    ruta_parquet = os.path.join(ruta_datos, "ventas_procesadas.parquet")
    (df.coalesce(1)
       .write.mode("overwrite")
       .parquet(ruta_parquet))

    # Tambien volcamos una version en CSV para facilitar su uso desde pandas.
    (df.coalesce(1)
       .write.mode("overwrite")
       .option("header", True)
       .csv(os.path.join(ruta_datos, "ventas_procesadas_csv")))

    print("\n5. Generando tablas agregadas para el dashboard...")
    generar_agregados(df, ruta_datos)

    # Estadisticas rapidas para verificar que todo ha ido bien.
    print("\nEstadisticas finales")
    print("-" * 50)
    df.select("unidades", "ingresos", "media_movil_7d").describe().show()

    spark.stop()
    print("SparkSession cerrada.")


if __name__ == "__main__":
    main()
