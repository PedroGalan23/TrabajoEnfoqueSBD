"""
Genera las imagenes que se incluiran en el documento Word:
  - Grafico de ventas historicas
  - Comparacion de modelos (real vs predicho)
  - Heatmap de correlaciones / importancia de variables
  - Tabla resumen de metricas como imagen
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import pickle
import os

plt.rcParams["figure.dpi"]  = 120
plt.rcParams["savefig.dpi"] = 120
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.spines.top"]   = False
plt.rcParams["axes.spines.right"] = False

BASE = "/home/claude/superfresh"
OUT  = os.path.join(BASE, "output", "figuras")
os.makedirs(OUT, exist_ok=True)

# -----------------------------------------------------------------------------
# Figura 1: ventas historicas totales
# -----------------------------------------------------------------------------
df = pd.read_csv(os.path.join(BASE, "data", "ventas_historicas.csv"),
                 parse_dates=["fecha"])

fig, ax = plt.subplots(figsize=(10, 4.2))
diario = df.groupby("fecha")["unidades"].sum()
ax.plot(diario.index, diario.values, color="#1f4e79", linewidth=0.8)
# Suavizado con media movil de 30 dias para ver tendencia.
ax.plot(diario.index, diario.rolling(30).mean().values,
        color="#d9480f", linewidth=2.0, label="Media movil 30 dias")
ax.set_title("Ventas diarias totales - SuperFresh (2022-2024)", fontsize=12, fontweight="bold")
ax.set_xlabel("Fecha")
ax.set_ylabel("Unidades vendidas")
ax.legend(loc="upper left", frameon=False)
ax.grid(True, linestyle=":", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "01_ventas_historicas.png"))
plt.close()

# -----------------------------------------------------------------------------
# Figura 2: descomposicion estacional - helado en Madrid
# -----------------------------------------------------------------------------
df_helado = df[(df["id_tienda"] == "T01") & (df["id_producto"] == "P003")]
df_helado = df_helado.sort_values("fecha")

fig, ax = plt.subplots(figsize=(10, 4.2))
ax.plot(df_helado["fecha"], df_helado["unidades"],
        color="#2e7d32", linewidth=0.8)
ax.set_title("Ventas de helado en Madrid - patron estacional", fontsize=12, fontweight="bold")
ax.set_xlabel("Fecha")
ax.set_ylabel("Unidades")
ax.grid(True, linestyle=":", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "02_estacionalidad_helado.png"))
plt.close()

# -----------------------------------------------------------------------------
# Figura 3: prediccion vs real de los tres modelos
# -----------------------------------------------------------------------------
pred = pd.read_csv(os.path.join(BASE, "output", "predicciones_T01_P003.csv"),
                   parse_dates=["fecha"])

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(pred["fecha"], pred["real"], color="black", linewidth=1.8, label="Real")
ax.plot(pred["fecha"], pred["ARIMA"], color="#c62828", linewidth=1.2,
        linestyle="--", label="ARIMA")
ax.plot(pred["fecha"], pred["Prophet"], color="#1565c0", linewidth=1.2,
        linestyle="--", label="Prophet")
ax.plot(pred["fecha"], pred["RandomForest"], color="#2e7d32", linewidth=1.5,
        label="Random Forest")
ax.set_title("Prediccion vs realidad - Helado en Madrid (test set)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Fecha")
ax.set_ylabel("Unidades")
ax.legend(loc="upper right", frameon=False)
ax.grid(True, linestyle=":", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "03_comparacion_modelos.png"))
plt.close()

# -----------------------------------------------------------------------------
# Figura 4: importancia de variables del Random Forest
# -----------------------------------------------------------------------------
with open(os.path.join(BASE, "models", "rf_T01_P003.pkl"), "rb") as f:
    rf = pickle.load(f)

features = [
    "temperatura", "llueve", "en_promocion", "es_finde",
    "mes", "dia_semana",
    "unidades_lag_1", "unidades_lag_7",
    "media_movil_7d", "media_movil_30d",
    "mes_sin", "mes_cos", "dow_sin", "dow_cos",
]
importancias = pd.DataFrame({
    "variable": features,
    "importancia": rf.feature_importances_,
}).sort_values("importancia", ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(importancias["variable"], importancias["importancia"],
        color="#1f4e79", edgecolor="#0b2a4a")
ax.set_title("Importancia de variables - Random Forest (helado Madrid)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Importancia relativa")
ax.grid(True, axis="x", linestyle=":", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "04_importancia_variables.png"))
plt.close()

# -----------------------------------------------------------------------------
# Figura 5: comparacion de metricas (barras agrupadas)
# -----------------------------------------------------------------------------
metr = pd.read_csv(os.path.join(BASE, "output", "metricas.csv"))
metr["combi"] = metr["id_tienda"] + "-" + metr["id_producto"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
# MAE
piv = metr.pivot(index="combi", columns="modelo", values="MAE")
piv = piv[["ARIMA", "Prophet", "RandomForest"]]
piv.plot(kind="bar", ax=axes[0],
         color=["#c62828", "#1565c0", "#2e7d32"], edgecolor="black")
axes[0].set_title("MAE por modelo y producto", fontweight="bold")
axes[0].set_ylabel("MAE (unidades)")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=0)
axes[0].legend(frameon=False)
axes[0].grid(True, axis="y", linestyle=":", alpha=0.4)

# R2
piv_r2 = metr.pivot(index="combi", columns="modelo", values="R2")
piv_r2 = piv_r2[["ARIMA", "Prophet", "RandomForest"]]
piv_r2.plot(kind="bar", ax=axes[1],
            color=["#c62828", "#1565c0", "#2e7d32"], edgecolor="black")
axes[1].set_title("R2 por modelo y producto", fontweight="bold")
axes[1].set_ylabel("R2")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=0)
axes[1].legend(frameon=False)
axes[1].grid(True, axis="y", linestyle=":", alpha=0.4)
axes[1].axhline(0, color="black", linewidth=0.7)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "05_metricas_comparadas.png"))
plt.close()

# -----------------------------------------------------------------------------
# Figura 6: dashboard mock (mockup como captura representativa)
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
fig.suptitle("Cuadro de mando SuperFresh - Vista general", fontsize=14, fontweight="bold")

# Panel 1: KPIs grandes
axes[0, 0].axis("off")
kpis = [
    ("Unidades vendidas", f"{df['unidades'].sum():,}"),
    ("Ingresos totales",  f"{df['ingresos'].sum():,.0f} EUR"),
    ("Tiendas",           f"{df['id_tienda'].nunique()}"),
    ("Productos",         f"{df['id_producto'].nunique()}"),
]
for i, (nombre, valor) in enumerate(kpis):
    y = 0.8 - i * 0.22
    axes[0, 0].text(0.05, y, nombre, fontsize=11, color="#555")
    axes[0, 0].text(0.05, y - 0.08, valor, fontsize=16, fontweight="bold", color="#1f4e79")

# Panel 2: evolucion por categoria
df_cat = df.merge(pd.read_csv(os.path.join(BASE, "data", "productos.csv")),
                  on="id_producto")
for cat in df_cat["categoria"].unique()[:4]:
    sub = df_cat[df_cat["categoria"] == cat].groupby("fecha")["unidades"].sum()
    axes[0, 1].plot(sub.index, sub.rolling(30).mean(), label=cat, linewidth=1.2)
axes[0, 1].set_title("Evolucion mensual por categoria")
axes[0, 1].legend(frameon=False, fontsize=8)
axes[0, 1].grid(True, linestyle=":", alpha=0.4)

# Panel 3: top productos
top = (df_cat.groupby("nombre")["ingresos"].sum()
       .sort_values(ascending=True).tail(8))
axes[1, 0].barh(top.index, top.values, color="#1f4e79")
axes[1, 0].set_title("Top productos por ingresos")
axes[1, 0].grid(True, axis="x", linestyle=":", alpha=0.4)

# Panel 4: heatmap ventas por mes y tienda
pivot = (df.assign(mes_nombre=df["fecha"].dt.month)
         .groupby(["id_tienda", "mes_nombre"])["unidades"].sum()
         .unstack())
im = axes[1, 1].imshow(pivot, cmap="Blues", aspect="auto")
axes[1, 1].set_xticks(range(12))
axes[1, 1].set_xticklabels(["E", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
axes[1, 1].set_yticks(range(len(pivot.index)))
axes[1, 1].set_yticklabels(pivot.index)
axes[1, 1].set_title("Heatmap ventas por tienda y mes")
plt.colorbar(im, ax=axes[1, 1], fraction=0.04)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "06_dashboard.png"))
plt.close()

print("Figuras generadas en:", OUT)
for f in sorted(os.listdir(OUT)):
    print("  -", f)
