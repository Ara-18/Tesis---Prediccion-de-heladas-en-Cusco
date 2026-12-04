"""Genera las figuras de la tesis en resultados/figuras/ (PNG, 200 dpi).

  03-07  exploración (distribuciones, estacionalidad, correlaciones, autocorrelación, altitud)
  09     comparación de modelos (MCC, recall, precisión)
  10     importancia de variables (XGBoost / Random Forest) y coeficientes de la regresión logística
  11     curvas precisión-recall en prueba
  12     F1 por estación y modelo
  13     curvas de entrenamiento de la LSTM
Las figuras 01, 02 y 08 las produce 01_limpieza.py.

Uso: python scripts/figuras_tesis.py [--solo eda|resultados]
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import precision_recall_curve
from comun_experimentos import FIG, RESULTADOS, ORDEN_MODELOS, cargar_limpio

sns.set_theme(style="whitegrid", context="notebook")
AZUL, OCRE, ROJO = "#3F6FA8", "#B8902A", "#B5532F"
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
DPI = 200


def guardar(nombre):
    plt.savefig(FIG / nombre, dpi=DPI, bbox_inches="tight"); plt.close()
    print("  ->", nombre)


def figuras_eda():
    limpio = cargar_limpio()
    # 03 distribuciones
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    sns.histplot(limpio["tmin"].dropna(), bins=40, ax=ax[0], color=AZUL); ax[0].axvline(0, color="red", ls="--"); ax[0].set_title("Temperatura mínima (°C)")
    sns.histplot(limpio["tmax"].dropna(), bins=40, ax=ax[1], color=OCRE); ax[1].set_title("Temperatura máxima (°C)")
    sns.histplot(limpio.loc[limpio["prec"] > 0, "prec"], bins=40, ax=ax[2], color=ROJO); ax[2].set_yscale("log")
    ax[2].set_title("Precipitación en días con lluvia (mm, eje log)")
    for a in ax: a.set_ylabel("Frecuencia")
    guardar("03_distribuciones.png")
    # 04 estacionalidad
    mensual = limpio.groupby(["estacion", "mes"]).agg(tmin=("tmin", "mean"), helada=("helada", "mean")).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    sns.lineplot(data=mensual, x="mes", y="tmin", hue="estacion", marker="o", ax=ax[0])
    ax[0].axhline(0, color="red", ls="--", lw=1); ax[0].set_xticks(range(1, 13)); ax[0].set_xticklabels(MESES)
    ax[0].set_ylabel("Tmin media (°C)"); ax[0].set_xlabel(""); ax[0].set_title("Temperatura mínima media por mes"); ax[0].legend(fontsize=8)
    pv = mensual.pivot(index="estacion", columns="mes", values="helada") * 100
    sns.heatmap(pv, annot=True, fmt=".0f", cmap="Blues", cbar_kws={"label": "% de días con helada"}, ax=ax[1])
    ax[1].set_xticklabels(MESES); ax[1].set_title("% de días con helada por estación y mes"); ax[1].set_xlabel(""); ax[1].set_ylabel("")
    guardar("04_estacionalidad.png")
    # 05 correlaciones
    et = {"prec": "Precipitación", "tmax": "Tmax", "tmin": "Tmin", "rango_termico": "Rango térmico", "helada": "Helada (día t)",
          "helada_24h": "Helada t+1 (24 h)", "helada_48h": "Helada t+2 (48 h)", "tmin_dia_anterior": "Tmin día anterior"}
    X = limpio[list(et)].rename(columns=et)
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.5))
    for a, met in zip(ax, ("pearson", "spearman")):
        sns.heatmap(X.corr(method=met), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0, square=True,
                    linewidths=.5, cbar_kws={"shrink": .75}, ax=a)
        a.set_title(f"Correlación de {met.capitalize()}")
    plt.tight_layout(); guardar("05_correlaciones_pearson_spearman.png")
    # 06 autocorrelación
    g = limpio.groupby("codigo"); lags = range(1, 31)
    plt.figure(figsize=(8, 3.8))
    for col, nom, c in (("tmin", "Tmin", AZUL), ("helada", "Helada", ROJO), ("prec", "Precipitación", OCRE)):
        plt.plot(lags, [limpio[col].corr(g[col].shift(k)) for k in lags], marker="o", ms=3, label=nom, color=c)
    plt.xlabel("Rezago (días)"); plt.ylabel("Correlación"); plt.legend(); plt.title("Autocorrelación diaria")
    guardar("06_autocorrelacion.png")
    # 07 altitud
    est = limpio.groupby("estacion").agg(altitud=("altitud_ref_msnm", "first"), pct=("helada", lambda s: s.mean() * 100)).reset_index()
    rho, p = stats.spearmanr(est["altitud"], est["pct"])
    plt.figure(figsize=(7, 4.2)); sns.scatterplot(data=est, x="altitud", y="pct", s=80, color=AZUL)
    for _, r in est.iterrows():
        plt.annotate(r["estacion"], (r["altitud"], r["pct"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    plt.xlabel("Altitud referencial (m s. n. m.)"); plt.ylabel("% de días con helada")
    plt.title(f"Altitud y frecuencia de heladas por estación (rho={rho:.2f}, p={p:.2f})")
    guardar("07_altitud_heladas.png")


def figuras_resultados():
    met = pd.read_csv(RESULTADOS / "05_metricas_prueba.csv")
    preds = pd.concat([pd.read_csv(f, dtype={"codigo": str}) for f in (RESULTADOS / "pred_clasicos.csv", RESULTADOS / "pred_lstm.csv") if f.exists()])
    orden = [m for m in ORDEN_MODELOS if m in met["modelo"].values]
    # 09 comparación
    largo = met.melt(id_vars=["horizonte", "modelo"], value_vars=["mcc", "recall", "precision"], var_name="metrica", value_name="valor")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
    for a, m, t in zip(ax, ["mcc", "recall", "precision"], ["MCC", "Recall", "Precisión"]):
        sns.barplot(data=largo[largo.metrica == m], x="modelo", y="valor", hue="horizonte", order=orden, palette=[AZUL, ROJO], ax=a)
        a.set_title(t); a.set_xlabel(""); a.set_ylabel(""); a.tick_params(axis="x", rotation=25); a.set_ylim(0, 1.2)
        a.legend(loc="upper center", ncol=2, title=None)
    ax[0].set_ylabel("Valor en el conjunto de prueba")
    plt.tight_layout(); guardar("09_comparacion_modelos.png")
    # 10 importancias
    f = RESULTADOS / "03_importancias.csv"
    if f.exists():
        imp = pd.read_csv(f)
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
        for a, mod, tit in zip(ax, ["XGBoost", "Random Forest", "Regresión logística"],
                               ["XGBoost (24 h)", "Random Forest (24 h)", "Reg. logística (24 h): coeficientes"]):
            s = imp[(imp.modelo == mod) & (imp.horizonte == "24 h")].set_index("variable")["importancia"]
            s = s.reindex(s.abs().sort_values().tail(10).index)
            s.plot.barh(ax=a, color=AZUL); a.set_title(tit); a.set_ylabel("")
        plt.tight_layout(); guardar("10_importancia_variables.png")
    # 11 curvas PR
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for a, hz in zip(ax, ["24 h", "48 h"]):
        for mod in orden:
            d = preds[(preds.horizonte == hz) & (preds.modelo == mod)]
            if d.empty: continue
            if mod == "Persistencia":
                a.scatter(met.query("modelo=='Persistencia' and horizonte==@hz")["recall"], met.query("modelo=='Persistencia' and horizonte==@hz")["precision"],
                          marker="*", s=140, color="black", label="Persistencia", zorder=5)
            else:
                pr, rc, _ = precision_recall_curve(d["y"], d["prob"]); a.plot(rc, pr, label=mod)
        a.set_title(f"Curva precisión-recall, {hz}"); a.set_xlabel("Recall"); a.legend(fontsize=8)
    ax[0].set_ylabel("Precisión")
    plt.tight_layout(); guardar("11_curvas_precision_recall.png")
    # 12 F1 por estación
    pe = pd.read_csv(RESULTADOS / "05_por_estacion.csv")
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True)
    for a, hz in zip(ax, ["24 h", "48 h"]):
        pv = pe[pe.horizonte == hz].pivot(index="estacion", columns="modelo", values="f1")[[m for m in orden if m in pe.modelo.values]]
        sns.heatmap(pv, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=a, cbar=hz == "48 h")
        a.set_title(f"F1 por estación, {hz} (prueba)"); a.set_xlabel(""); a.set_ylabel("")
    plt.tight_layout(); guardar("12_f1_por_estacion.png")
    # 13 curvas LSTM
    h = {hz: RESULTADOS / f"04_historial_lstm_{hz.replace(' ', '')}.csv" for hz in ["24 h", "48 h"]}
    if all(p.exists() for p in h.values()):
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
        for a, (hz, p) in zip(ax, h.items()):
            d = pd.read_csv(p); a.plot(d["epoca"], d["perdida_train"], label="Pérdida entrenamiento", color=AZUL)
            a.plot(d["epoca"], d["perdida_valid"], label="Pérdida validación", color=ROJO)
            a2 = a.twinx(); a2.plot(d["epoca"], d["auc_pr_valid"], color=OCRE, ls="--", label="AUC-PR validación"); a2.grid(False)
            a.set_title(f"LSTM {hz}"); a.set_xlabel("Época"); a.legend(loc="upper right", fontsize=8); a2.legend(loc="center right", fontsize=8)
        plt.tight_layout(); guardar("13_curvas_entrenamiento_lstm.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--solo", choices=["eda", "resultados"])
    a = ap.parse_args()
    if a.solo != "resultados": figuras_eda()
    if a.solo != "eda": figuras_resultados()
