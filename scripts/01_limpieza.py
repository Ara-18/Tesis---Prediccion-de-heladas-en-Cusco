"""01 - Limpieza de los registros diarios del SENAMHI y construcción del dataset final.

Entrada : datos/qc*.txt (6 columnas sin encabezado: año, mes, día, prec, tmax, tmin; -99.9 = faltante)
          datos/*_2026*.csv (opcional, archivos recientes con humedad y viento)
Salida  : datos_limpios/dataset_limpio_heladas_cusco.csv
          resultados/01_diagnostico.json, 01_nulos_por_estacion.csv, 01_resumen_filas.csv
          resultados/figuras/01_nulos_tmin.png, 02_boxplot_tmin.png (y 08_* si hay archivos recientes)
Uso     : python scripts/01_limpieza.py
"""
import re, io, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from comun_experimentos import (DATOS, FIG, RESULTADOS, CSV_LIMPIO, NOMBRES, ALTITUD_REF,
                                EXCLUIR, INICIO, FIN)

sns.set_theme(style="whitegrid", context="notebook")


# ------------------------------------------------------------------ 1. carga
def cargar_crudo():
    frames = []
    for ruta in sorted(DATOS.glob("qc*.txt")):
        d = pd.read_csv(ruta, sep=r"\s+", header=None, names=["anio", "mes", "dia", "prec", "tmax", "tmin"])
        d["codigo"] = re.match(r"qc(\d{8})", ruta.name).group(1)[2:]
        d["archivo"] = ruta.name
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"No hay archivos qc*.txt en {DATOS}")
    crudo = pd.concat(frames, ignore_index=True)
    crudo["fecha"] = pd.to_datetime(dict(year=crudo.anio, month=crudo.mes, day=crudo.dia), errors="coerce")
    return crudo


# ------------------------------------------------------------------ 3.2 texto sucio (archivos recientes)
def limpiar_texto(s):
    return re.sub(r"\s+", " ", s.replace("\ufeff", "")).strip()


def leer_reciente(ruta):
    lineas = [limpiar_texto(l) for l in Path(ruta).read_text(encoding="utf-8-sig").splitlines()]
    m = re.match(r"Estaci[oó]n:\s*(.+?)\s*-\s*C[oó]digo:\s*(\S+)\s*-\s*Periodo:\s*(\S+)", lineas[0])
    nombre, codigo, periodo = m.groups()
    cuerpo = [l for l in lineas[1:] if l and not l.startswith(("Fuente", "Leyenda"))]
    df = pd.read_csv(io.StringIO("\n".join(cuerpo)), na_values=["S/D"])
    return nombre.title(), codigo, periodo, df


def figura_recientes(recientes):
    nombres_h = ["fecha", "hora", "temperatura", "precipitacion", "humedad", "dir_viento", "vel_viento"]
    validos = [(k, v) for k, v in recientes.items() if len(v[1].columns) == 7]
    if not validos:
        return
    fig, ax = plt.subplots(1, len(validos), figsize=(5.5 * len(validos), 4.6), squeeze=False)
    for a, (cod, (nombre, df)) in zip(ax[0], validos):
        df = df.copy(); df.columns = nombres_h
        num = df[["temperatura", "precipitacion", "humedad", "vel_viento"]]   # dir_viento es circular
        sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                    square=True, cbar=False, ax=a)
        a.set_title(f"{nombre} ({len(df)} horas, Pearson)")
    plt.tight_layout(); plt.savefig(FIG / "08_humedad_viento_recientes.png", dpi=150, bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------------ main
def main():
    crudo = cargar_crudo()
    diag = {"archivos": int(crudo["archivo"].nunique()), "filas_crudas": len(crudo),
            "fechas_invalidas": int(crudo["fecha"].isna().sum()),
            "duplicados_exactos": int(crudo.drop(columns="archivo").duplicated().sum()),
            "valores_-99.9": {c: int((crudo[c] == -99.9).sum()) for c in ["prec", "tmax", "tmin"]}}

    # duplicados
    datos = crudo.drop(columns="archivo").drop_duplicates().reset_index(drop=True)
    diag["filas_sin_duplicados"] = len(datos)
    diag["conflictos_misma_fecha"] = int(datos.duplicated(["codigo", "fecha"], keep=False).sum())

    # nulos
    datos = datos.replace(-99.9, np.nan)
    datos["estacion"] = datos["codigo"].map(NOMBRES)
    nulos = (datos[["estacion", "prec", "tmax", "tmin"]].set_index("estacion")
             .isna().groupby(level=0).mean() * 100).round(1).sort_values("tmin")
    nulos.to_csv(RESULTADOS / "01_nulos_por_estacion.csv")
    ax = nulos["tmin"].plot.barh(figsize=(7, 3.8), color="#3F6FA8")
    ax.set_xlabel("% de días sin temperatura mínima"); ax.set_ylabel("")
    ax.set_title("Nulos en la temperatura mínima por estación")
    plt.savefig(FIG / "01_nulos_tmin.png", dpi=150, bbox_inches="tight"); plt.close()

    # coherencia física
    reglas = {"prec_negativa": datos["prec"] < 0, "prec_mayor_150": datos["prec"] > 150,
              "tmax_fuera_-5_35": datos["tmax"].notna() & ~datos["tmax"].between(-5, 35),
              "tmin_fuera_-20_25": datos["tmin"].notna() & ~datos["tmin"].between(-20, 25),
              "tmin_mayor_tmax": datos["tmin"] > datos["tmax"]}
    diag["reglas_fisicas_incumplidas"] = {k: int(v.sum()) for k, v in reglas.items()}
    fria = datos.loc[datos["tmin"].idxmin()]
    diag["dia_mas_frio"] = {"estacion": fria["estacion"], "fecha": str(fria["fecha"].date()), "tmin": float(fria["tmin"])}
    diag["atipicos_iqr_pct"] = {}
    for c in ["prec", "tmax", "tmin"]:
        q1, q3 = datos[c].quantile([.25, .75]); iqr = q3 - q1
        n = ((datos[c] < q1 - 1.5 * iqr) | (datos[c] > q3 + 1.5 * iqr)).sum()
        diag["atipicos_iqr_pct"][c] = round(float(n / datos[c].notna().sum() * 100), 1)
    plt.figure(figsize=(8, 4))
    sns.boxplot(data=datos, x="tmin", y="estacion", color="#9DB8D9", fliersize=1.5)
    plt.xlabel("Temperatura mínima (°C)"); plt.ylabel("")
    plt.title("Temperatura mínima por estación (historial completo)")
    plt.savefig(FIG / "02_boxplot_tmin.png", dpi=150, bbox_inches="tight"); plt.close()

    # dataset final: sin Pisac, 2001-2012, calendario completo, variables derivadas
    sel = datos[~datos.codigo.isin(EXCLUIR) & datos.fecha.between(INICIO, FIN)]
    dias = pd.date_range(INICIO, FIN)
    partes = []
    for cod, g in sel.groupby("codigo"):
        g = g.set_index("fecha").reindex(dias)
        g["codigo"] = cod; g["estacion"] = NOMBRES[cod]; g["altitud_ref_msnm"] = ALTITUD_REF[cod]
        g.index.name = "fecha"
        partes.append(g.reset_index())
    f = pd.concat(partes, ignore_index=True)
    f["anio"] = f["fecha"].dt.year; f["mes"] = f["fecha"].dt.month
    f["rango_termico"] = f["tmax"] - f["tmin"]
    f["helada"] = np.where(f["tmin"].isna(), np.nan, (f["tmin"] <= 0).astype(float))
    g = f.groupby("codigo")
    f["helada_24h"] = g["helada"].shift(-1)
    f["helada_48h"] = g["helada"].shift(-2)
    f["tmin_dia_anterior"] = g["tmin"].shift(1)
    cols = ["estacion", "codigo", "altitud_ref_msnm", "fecha", "anio", "mes", "prec", "tmax", "tmin",
            "rango_termico", "helada", "helada_24h", "helada_48h", "tmin_dia_anterior"]
    limpio = f[cols]
    limpio.to_csv(CSV_LIMPIO, index=False)

    pd.DataFrame({"etapa": ["Filas crudas", "Sin duplicados", "Sin Pisac y solo 2001-2012", "Calendario completo"],
                  "filas": [len(crudo), len(datos), len(sel), len(limpio)]}).to_csv(
        RESULTADOS / "01_resumen_filas.csv", index=False)
    diag["filas_dataset_final"] = len(limpio)
    diag["nulos_finales_pct"] = (limpio[["prec", "tmax", "tmin", "rango_termico", "helada"]]
                                 .isna().mean() * 100).round(2).to_dict()

    # archivos recientes (opcional)
    recientes = {}
    for ruta in sorted(DATOS.glob("*_2026*.csv")):
        nombre, codigo, periodo, df = leer_reciente(ruta)
        recientes[codigo] = (nombre, df)
    if recientes:
        figura_recientes(recientes)
    diag["archivos_recientes"] = len(recientes)

    (RESULTADOS / "01_diagnostico.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False))
    print(json.dumps(diag, indent=2, ensure_ascii=False))
    print(f"\nDataset guardado en {CSV_LIMPIO}")


if __name__ == "__main__":
    main()
