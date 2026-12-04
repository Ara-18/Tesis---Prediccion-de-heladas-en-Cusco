"""Funciones y constantes compartidas por todos los scripts de la tesis.

Tanto en VS Code como en Colab la raíz del proyecto se toma de la variable de
entorno TESIS_RAIZ; si no existe, se usa la carpeta que contiene a scripts/.
"""
import os, json, random
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (recall_score, precision_score, f1_score,
                             average_precision_score, matthews_corrcoef)

# ---------------------------------------------------------------- rutas
RAIZ = Path(os.environ.get("TESIS_RAIZ", Path(__file__).resolve().parents[1]))
DATOS = RAIZ / "datos"
LIMPIO_DIR = RAIZ / "datos_limpios"
RESULTADOS = RAIZ / "resultados"
FIG = RESULTADOS / "figuras"
CSV_LIMPIO = LIMPIO_DIR / "dataset_limpio_heladas_cusco.csv"
for _d in (LIMPIO_DIR, RESULTADOS, FIG):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- estaciones
NOMBRES = {"000607": "Granja Kcayra", "000686": "Paruro", "000687": "Acomayo", "000690": "Ccatcca",
           "000809": "Cay Cay", "000812": "Pomacanchi", "000844": "Pisac", "156306": "Colquepata"}
# Altitudes referenciales: confirmar en la ficha de cada estación (Colquepata coincide con Ccatcca).
ALTITUD_REF = {"000607": 3219, "000686": 3084, "000687": 3160, "000690": 3729,
               "000809": 3150, "000812": 3200, "000844": 2950, "156306": 3729}
EXCLUIR = ["000844"]
INICIO, FIN = "2001-01-01", "2012-12-31"

# ---------------------------------------------------------------- experimento
SEED = 42
HORIZONTES = {"24 h": "helada_24h", "48 h": "helada_48h"}
ORDEN_MODELOS = ["Persistencia", "Regresión logística", "Random Forest", "XGBoost", "LSTM"]
TRAIN_HASTA = 2008                 # entrenamiento 2001-2008
VALID_ANIOS = (2009, 2010)         # validación (umbral e hiperparámetros)
TEST_DESDE = 2011                  # prueba 2011-2012
SEQ_LEN = 7                        # días de historia que ve la LSTM
SEQ_COLS = ["tmin_f", "tmax_f", "prec_f", "doy_sin", "doy_cos"]
FEATS = ["tmin_f", "tmax_f", "prec_f", "rango_f", "tmin_lag1", "tmin_lag2", "tmin_lag3", "delta_tmin",
         "tmin_media3", "tmin_media7", "tmin_min7", "tmax_media3", "prec_suma3", "prec_suma7",
         "doy_sin", "doy_cos"]


def fijar_semilla(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def cargar_limpio():
    if not CSV_LIMPIO.exists():
        raise FileNotFoundError(f"No existe {CSV_LIMPIO}. Ejecuta primero scripts/01_limpieza.py")
    return pd.read_csv(CSV_LIMPIO, parse_dates=["fecha"], dtype={"codigo": str})


# ---------------------------------------------------------------- variables
def construir_features(limpio):
    """Variables rezagadas y de ventana móvil. Solo usan el día t y días anteriores."""
    df = limpio.sort_values(["codigo", "fecha"]).reset_index(drop=True)
    g = df.groupby("codigo")
    for c in ["prec", "tmax", "tmin"]:
        df[c + "_f"] = g[c].transform(lambda s: s.ffill(limit=2))   # relleno causal (solo hacia adelante)
    df["rango_f"] = df["tmax_f"] - df["tmin_f"]
    g = df.groupby("codigo")
    for k in (1, 2, 3):
        df[f"tmin_lag{k}"] = g["tmin_f"].shift(k)
    df["delta_tmin"] = df["tmin_f"] - df["tmin_lag1"]
    df["tmin_media3"] = g["tmin_f"].transform(lambda s: s.rolling(3).mean())
    df["tmin_media7"] = g["tmin_f"].transform(lambda s: s.rolling(7).mean())
    df["tmin_min7"] = g["tmin_f"].transform(lambda s: s.rolling(7).min())
    df["tmax_media3"] = g["tmax_f"].transform(lambda s: s.rolling(3).mean())
    df["prec_suma3"] = g["prec_f"].transform(lambda s: s.rolling(3).sum())
    df["prec_suma7"] = g["prec_f"].transform(lambda s: s.rolling(7).sum())
    dia = df["fecha"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * dia / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * dia / 365.25)
    # ventana completa de SEQ_LEN días (para que la LSTM y los demás modelos usen los mismos días)
    ok = df[SEQ_COLS].notna().all(axis=1).astype(float)
    df["seq_ok"] = ok.groupby(df["codigo"]).transform(lambda s: s.rolling(SEQ_LEN).sum()) == SEQ_LEN
    df["pos"] = np.arange(len(df))          # posición en df, para armar las secuencias
    return df


def particion(df):
    """Partición cronológica. Todos los modelos se evalúan sobre exactamente los mismos días."""
    m = df.dropna(subset=FEATS + ["helada", "helada_24h", "helada_48h"])
    m = m[m["seq_ok"]].copy()
    train = m[m["anio"] <= TRAIN_HASTA].reset_index(drop=True)
    valid = m[m["anio"].between(*VALID_ANIOS)].reset_index(drop=True)
    test = m[m["anio"] >= TEST_DESDE].reset_index(drop=True)
    return m, train, valid, test


def secuencias(df, filas):
    """Devuelve array (n, SEQ_LEN, n_vars) con los SEQ_LEN días que terminan en cada fila de `filas`."""
    arr = df[SEQ_COLS].to_numpy(dtype=np.float32)
    ventanas = np.lib.stride_tricks.sliding_window_view(arr, (SEQ_LEN, arr.shape[1]))[:, 0]
    return ventanas[filas["pos"].to_numpy() - SEQ_LEN + 1]


# ---------------------------------------------------------------- métricas
def metricas(y, pred, prob=None):
    y = np.asarray(y); pred = np.asarray(pred)
    return {"recall": recall_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred),
            "auc_pr": average_precision_score(y, prob) if prob is not None else np.nan,
            "mcc": matthews_corrcoef(y, pred)}


def mejor_umbral(y, prob):
    """Umbral que maximiza F1 en validación."""
    umbrales = np.linspace(0.05, 0.95, 91)
    return float(umbrales[int(np.argmax([f1_score(y, (prob >= u).astype(int)) for u in umbrales]))])


def tabla_pred(test, hz, modelo, prob, pred, umbral):
    col = HORIZONTES[hz]
    return pd.DataFrame({"codigo": test["codigo"], "estacion": test["estacion"], "fecha": test["fecha"],
                         "anio": test["anio"], "mes": test["mes"], "horizonte": hz, "modelo": modelo,
                         "y": test[col].astype(int), "prob": prob, "pred": np.asarray(pred).astype(int),
                         "umbral": umbral})


def tabla_metricas(preds):
    filas = []
    for (hz, mod), d in preds.groupby(["horizonte", "modelo"]):
        prob = d["prob"] if mod != "Persistencia" else None
        filas.append({"horizonte": hz, "modelo": mod, "umbral": d["umbral"].iloc[0],
                      **metricas(d["y"], d["pred"], prob)})
    t = pd.DataFrame(filas)
    t["modelo"] = pd.Categorical(t["modelo"], ORDEN_MODELOS, ordered=True)
    return t.sort_values(["horizonte", "modelo"]).reset_index(drop=True)


def guardar_json(ruta, nuevo):
    datos = json.loads(ruta.read_text()) if ruta.exists() else {}
    datos.update(nuevo)
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False))
