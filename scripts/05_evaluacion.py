"""05 - Evaluación final: tabla comparativa, bootstrap por bloques frente a la persistencia,
desempeño por estación y comparación 24 h vs 48 h (hipótesis general e H2 y H3 del plan).

Entrada : resultados/pred_clasicos.csv y resultados/pred_lstm.csv (si existe)
Salida  : resultados/05_metricas_prueba.csv, 05_bootstrap_vs_persistencia.csv,
          05_por_estacion.csv, 05_hipotesis.csv
Uso     : python scripts/05_evaluacion.py [--remuestras 2000]
"""
import argparse
import numpy as np
import pandas as pd
from comun_experimentos import RESULTADOS, ORDEN_MODELOS, SEED, tabla_metricas, metricas


def cargar_predicciones():
    partes = [pd.read_csv(RESULTADOS / "pred_clasicos.csv", parse_dates=["fecha"], dtype={"codigo": str})]
    f = RESULTADOS / "pred_lstm.csv"
    if f.exists():
        partes.append(pd.read_csv(f, parse_dates=["fecha"], dtype={"codigo": str}))
    else:
        print("AVISO: no hay pred_lstm.csv; se evalúan solo los modelos clásicos.")
    return pd.concat(partes, ignore_index=True)


def cuentas_por_bloque(y, p, bloque, nb):
    y, p = np.asarray(y), np.asarray(p)
    comp = [(y == 1) & (p == 1), (y == 0) & (p == 1), (y == 0) & (p == 0), (y == 1) & (p == 0)]   # tp fp tn fn
    return np.column_stack([np.bincount(bloque, weights=c.astype(float), minlength=nb) for c in comp])


def mcc_c(c):
    tp, fp, tn, fn = c.sum(0)
    d = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / d if d > 0 else 0.0


def f1_c(c):
    tp, fp, tn, fn = c.sum(0)
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0


def main(remuestras=2000):
    preds = cargar_predicciones()
    met = tabla_metricas(preds)
    met.to_csv(RESULTADOS / "05_metricas_prueba.csv", index=False)
    print(met.round(3).to_string(index=False))

    # ---------- bootstrap por bloques (estación-mes): los días seguidos no son independientes
    rng = np.random.default_rng(SEED)
    filas = []
    for hz, d_hz in preds.groupby("horizonte"):
        base = d_hz[d_hz["modelo"] == "Persistencia"].sort_values(["codigo", "fecha"]).reset_index(drop=True)
        bloque = (base["codigo"] + "_" + base["anio"].astype(str) + "_" + base["mes"].astype(str)) \
            .astype("category").cat.codes.to_numpy()
        nb = bloque.max() + 1
        c_base = cuentas_por_bloque(base["y"], base["pred"], bloque, nb)
        for mod in [m for m in ORDEN_MODELOS if m != "Persistencia"]:
            d = d_hz[d_hz["modelo"] == mod].sort_values(["codigo", "fecha"]).reset_index(drop=True)
            if d.empty:
                continue
            assert (d["fecha"].values == base["fecha"].values).all() and (d["codigo"].values == base["codigo"].values).all(), \
                "las filas de prueba no coinciden entre modelos"
            c = cuentas_por_bloque(d["y"], d["pred"], bloque, nb)
            dif_mcc, dif_f1 = [], []
            for _ in range(remuestras):
                idx = rng.integers(0, nb, nb)
                dif_mcc.append(mcc_c(c[idx]) - mcc_c(c_base[idx]))
                dif_f1.append(f1_c(c[idx]) - f1_c(c_base[idx]))
            for nombre, dif, v_mod, v_base in (("MCC", dif_mcc, mcc_c(c), mcc_c(c_base)),
                                               ("F1", dif_f1, f1_c(c), f1_c(c_base))):
                lo, hi = np.percentile(dif, [2.5, 97.5])
                filas.append({"horizonte": hz, "modelo": mod, "metrica": nombre, "valor_modelo": v_mod,
                              "valor_persistencia": v_base, "diferencia": v_mod - v_base,
                              "IC95_inf": lo, "IC95_sup": hi, "excluye_0": bool(lo > 0 or hi < 0)})
    boot = pd.DataFrame(filas)
    boot.to_csv(RESULTADOS / "05_bootstrap_vs_persistencia.csv", index=False)
    print("\nDiferencia frente a la persistencia (bootstrap por bloques):")
    print(boot.round(3).to_string(index=False))

    # ---------- por estación
    filas = []
    for (hz, mod, est), d in preds.groupby(["horizonte", "modelo", "estacion"]):
        if d["y"].sum() == 0:
            continue
        m = metricas(d["y"], d["pred"], d["prob"] if mod != "Persistencia" else None)
        filas.append({"horizonte": hz, "modelo": mod, "estacion": est, "heladas_prueba": int(d["y"].sum()),
                      "dias_prueba": len(d), **m})
    pd.DataFrame(filas).to_csv(RESULTADOS / "05_por_estacion.csv", index=False)

    # ---------- hipótesis (formulación del plan de tesis, secciones 3.4)
    p = met.pivot(index="modelo", columns="horizonte", values=["mcc", "f1"])
    h = []
    for mod in [m for m in ORDEN_MODELOS if m != "Persistencia" and m in met["modelo"].astype(str).values]:
        gana = {hz: bool(met.query("modelo==@mod and horizonte==@hz")["mcc"].iloc[0] > met.query("modelo=='Persistencia' and horizonte==@hz")["mcc"].iloc[0] and
                         met.query("modelo==@mod and horizonte==@hz")["f1"].iloc[0] > met.query("modelo=='Persistencia' and horizonte==@hz")["f1"].iloc[0])
                for hz in ("24 h", "48 h")}
        sig = boot[(boot.modelo == mod) & boot.excluye_0 & (boot["diferencia"] > 0)].groupby("horizonte")["metrica"].apply(list).to_dict()
        h.append({"modelo": mod,
                  "H_general: supera MCC y F1 a 24 h (cifras)": gana["24 h"],
                  "H_general: supera MCC y F1 a 48 h (cifras)": gana["48 h"],
                  "H_general: diferencia con IC que excluye 0": str(sig) if sig else "ninguna",
                  "H2: MCC > 0 a 24 h": bool(p.loc[mod, ("mcc", "24 h")] > 0),
                  "H2: MCC > 0 a 48 h": bool(p.loc[mod, ("mcc", "48 h")] > 0),
                  "H3: MCC 48 h < MCC 24 h": bool(p.loc[mod, ("mcc", "48 h")] < p.loc[mod, ("mcc", "24 h")]),
                  "H3: F1 48 h < F1 24 h": bool(p.loc[mod, ("f1", "48 h")] < p.loc[mod, ("f1", "24 h")])})
    pd.DataFrame(h).to_csv(RESULTADOS / "05_hipotesis.csv", index=False)
    print("\nHipótesis:"); print(pd.DataFrame(h).T.to_string(header=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--remuestras", type=int, default=2000)
    main(ap.parse_args().remuestras)
