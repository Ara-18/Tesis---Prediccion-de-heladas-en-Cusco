"""03 - Persistencia, Regresión Logística, Random Forest y XGBoost (24 h y 48 h).

Los hiperparámetros se eligen en la validación cronológica (mayor AUC-PR) y el umbral de
decisión se elige en validación (mayor F1). La prueba (2011-2012) solo se usa al final.

Salida : resultados/pred_clasicos.csv, 03_metricas_clasicos.csv, 03_importancias.csv,
         mejores_hiperparametros.json
Uso    : python scripts/03_modelos_clasicos.py [--sin-grilla]
"""
import argparse, itertools, time
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier
from comun_experimentos import (RESULTADOS, FEATS, HORIZONTES, SEED, cargar_limpio, construir_features,
                                particion, mejor_umbral, tabla_pred, tabla_metricas, guardar_json, fijar_semilla)

GRILLAS = {
    "Regresión logística": {"C": [0.01, 0.1, 1, 10]},
    "Random Forest": {"min_samples_leaf": [3, 5, 10], "max_depth": [None, 12]},
    "XGBoost": {"max_depth": [3, 4, 6], "learning_rate": [0.03, 0.05, 0.1]},
}
# valores por defecto (los mismos del cuaderno original) cuando se usa --sin-grilla
DEFECTO = {"Regresión logística": {"C": 1}, "Random Forest": {"min_samples_leaf": 5, "max_depth": None},
           "XGBoost": {"max_depth": 4, "learning_rate": 0.05}}


def crear(nombre, p, y_train):
    peso = (y_train == 0).sum() / (y_train == 1).sum()           # el desbalance se trata solo en entrenamiento
    if nombre == "Regresión logística":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], class_weight="balanced", max_iter=2000))
    if nombre == "Random Forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=p["min_samples_leaf"], max_depth=p["max_depth"],
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
    return XGBClassifier(n_estimators=300, max_depth=p["max_depth"], learning_rate=p["learning_rate"], subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=peso, eval_metric="aucpr", tree_method="hist",
                         random_state=SEED, n_jobs=-1)


def main(usar_grilla=True):
    fijar_semilla()
    df = construir_features(cargar_limpio())
    _, train, valid, test = particion(df)
    preds, mejores, importancias = [], {}, []

    for hz, col in HORIZONTES.items():
        y_tr, y_va = train[col].astype(int), valid[col].astype(int)

        # referencia: persistencia ("habrá helada porque hoy hubo")
        pers = test["helada"].astype(int).to_numpy()
        preds.append(tabla_pred(test, hz, "Persistencia", pers.astype(float), pers, np.nan))

        for nombre, grilla in GRILLAS.items():
            t0 = time.time()
            combos = [dict(zip(grilla, v)) for v in itertools.product(*grilla.values())] if usar_grilla else [DEFECTO[nombre]]
            mejor = None
            for p in combos:
                m = crear(nombre, p, y_tr).fit(train[FEATS], y_tr)
                score = average_precision_score(y_va, m.predict_proba(valid[FEATS])[:, 1])
                if mejor is None or score > mejor[0]:
                    mejor = (score, p, m)
            score, p, modelo = mejor
            umbral = mejor_umbral(y_va, modelo.predict_proba(valid[FEATS])[:, 1])
            prob = modelo.predict_proba(test[FEATS])[:, 1]
            preds.append(tabla_pred(test, hz, nombre, prob, prob >= umbral, umbral))
            mejores[f"{nombre} | {hz}"] = {**{k: (None if v is None else v) for k, v in p.items()},
                                           "auc_pr_validacion": round(float(score), 4), "umbral": umbral}
            print(f"[{hz}] {nombre:<20} {p}  AUC-PR valid={score:.3f}  umbral={umbral:.2f}  ({time.time()-t0:.0f}s)")

            if nombre == "XGBoost":
                importancias.append(pd.DataFrame({"horizonte": hz, "modelo": nombre, "variable": FEATS,
                                                  "importancia": modelo.feature_importances_}))
            elif nombre == "Random Forest":
                importancias.append(pd.DataFrame({"horizonte": hz, "modelo": nombre, "variable": FEATS,
                                                  "importancia": modelo.feature_importances_}))
            else:   # coeficientes estandarizados: indican el sentido del efecto
                importancias.append(pd.DataFrame({"horizonte": hz, "modelo": nombre, "variable": FEATS,
                                                  "importancia": modelo[-1].coef_[0]}))

    preds = pd.concat(preds, ignore_index=True)
    preds.to_csv(RESULTADOS / "pred_clasicos.csv", index=False)
    pd.concat(importancias).to_csv(RESULTADOS / "03_importancias.csv", index=False)
    guardar_json(RESULTADOS / "mejores_hiperparametros.json", mejores)
    met = tabla_metricas(preds)
    met.to_csv(RESULTADOS / "03_metricas_clasicos.csv", index=False)
    print("\n", met.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-grilla", action="store_true", help="usa los hiperparámetros por defecto (más rápido)")
    main(usar_grilla=not ap.parse_args().sin_grilla)
