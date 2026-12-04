"""04 - Red LSTM (PyTorch) para helada a 24 h y 48 h.

Cada ejemplo es la secuencia de los últimos SEQ_LEN días (tmin, tmax, prec, estacionalidad) que
terminan en el día t; el objetivo es helada en t+1 (24 h) o t+2 (48 h). Se usan exactamente los
mismos días de entrenamiento, validación y prueba que en 03_modelos_clasicos.py.

- El escalador se ajusta solo con entrenamiento.
- Desbalance: pos_weight en la pérdida (solo se usa para entrenar).
- Parada temprana con el AUC-PR de validación; el umbral se elige en validación (mejor F1).

Salida : resultados/pred_lstm.csv, 04_metricas_lstm.csv, 04_historial_lstm_24h.csv / _48h.csv
Uso    : python scripts/04_lstm.py [--sin-grilla] [--epocas 60] [--paciencia 8]
"""
import argparse, copy, itertools, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from comun_experimentos import (RESULTADOS, HORIZONTES, SEQ_LEN, SEQ_COLS, cargar_limpio, construir_features,
                                particion, secuencias, mejor_umbral, tabla_pred, tabla_metricas,
                                guardar_json, fijar_semilla)

DISP = "cuda" if torch.cuda.is_available() else "cpu"
GRILLA = {"hidden": [32, 64], "dropout": [0.1, 0.3]}
DEFECTO = {"hidden": 64, "dropout": 0.1}
LR, BATCH = 1e-3, 256


class LSTMHelada(nn.Module):
    def __init__(self, n_in, hidden, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        salida, _ = self.lstm(x)
        return self.fc(self.drop(salida[:, -1])).squeeze(-1)      # logit de helada


@torch.no_grad()
def predecir(modelo, X, lote=4096):
    modelo.eval()
    return np.concatenate([torch.sigmoid(modelo(X[i:i + lote].to(DISP))).cpu().numpy()
                           for i in range(0, len(X), lote)])


def entrenar(Xtr, ytr, Xva, yva, p, epocas, paciencia):
    fijar_semilla()
    modelo = LSTMHelada(Xtr.shape[2], p["hidden"], p["dropout"]).to(DISP)
    peso = torch.tensor(float((ytr == 0).sum() / (ytr == 1).sum()), device=DISP)
    perdida = nn.BCEWithLogitsLoss(pos_weight=peso)
    opt = torch.optim.Adam(modelo.parameters(), lr=LR)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))),
                    batch_size=BATCH, shuffle=True)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva.astype(np.float32)).to(DISP)
    mejor, estado, sin_mejora, hist = -1.0, None, 0, []
    for ep in range(epocas):
        modelo.train(); total = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(DISP), yb.to(DISP)
            opt.zero_grad()
            l = perdida(modelo(xb), yb); l.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step(); total += l.item() * len(xb)
        prob_va = predecir(modelo, Xva_t)
        with torch.no_grad():
            l_va = perdida(torch.logit(torch.from_numpy(prob_va).clamp(1e-6, 1 - 1e-6)).to(DISP), yva_t).item()
        ap = average_precision_score(yva, prob_va)
        hist.append({"epoca": ep + 1, "perdida_train": total / len(dl.dataset), "perdida_valid": l_va, "auc_pr_valid": ap})
        if ap > mejor:
            mejor, estado, sin_mejora = ap, copy.deepcopy(modelo.state_dict()), 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    modelo.load_state_dict(estado)
    return modelo, mejor, pd.DataFrame(hist)


def main(usar_grilla=True, epocas=60, paciencia=8):
    fijar_semilla()
    df = construir_features(cargar_limpio())
    _, train, valid, test = particion(df)
    print(f"Dispositivo: {DISP} | ventana = {SEQ_LEN} días | variables = {SEQ_COLS}")

    X = {k: secuencias(df, d) for k, d in (("tr", train), ("va", valid), ("te", test))}
    esc = StandardScaler().fit(X["tr"].reshape(-1, X["tr"].shape[2]))          # solo entrenamiento
    for k in X:
        n = X[k].shape[0]
        X[k] = esc.transform(X[k].reshape(-1, X[k].shape[2])).reshape(n, SEQ_LEN, -1).astype(np.float32)

    preds, mejores = [], {}
    combos = [dict(zip(GRILLA, v)) for v in itertools.product(*GRILLA.values())] if usar_grilla else [DEFECTO]
    for hz, col in HORIZONTES.items():
        y_tr, y_va = train[col].astype(int).to_numpy(), valid[col].astype(int).to_numpy()
        mejor = None
        for p in combos:
            t0 = time.time()
            modelo, ap, hist = entrenar(X["tr"], y_tr, X["va"], y_va, p, epocas, paciencia)
            print(f"[{hz}] LSTM {p}  AUC-PR valid={ap:.3f}  épocas={len(hist)}  ({time.time()-t0:.0f}s)")
            if mejor is None or ap > mejor[0]:
                mejor = (ap, p, modelo, hist)
        ap, p, modelo, hist = mejor
        prob_va = predecir(modelo, torch.from_numpy(X["va"]))
        umbral = mejor_umbral(y_va, prob_va)
        prob = predecir(modelo, torch.from_numpy(X["te"]))
        preds.append(tabla_pred(test, hz, "LSTM", prob, prob >= umbral, umbral))
        hist.to_csv(RESULTADOS / f"04_historial_lstm_{hz.replace(' ', '')}.csv", index=False)
        mejores[f"LSTM | {hz}"] = {**p, "auc_pr_validacion": round(float(ap), 4), "umbral": umbral,
                                   "epocas": len(hist), "ventana_dias": SEQ_LEN}

    preds = pd.concat(preds, ignore_index=True)
    preds.to_csv(RESULTADOS / "pred_lstm.csv", index=False)
    guardar_json(RESULTADOS / "mejores_hiperparametros.json", mejores)
    met = tabla_metricas(preds)
    met.to_csv(RESULTADOS / "04_metricas_lstm.csv", index=False)
    print("\n", met.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-grilla", action="store_true")
    ap.add_argument("--epocas", type=int, default=60)
    ap.add_argument("--paciencia", type=int, default=8)
    a = ap.parse_args()
    main(usar_grilla=not a.sin_grilla, epocas=a.epocas, paciencia=a.paciencia)
