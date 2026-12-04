"""02 - Variables rezagadas, partición cronológica y verificación anti-fuga.

Entrada : datos_limpios/dataset_limpio_heladas_cusco.csv
Salida  : resultados/02_particion.csv, 02_heladas_por_estacion_y_conjunto.csv
Uso     : python scripts/02_particion.py
"""
import pandas as pd
from comun_experimentos import (RESULTADOS, FEATS, SEQ_LEN, cargar_limpio, construir_features, particion)


def main():
    df = construir_features(cargar_limpio())
    modelo_df, train, valid, test = particion(df)

    # --- verificaciones anti-fuga: el orden cronológico se respeta y no se mezclan conjuntos
    assert train["fecha"].max() < valid["fecha"].min() < valid["fecha"].max() < test["fecha"].min()
    assert len(train) + len(valid) + len(test) == len(modelo_df)

    resumen = pd.DataFrame({
        "conjunto": ["Entrenamiento", "Validación", "Prueba"],
        "filas": [len(d) for d in (train, valid, test)],
        "desde": [d["fecha"].min().date() for d in (train, valid, test)],
        "hasta": [d["fecha"].max().date() for d in (train, valid, test)],
        "% heladas 24 h": [round(d["helada_24h"].mean() * 100, 1) for d in (train, valid, test)],
        "% heladas 48 h": [round(d["helada_48h"].mean() * 100, 1) for d in (train, valid, test)]})
    resumen.to_csv(RESULTADOS / "02_particion.csv", index=False)

    por_est = (pd.concat([train.assign(conjunto="Entrenamiento"), valid.assign(conjunto="Validación"),
                          test.assign(conjunto="Prueba")])
               .groupby(["estacion", "conjunto"]).agg(filas=("helada_24h", "size"),
                                                      heladas_24h=("helada_24h", "sum"),
                                                      heladas_48h=("helada_48h", "sum")).astype(int))
    por_est.to_csv(RESULTADOS / "02_heladas_por_estacion_y_conjunto.csv")

    print(f"{len(FEATS)} variables predictoras; ventana LSTM = {SEQ_LEN} días")
    print(f"Filas usadas: {len(modelo_df):,} de {len(df):,}\n")
    print(resumen.to_string(index=False))
    print("\nHeladas por estación en prueba:")
    print(por_est.xs("Prueba", level="conjunto").to_string())


if __name__ == "__main__":
    main()
