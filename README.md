# Predicción de heladas en cultivos altoandinos de Cusco — código de la tesis

Persistencia (referencia), Regresión Logística, Random Forest, XGBoost y LSTM, a 24 h y 48 h.

```
tesis_heladas/
├── datos/                 <- AQUÍ pones tus qc*.txt (y los *_2026*.csv si los usas)   [no se sube a git]
├── datos_limpios/         dataset_limpio_heladas_cusco.csv (lo crea 01_limpieza.py)
├── scripts/
│   ├── comun_experimentos.py   constantes, variables, partición, métricas (lo importan todos)
│   ├── 01_limpieza.py          duplicados, -99.9, reglas físicas, dataset final
│   ├── 02_particion.py         variables rezagadas + partición cronológica + verificación anti-fuga
│   ├── 03_modelos_clasicos.py  persistencia, regresión logística, Random Forest, XGBoost
│   ├── 04_lstm.py              LSTM (PyTorch)
│   ├── 05_evaluacion.py        métricas, bootstrap por bloques vs. persistencia, por estación, hipótesis
│   ├── figuras_tesis.py        figuras 03–13 (PNG, 200 dpi)
│   ├── construir_notebook.py   genera los 3 cuadernos a partir de los scripts
│   └── ejecutar_cuadernos.py   ejecuta los cuadernos y guarda .ipynb + .html
├── notebooks/             01_limpieza_y_EDA, 02_experimentacion, 03_discusion
├── resultados/            CSV, JSON y figuras/ (todo lo genera el código)
└── requirements.txt
```

## En VS Code
```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/01_limpieza.py
python scripts/02_particion.py
python scripts/03_modelos_clasicos.py        # --sin-grilla para una corrida rápida
python scripts/04_lstm.py                    # --sin-grilla / --epocas 60 / --paciencia 8
python scripts/05_evaluacion.py
python scripts/figuras_tesis.py
python scripts/construir_notebook.py         # (re)genera los cuadernos
python scripts/ejecutar_cuadernos.py         # opcional: ejecuta y exporta a HTML
```

## En Colab
1. Sube la carpeta `tesis_heladas/` completa (con `scripts/` y `datos/`) a tu Google Drive (`MyDrive/tesis_heladas`).
2. Abre `notebooks/02_experimentacion.ipynb` (y antes el 01) desde Drive con Colab.
3. Entorno de ejecución → GPU (opcional, acelera la LSTM) → ejecutar todo.
Colab ya trae pandas, scikit-learn, xgboost y torch; no hace falta instalar nada.

## Reglas de diseño (para el capítulo de metodología)
- Partición cronológica: entrenamiento 2001–2008, validación 2009–2010, prueba 2011–2012 (`02_particion.py` comprueba que no se solapan).
- Relleno de nulos solo hacia adelante (≤ 2 días); sin imputar con información futura.
- Escalador (regresión logística y LSTM) ajustado solo con entrenamiento.
- Desbalance: pesos de clase / `scale_pos_weight` / `pos_weight`, solo al entrenar; validación y prueba no se tocan.
- Hiperparámetros: grilla pequeña evaluada con AUC-PR en validación. Umbral: mejor F1 en validación.
- Los cinco modelos se evalúan sobre exactamente los mismos días de prueba.
- Intervalos de confianza: bootstrap por bloques estación-mes (los días consecutivos no son independientes).
