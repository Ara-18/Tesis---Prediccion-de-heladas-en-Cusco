"""Construye los tres cuadernos (.ipynb) a partir de los scripts, listos para Colab y VS Code.

  notebooks/01_limpieza_y_EDA.ipynb   -> 01_limpieza.py + figuras de exploración
  notebooks/02_experimentacion.ipynb  -> 02_particion.py, 03_modelos_clasicos.py, 04_lstm.py, 05_evaluacion.py
  notebooks/03_discusion.ipynb        -> tablas y figuras de resultados para redactar la discusión

Los cuadernos no duplican la lógica: llaman a los scripts, así que scripts y cuadernos
siempre dan los mismos números. Los textos de interpretación quedan para que los completes
con TUS resultados.

Uso: python scripts/construir_notebook.py
"""
import nbformat as nbf
from comun_experimentos import RAIZ

NB = RAIZ / "notebooks"
NB.mkdir(exist_ok=True)

SETUP = '''import os, sys
from pathlib import Path
import pandas as pd
from IPython.display import display, Image

EN_COLAB = "google.colab" in sys.modules
if EN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    RAIZ = Path("/content/drive/MyDrive/tesis_heladas")      # <- carpeta del proyecto en tu Drive
else:
    RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.environ["TESIS_RAIZ"] = str(RAIZ)                         # los scripts leen la raíz de aquí
SCRIPTS, RES, FIG = RAIZ / "scripts", RAIZ / "resultados", RAIZ / "resultados" / "figuras"
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
print("Raíz del proyecto:", RAIZ)'''


def md(t): return nbf.v4.new_markdown_cell(t)
def code(t): return nbf.v4.new_code_cell(t)
def correr(script, args=""): return code(f'!{{sys.executable}} "{{SCRIPTS}}/{script}" {args}'.strip())
def tabla(csv): return code(f'display(pd.read_csv(RES / "{csv}").round(3))')
def fig(png): return code(f'display(Image(filename=str(FIG / "{png}")))')


def guardar(nombre, celdas):
    nb = nbf.v4.new_notebook(cells=celdas)
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "colab": {"provenance": []}}
    nbf.write(nb, NB / nombre)
    print("  ->", NB / nombre)


def nb01():
    guardar("01_limpieza_y_EDA.ipynb", [
        md("# 01. Limpieza y exploración (EDA)\n\nObjetivo específico 1. Lee `datos/qc*.txt` (SENAMHI), elimina duplicados, "
           "convierte -99.9 en nulo, verifica coherencia física y construye `dataset_limpio_heladas_cusco.csv` "
           "(siete estaciones ≥ 3 000 m, 2001–2012).\n\n**Colab:** sube la carpeta `tesis_heladas/` a tu Drive "
           "(con `scripts/` y `datos/`) y ejecuta las celdas en orden."),
        code(SETUP),
        md("## 1. Limpieza"),
        correr("01_limpieza.py"),
        tabla("01_nulos_por_estacion.csv"), tabla("01_resumen_filas.csv"),
        fig("01_nulos_tmin.png"), fig("02_boxplot_tmin.png"),
        md("## 2. Exploración"),
        correr("figuras_tesis.py", "--solo eda"),
        fig("03_distribuciones.png"), fig("04_estacionalidad.png"),
        fig("05_correlaciones_pearson_spearman.png"), fig("06_autocorrelacion.png"), fig("07_altitud_heladas.png"),
        md("## 3. Hallazgos\n\n_Completa aquí con tus resultados: estaciones y periodo finales, % de nulos, frecuencia de "
           "heladas por estación (desbalance), estacionalidad y persistencia._"),
    ])


def nb02():
    guardar("02_experimentacion.ipynb", [
        md("# 02. Experimentación: Persistencia, Regresión Logística, Random Forest, XGBoost y LSTM\n\n"
           "Objetivos específicos 2 y 3. Partición cronológica (entrenamiento 2001–2008, validación 2009–2010, prueba 2011–2012); "
           "hiperparámetros y umbral se eligen **solo en validación**; la prueba se usa una vez al final.\n\n"
           "**En Colab:** Entorno de ejecución → Cambiar tipo → GPU (T4) acelera la LSTM, aunque no es obligatorio."),
        code(SETUP + '\n\nSIN_GRILLA = False      # True = hiperparámetros por defecto (más rápido, para probar)\n'
                     'ARGS = "--sin-grilla" if SIN_GRILLA else ""'),
        md("## 1. Variables y partición cronológica"),
        correr("02_particion.py"), tabla("02_particion.csv"),
        md("## 2. Persistencia, Regresión Logística, Random Forest y XGBoost"),
        correr("03_modelos_clasicos.py", "{ARGS}"),
        md("## 3. LSTM"),
        correr("04_lstm.py", "{ARGS}"),
        md("## 4. Evaluación en prueba y comparación con la persistencia"),
        correr("05_evaluacion.py"),
        tabla("05_metricas_prueba.csv"), tabla("05_bootstrap_vs_persistencia.csv"),
        code('import json; print(json.dumps(json.loads((RES / "mejores_hiperparametros.json").read_text()), indent=1, ensure_ascii=False))'),
        md("## 5. Figuras"),
        correr("figuras_tesis.py", "--solo resultados"),
        fig("09_comparacion_modelos.png"), fig("11_curvas_precision_recall.png"), fig("13_curvas_entrenamiento_lstm.png"),
    ])


def nb03():
    guardar("03_discusion.ipynb", [
        md("# 03. Discusión de resultados\n\nLee los resultados ya calculados en `resultados/` (ejecuta antes el cuaderno 02)."),
        code(SETUP),
        md("## Hipótesis del plan de tesis"), tabla("05_hipotesis.csv"),
        md("## ¿Superan los modelos a la persistencia?\n\nDiferencia de MCC y F1 con IC 95 % por bootstrap en bloques (estación-mes)."),
        tabla("05_bootstrap_vs_persistencia.csv"),
        md("## Qué variables usan los modelos"), fig("10_importancia_variables.png"),
        md("## Desempeño por estación"), tabla("05_por_estacion.csv"), fig("12_f1_por_estacion.png"),
        md("## Tipo de error: recall vs. precisión"), fig("09_comparacion_modelos.png"),
        md("## Interpretación\n\n_Escribe aquí tu discusión con las cifras de TU corrida: (1) ¿qué tan exigente es la persistencia?, "
           "(2) ¿algún modelo la supera y el IC excluye el 0?, (3) cambio de tipo de error, (4) caída de 24 h a 48 h (H3), "
           "(5) estaciones con pocas heladas en prueba (cifras inestables), (6) limitaciones._"),
    ])


if __name__ == "__main__":
    nb01(); nb02(); nb03()
