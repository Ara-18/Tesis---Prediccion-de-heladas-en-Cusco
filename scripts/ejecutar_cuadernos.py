"""Ejecuta los cuadernos de notebooks/ y guarda el resultado (.ipynb ejecutado + .html).

Uso: python scripts/ejecutar_cuadernos.py            # todos
     python scripts/ejecutar_cuadernos.py 01 03      # solo los que empiezan con 01 y 03
"""
import sys
import nbformat
from nbconvert import HTMLExporter
from nbconvert.preprocessors import ExecutePreprocessor
from comun_experimentos import RAIZ

NB = RAIZ / "notebooks"


def main(prefijos):
    cuadernos = [p for p in sorted(NB.glob("0*.ipynb")) if not prefijos or p.name[:2] in prefijos]
    for ruta in cuadernos:
        print("Ejecutando", ruta.name, "...")
        nb = nbformat.read(ruta, as_version=4)
        ExecutePreprocessor(timeout=7200, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB)}})
        nbformat.write(nb, ruta)
        cuerpo, _ = HTMLExporter().from_notebook_node(nb)
        ruta.with_suffix(".html").write_text(cuerpo, encoding="utf-8")
        print("  guardado:", ruta.name, "y", ruta.with_suffix(".html").name)


if __name__ == "__main__":
    main(set(sys.argv[1:]))
