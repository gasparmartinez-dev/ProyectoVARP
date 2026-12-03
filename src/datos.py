# Cargar

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
RAW = RAIZ / "data" / "raw"
PROCESSED = RAIZ / "data" / "processed"
SPLITS = RAIZ / "data" / "splits"
EXTENSIONES = {".jpg", ".jpeg", ".png"}
SEMILLA = 42


def listar_imagenes(raiz=RAW):
    # Todas las imágenes bajo `raiz`, busque donde busque (recursivo).
    return sorted(p for p in Path(raiz).rglob("*") if p.suffix.lower() in EXTENSIONES)


def construir_indice(raiz=RAW):
    # Tabla con la ruta RELATIVA a raw/ y el nombre de su carpeta.
    rutas = listar_imagenes(raiz)
    return pd.DataFrame({
        "ruta": [str(p.relative_to(raiz)) for p in rutas],
        "carpeta": [p.parent.name for p in rutas],
    })
# Preprocesar
# Caché
# Partición de datos