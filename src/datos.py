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


# Leerlas y etiquetar según su nombre
import cv2


def leer_rgb(ruta):
    """Lee una imagen en RGB y falla con un mensaje claro si no se puede leer."""
    img = cv2.imread(str(ruta))
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {ruta}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def etiqueta_desde_carpeta(nombre):
    """0 = sana, 1 = infectada. AJUSTAR tras ver las carpetas reales."""
    return 0 if "healthy" in nombre.lower() else 1


def anadir_etiquetas(indice):
    indice = indice.copy()
    indice["etiqueta"] = indice["carpeta"].map(etiqueta_desde_carpeta)
    return indice
# Preprocesar
# Caché
# Partición de datos