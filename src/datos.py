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


import re


def etiqueta_desde_carpeta(nombre):
    """0 = sana (healthy), 1 = infectada (diseased)."""
    n = nombre.lower()
    if "diseased" in n:
        return 1
    if "healthy" in n:
        return 0
    raise ValueError(f"Carpeta sin 'healthy' ni 'diseased': {nombre}")


def especie_desde_carpeta(nombre):
    """'Mango diseased (P0b)' -> 'Mango'."""
    return re.split(r"\s+(?:diseased|healthy)", nombre, flags=re.I)[0].strip()


def anadir_etiquetas(indice):
    indice = indice.copy()
    indice["etiqueta"] = indice["carpeta"].map(etiqueta_desde_carpeta)
    indice["especie"] = indice["carpeta"].map(especie_desde_carpeta)
    return indice
# Preprocesar
# Caché



# Partición de datos

import hashlib
from itertools import combinations
from sklearn.model_selection import train_test_split


def hash_fichero(ruta):
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def anadir_hash(indice):
    indice = indice.copy()
    indice["hash"] = [hash_fichero(RAW / r) for r in indice["ruta"]]
    return indice


def particionar(indice, prop_val=0.15, prop_test=0.15, semilla=SEMILLA):
    """Train/val/test estratificado por etiqueta y con semilla fija."""
    train_val, test = train_test_split(
        indice, test_size=prop_test, stratify=indice["etiqueta"], random_state=semilla)
    train, val = train_test_split(
        train_val, test_size=prop_val / (1 - prop_test),
        stratify=train_val["etiqueta"], random_state=semilla)
    return train, val, test


def guardar_particion(train, val, test):
    SPLITS.mkdir(parents=True, exist_ok=True)
    for nombre, df in [("train", train), ("val", val), ("test", test)]:
        df[["ruta", "etiqueta", "hash"]].to_csv(SPLITS / f"{nombre}.csv", index=False)


def cargar_particion(nombre):
    return pd.read_csv(SPLITS / f"{nombre}.csv")


def comprobar_particion():
    """Falla si alguna imagen (por ruta o por contenido) está en dos conjuntos."""
    conjuntos = {n: cargar_particion(n) for n in ("train", "val", "test")}
    for a, b in combinations(conjuntos, 2):
        assert not set(conjuntos[a]["ruta"]) & set(conjuntos[b]["ruta"]), f"Rutas repetidas {a}/{b}"
        assert not set(conjuntos[a]["hash"]) & set(conjuntos[b]["hash"]), f"Contenido repetido {a}/{b}"
    for n, df in conjuntos.items():
        print(n, len(df), "imágenes, proporción infectada:", round(df["etiqueta"].mean(), 3))


# ======= PREPROCESADO CON CACHÉ ===================0

# Se reduce la imagen una sola vez y se guarda el resultado en .npy

import numpy as np
from tqdm import tqdm


def preprocesar(ruta, tam, recortar=False):
    """Lee, (opcional) recorta al cuadrado central y reduce a tam x tam."""
    img = leer_rgb(ruta)
    if recortar:
        h, w = img.shape[:2]
        lado = min(h, w)
        y0, x0 = (h - lado) // 2, (w - lado) // 2
        img = img[y0:y0 + lado, x0:x0 + lado]
    return cv2.resize(img, (tam, tam), interpolation=cv2.INTER_AREA)


def generar_cache(tam, recortar=False, conjuntos=("train", "val", "test")):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for nombre in conjuntos:
        df = cargar_particion(nombre)
        X = np.stack([preprocesar(RAW / r, tam, recortar)
                      for r in tqdm(df["ruta"], desc=f"{nombre} {tam}px")])
        np.save(PROCESSED / f"X_{nombre}_{tam}.npy", X)  # uint8, (N, tam, tam, 3)
        np.save(PROCESSED / f"y_{nombre}.npy", df["etiqueta"].to_numpy())



# FUNCIÓN QUE USARÁN TODOS LOS MODELOS PARA CARGAR DATOS
def cargar_conjunto(nombre, tam):
    """X en float32 [0, 1] con forma (N, tam, tam, 3); y en int con forma (N,)."""
    X = np.load(PROCESSED / f"X_{nombre}_{tam}.npy")
    y = np.load(PROCESSED / f"y_{nombre}.npy")
    return X.astype(np.float32) / 255.0, y