"""Datos del proyecto: índice de imágenes, etiquetas, partición y caché en .npy."""

import hashlib
import re
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

RAIZ = Path(__file__).resolve().parent.parent
RAW = RAIZ / "data" / "raw"
PROCESSED = RAIZ / "data" / "processed"
SPLITS = RAIZ / "data" / "splits"
EXTENSIONES = {".jpg", ".jpeg", ".png"}
SEMILLA = 42


# ======================= ÍNDICE DE IMÁGENES =======================

def listar_imagenes(raiz=RAW):
    """Todas las imágenes bajo `raiz`, estén donde estén (recursivo)."""
    return sorted(p for p in Path(raiz).rglob("*") if p.suffix.lower() in EXTENSIONES)


def construir_indice(raiz=RAW):
    """Tabla con la ruta RELATIVA a raw/ y el nombre de su carpeta."""
    rutas = listar_imagenes(raiz)
    return pd.DataFrame({
        "ruta": [str(p.relative_to(raiz)) for p in rutas],
        "carpeta": [p.parent.name for p in rutas],
    })


# ======================= LECTURA Y ETIQUETAS =======================

def leer_rgb(ruta):
    """Lee una imagen en RGB. Funciona con rutas con tildes, º, ñ, etc. en Windows."""
    datos = np.fromfile(str(ruta), dtype=np.uint8)  # lanza FileNotFoundError si no existe
    img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"El fichero no es una imagen válida: {ruta}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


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


# ======================= PARTICIÓN DE DATOS =======================

def hash_fichero(ruta):
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def anadir_hash(indice):
    indice = indice.copy()
    indice["hash"] = [hash_fichero(RAW / r) for r in tqdm(indice["ruta"], desc="hash")]
    return indice


def particionar(indice, prop_val=0.15, prop_test=0.15, semilla=SEMILLA):
    """Train/val/test estratificado por especie+etiqueta y con semilla fija."""
    estrato = indice["especie"] + "_" + indice["etiqueta"].astype(str)
    train_val, test = train_test_split(
        indice, test_size=prop_test, stratify=estrato, random_state=semilla)
    train, val = train_test_split(
        train_val, test_size=prop_val / (1 - prop_test),
        stratify=estrato.loc[train_val.index], random_state=semilla)
    return train, val, test


def guardar_particion(train, val, test):
    SPLITS.mkdir(parents=True, exist_ok=True)
    for nombre, df in [("train", train), ("val", val), ("test", test)]:
        df[["ruta", "etiqueta", "especie", "hash"]].to_csv(SPLITS / f"{nombre}.csv", index=False)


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


# ======================= PREPROCESADO CON CACHÉ =======================
# Se reduce cada imagen una sola vez y se guarda el resultado en .npy.

def preprocesar(ruta, tams=(64, 128), recortar=False):
    """Una sola lectura -> un array (tam, tam, 3) uint8 por cada tamaño pedido."""
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    # Decodifica el JPG ya reducido a 1/4 (6000x4000 -> 1500x1000): mucho más rápido.
    img = cv2.imdecode(datos, cv2.IMREAD_REDUCED_COLOR_4)
    if img is None:
        raise ValueError(f"El fichero no es una imagen válida: {ruta}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if recortar:
        h, w = img.shape[:2]
        lado = min(h, w)
        y0, x0 = (h - lado) // 2, (w - lado) // 2
        img = img[y0:y0 + lado, x0:x0 + lado]
    return {t: cv2.resize(img, (t, t), interpolation=cv2.INTER_AREA) for t in tams}


def generar_cache(tams=(64, 128), recortar=False, conjuntos=("train", "val", "test")):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for nombre in conjuntos:
        df = cargar_particion(nombre)
        salidas = {t: [] for t in tams}
        for r in tqdm(df["ruta"], desc=nombre):
            for t, im in preprocesar(RAW / r, tams, recortar).items():
                salidas[t].append(im)
        for t in tams:
            np.save(PROCESSED / f"X_{nombre}_{t}.npy", np.stack(salidas[t]))  # uint8
        np.save(PROCESSED / f"y_{nombre}.npy", df["etiqueta"].to_numpy())


# ======================= CARGA PARA LOS MODELOS =======================

def cargar_conjunto(nombre, tam):
    """X en float32 [0, 1] con forma (N, tam, tam, 3); y en int con forma (N,)."""
    X = np.load(PROCESSED / f"X_{nombre}_{tam}.npy")
    y = np.load(PROCESSED / f"y_{nombre}.npy")
    return X.astype(np.float32) / 255.0, y
