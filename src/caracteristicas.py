# Histogramas de color HSV


# CONVERTIR CADA IMAGEN A UN VECTOR CON LA DISTRIBUCIÓN DE SU COLOR HSV

import cv2
import numpy as np


def histograma_hsv(img, bins=(16, 8, 8)):
    #Devuelve H, S y V concatenados, cada uno normalizado.
    hsv = cv2.cvtColor((img * 255).round().astype(np.uint8), cv2.COLOR_RGB2HSV)
    rangos = [180, 256, 256]  # H llega hasta 179, S y V hasta 255
    partes = []
    for canal, (n, rango) in enumerate(zip(bins, rangos)):
        h = cv2.calcHist([hsv], [canal], None, [n], [0, rango]).ravel()
        partes.append(h / h.sum())
    return np.concatenate(partes)


def caracteristicas_conjunto(X, bins=(16, 8, 8)):
    return np.stack([histograma_hsv(img, bins) for img in X])