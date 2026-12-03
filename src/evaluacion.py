# Métricas, matriz de confusión, fallos

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)

RESULTADOS = Path(__file__).resolve().parent.parent / "resultados"
CSV_VAL = RESULTADOS / "resultados_val.csv"
NOMBRES = ["Sana", "Infectada"]


def metricas(y_true, y_pred):
    """Métricas de la clase positiva (1 = infectada)."""
    return {
        "acierto": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "exhaustividad": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def matriz_confusion(y_true, y_pred, titulo=""):
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=NOMBRES, cmap="Blues", colorbar=False)
    plt.title(titulo)


def registrar(nombre, y_true, y_pred):
    """Guarda las métricas del modelo en resultados_val.csv (sustituye si ya existía)."""
    fila = {"modelo": nombre, **{k: round(v, 4) for k, v in metricas(y_true, y_pred).items()}}
    RESULTADOS.mkdir(exist_ok=True)
    tabla = pd.read_csv(CSV_VAL) if CSV_VAL.exists() else pd.DataFrame()
    if "modelo" in tabla:
        tabla = tabla[tabla["modelo"] != nombre]
    pd.concat([tabla, pd.DataFrame([fila])], ignore_index=True).to_csv(CSV_VAL, index=False)
    return fila


def tabla_resultados():
    return pd.read_csv(CSV_VAL).sort_values("f1", ascending=False).reset_index(drop=True)