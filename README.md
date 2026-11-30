# Proyecto de Visión Artificial y Reconocimiento de Patrones
## Reconocimiento de salud de una planta por la imagen de sus hojas


### Estructura del proyecto
## Estructura del proyecto

```
proyecto-hojas/
├── README.md                 # objetivo, dataset, cómo ejecutar, cita y licencia
├── requirements.txt
├── .gitignore                # data/raw, data/processed
├── data/
│   ├── raw/                  # imágenes originales de Kaggle (no se sube)
│   ├── processed/            # .npy reducidos a 64 y 128 (no se sube)
│   └── splits/               # listas de ficheros train/val/test
├── notebooks/
│   ├── 01_datos.ipynb        # exploración y partición
│   ├── 02_linea_base.ipynb   # línea base tonta, color + kNN
│   ├── 03_mlp.ipynb          # MLP, sobreajuste, tamaño de entrada, umbral
│   └── 04_cnn.ipynb          # CNN (extra)
├── src/
│   ├── datos.py              # cargar, preprocesar, caché, partición
│   ├── caracteristicas.py    # histogramas de color HSV
│   ├── modelos.py            # MLP y CNN
│   ├── entrenamiento.py      # bucle de entrenamiento y curvas
│   └── evaluacion.py         # métricas, matriz de confusión, análisis de fallos
├── resultados/               # figuras y tablas para la memoria
└── memoria/                  # documento final
```

| Carpeta | Contenido |
|---|---|
| `data/` | Dataset y particiones. Solo `splits/` se versiona; `raw/` y `processed/` se generan en local. |
| `notebooks/` | Experimentos en orden: datos, línea base, MLP y CNN. |
| `src/` | Funciones reutilizables que importan los notebooks. |
| `resultados/` | Salidas que se usan en la memoria. |
| `memoria/` | Entrega final. |