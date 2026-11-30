# Proyecto de Visión Artificial y Reconocimiento de Patrones
## Reconocimiento de salud de una planta por la imagen de sus hojas


### Estructura del proyecto

proyecto-hojas/
├── README.md                 # objetivo, dataset, cómo ejecutar, cita y licencia
├── requirements.txt
├── .gitignore                # data/raw, data/processed
├── data/
│   ├── raw/                  # imágenes originales de Kaggle (no se sube)
│   ├── processed/            # .npy reducidos a 64 y 128 (no se sube)
│   └── splits/               # listas de ficheros train/val/test (sí se sube)
├── notebooks/
│   ├── 01_datos.ipynb        # exploración y partición
│   ├── 02_linea_base.ipynb   # base tonta, color + kNN
│   ├── 03_mlp.ipynb          # MLP, sobreajuste, tamaño de entrada, umbral
│   └── 04_cnn.ipynb          # extra
├── src/
│   ├── datos.py              # cargar, preprocesar, caché, partición
│   ├── caracteristicas.py    # histogramas de color HSV
│   ├── modelos.py            # MLP y CNN
│   ├── entrenamiento.py      # entrena() y curvas
│   └── evaluacion.py         # métricas, matriz de confusión, fallos
├── resultados/               # figuras y tablas para la memoria
└── memoria/