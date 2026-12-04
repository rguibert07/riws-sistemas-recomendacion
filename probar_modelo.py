import random

import numpy as np
import pandas as pd

from src.modelos import (
    buscar_mejores_hiperparametros,
    crear_dataset_surprise,
    crear_modelos,
    preparar_folds_externos,
)


random.seed(42)
np.random.seed(42)


df_prueba = pd.DataFrame(
    {
        "userId": [
            1, 1, 1,
            2, 2, 2,
            3, 3, 3,
            4, 4, 4,
            5, 5, 5,
        ],
        "movieId": [
            10, 20, 30,
            10, 20, 30,
            10, 20, 30,
            10, 20, 30,
            10, 20, 30,
        ],
        "rating": [
            4.0, 3.5, 5.0,
            3.0, 4.0, 4.5,
            2.5, 4.5, 5.0,
            3.5, 3.0, 4.0,
            4.5, 5.0, 3.5,
        ],
    }
)


dataset = crear_dataset_surprise(df_prueba)

print("Dataset creado correctamente.")
print("Número de ratings:", len(dataset.raw_ratings))


folds = preparar_folds_externos(
    dataset,
    nfolds=5,
)

print("Número de folds:", len(folds))

for numero, (trainset, testset) in enumerate(
    folds,
    start=1,
):
    print(
        f"Fold {numero}: "
        f"entrenamiento={trainset.n_ratings}, "
        f"test={len(testset)}"
    )


parametros_prueba = {
    "k": 20,
    "min_k": 1,
    "sim_options": {
        "name": "cosine",
        "min_support": 1,
    },
}

modelos = crear_modelos(parametros_prueba)

print("Modelos creados:", list(modelos.keys()))