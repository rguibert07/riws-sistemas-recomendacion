import copy
import random 
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from surprise import Dataset, Reader
from surprise import KNNBasic, NormalPredictor, SVD, accuracy
from surprise.model_selection import GridSearchCV

#1.Conversión de DataFrame a Dataset de SURPRISE.DATASET

def crear_dataset_surprise(df_filtrado):
    columnas_necesarias = {"userId", "movieId", "rating"}

    columnas_ausentes = (
        columnas_necesarias - set(df_filtrado.columns)
    )

    if columnas_ausentes:
        raise ValueError(
            f"Faltan columnas: {sorted(columnas_ausentes)}"
        )

    if df_filtrado.empty:
        raise ValueError(
            "El DataFrame filtrado está vacío."
        )

    if not df_filtrado["rating"].between(0.5, 5.0).all():
        raise ValueError(
            "Hay puntuaciones fuera del rango [0.5, 5.0]."
        )

    reader = Reader(
        rating_scale=(0.5, 5.0)
    )

    dataset = Dataset.load_from_df(
        df_filtrado[["userId", "movieId", "rating"]],
        reader
    )

    return dataset

#2. Creación de los Folds Externos 
def set_my_folds(dataset, nfolds=5, shuffle=True):
    """
    Divide las valoraciones crudas del Dataset en n folds.

    Esta función está basada en la proporcionada por el profesor
    en example_grid_search.py.
    """

    raw_ratings = dataset.raw_ratings

    if shuffle:
        raw_ratings = random.sample(
            raw_ratings,
            len(raw_ratings),
        )

    chunk_size = int(
        (1 / nfolds) * len(raw_ratings)
    )

    thresholds = [
        chunk_size * x
        for x in range(nfolds)
    ]

    print(
        "set_my_folds> len(raw_ratings):",
        len(raw_ratings),
    )

    folds = []

    for threshold in thresholds:
        test_raw_ratings = raw_ratings[
            threshold:threshold + chunk_size
        ]

        train_raw_ratings = (
            raw_ratings[:threshold]
            + raw_ratings[threshold + chunk_size:]
        )

        print(
            "set_my_folds>",
            f"threshold: {threshold},",
            f"train: {len(train_raw_ratings)},",
            f"test: {len(test_raw_ratings)}",
        )

        folds.append(
            (train_raw_ratings, test_raw_ratings)
        )

    return folds

#4. Apartado 7A. Busqueda de Hiperparámetros
def buscar_mejores_hiperparametros(
    dataset,
    folds_externos,
):
    """
    Ejecuta un GridSearchCV interno sobre el entrenamiento
    de cada fold externo.

    Después selecciona una única configuración global:
    la que obtiene el menor MAE interno medio entre
    los cinco folds externos.
    """

    param_grid = {
        "k": [20, 40, 60],

        "min_k": [1, 2, 5],

        "sim_options": {
            "name": ["cosine"],
            "min_support": [1, 2, 5],
        },
    }

    resultados_internos = []

    for numero_fold, (train_raw, _test_raw) in enumerate(
        folds_externos,
        start=1,
    ):
        print(
            f"\n=== GRID SEARCH INTERNO: "
            f"FOLD EXTERNO {numero_fold} ==="
        )

        # Copiamos el Dataset original para no modificarlo.
        train_dataset = copy.deepcopy(dataset)

        # La búsqueda interna solo puede ver el entrenamiento
        # del fold externo actual.
        train_dataset.raw_ratings = train_raw

        grid_search = GridSearchCV(
            algo_class=KNNBasic,
            param_grid=param_grid,
            measures=["mae"],
            cv=3,
            n_jobs=-1,
        )

        grid_search.fit(train_dataset)

        resultados_fold = pd.DataFrame(
            grid_search.cv_results
        )

        # Identificamos a qué fold externo corresponde
        # cada resultado interno.
        resultados_fold["fold_externo"] = numero_fold

        resultados_internos.append(
            resultados_fold
        )

        print(
            "Mejor MAE interno de este fold:",
            f"{grid_search.best_score['mae']:.6f}",
        )

        print(
            "Mejores parámetros de este fold:",
            grid_search.best_params["mae"],
        )

    # Reunimos los resultados de los cinco Grid Search.
    resultados_completos = pd.concat(
        resultados_internos,
        ignore_index=True,
    )

    # Agrupamos cada combinación de parámetros y calculamos
    # su MAE medio a través de los cinco folds externos.
    resumen_global = (
        resultados_completos["sim_name"] = (
            resultados_completos[
                "param_sim_options"
        ].apply(
            lambda opciones: opciones["name"]
    )
)

    resultados_completos["sim_min_support"] = (
        resultados_completos[
            "param_sim_options"
    ].apply(
        lambda opciones: opciones["min_support"]
    )
)
    )
    resumen_global = (
    resultados_completos
    .groupby(
        [
            "param_k",
            "param_min_k",
            "sim_name",
            "sim_min_support",
        ],
        as_index=False,
    )["mean_test_mae"]
    .mean()
    .sort_values(
        "mean_test_mae",
        ascending=True,
    )
    .reset_index(drop=True)
)

    mejor_fila = resumen_global.iloc[0]

    mejores_parametros = {
        "k": int(mejor_fila["param_k"]),

        "min_k": int(
            mejor_fila["param_min_k"]
    ),

    "sim_options": {
        "name": mejor_fila["sim_name"],

        "min_support": int(
            mejor_fila["sim_min_support"]
        ),
    },
}

    mejor_mae_global = float(
        mejor_fila["mean_test_mae"]
    )

    print("\n=== CONFIGURACIÓN GLOBAL ===")

    print(
        "MAE interno medio:",
        f"{mejor_mae_global:.6f}",
    )

    print(
        "Mejores hiperparámetros:",
        mejores_parametros,
    )

    return (
        mejores_parametros,
        mejor_mae_global,
        resumen_global,
    )
    

#5. Construccion de los cuatro modelos
def crear_modelos(mejores_parametros):
    return {
        "NormalPredictor": NormalPredictor(),

        "SVD": SVD(),

        "KNNBasic ajustado": KNNBasic(
            k=mejores_parametros["k"],
            min_k=mejores_parametros["min_k"],
            sim_options=mejores_parametros["sim_options"].copy(),
            verbose=False,
        ),

        "KNNBasic coseno por defecto": KNNBasic(
            sim_options={
                "name": "cosine"
            },
            verbose=False,
        ),
    }

# 6. Apartado 7B. Evaluación con MAE

def evaluar_mae(folds_externos, mejores_parametros):
    """
    Entrena y evalúa los cuatro modelos en los cinco folds externos.

    Devuelve un diccionario con los valores MAE obtenidos
    por cada modelo en cada fold.
    """

    resultados_mae = {
        "NormalPredictor": [],
        "SVD": [],
        "KNNBasic ajustado": [],
        "KNNBasic coseno por defecto": [],
    }

    for numero_fold, (trainset, testset) in enumerate(
        folds_externos,
        start=1,
    ):
        print(f"\n=== FOLD EXTERNO {numero_fold} ===")

        # Se crean modelos nuevos para cada fold.
        modelos = crear_modelos(mejores_parametros)

        for nombre, modelo in modelos.items():
            # Entrenamiento con los datos del fold actual.
            modelo.fit(trainset)

            # Predicción de las valoraciones reservadas para test.
            predicciones = modelo.test(testset)

            # Cálculo del error absoluto medio.
            mae_fold = accuracy.mae(
                predicciones,
                verbose=False,
            )

            # Guardamos el MAE para calcular luego la media.
            resultados_mae[nombre].append(mae_fold)

            print(
                f"{nombre}: MAE = {mae_fold:.6f}"
            )

    print("\n=== RESULTADOS MEDIOS DEL APARTADO 7B ===")

    for nombre, valores_mae in resultados_mae.items():
        mae_medio = np.mean(valores_mae)
        desviacion = np.std(valores_mae)

        print(
            f"{nombre}: "
            f"MAE medio = {mae_medio:.6f}; "
            f"desviación = {desviacion:.6f}"
        )

    mejor_modelo = min(
        resultados_mae,
        key=lambda nombre: np.mean(resultados_mae[nombre]),
    )

    print(
        "\nMejor modelo para predicción:",
        mejor_modelo,
    )

    print(
        "MAE medio del mejor modelo:",
        f"{np.mean(resultados_mae[mejor_modelo]):.6f}",
    )

    return resultados_mae