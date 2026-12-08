import copy
import os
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

# 3. Apartado 7A: búsqueda de hiperparámetros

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

        # Copiamos el Dataset para no modificar el original.
        train_dataset = copy.deepcopy(dataset)

        # La búsqueda interna solo utiliza el conjunto
        # de entrenamiento del fold externo actual.
        train_dataset.raw_ratings = train_raw

        grid_search = GridSearchCV(
            algo_class=KNNBasic,
            param_grid=param_grid,
            measures=["mae"],
            cv=3,
            n_jobs=-1,
        )

        grid_search.fit(train_dataset)

        # cv_results contiene el resultado obtenido
        # por cada combinación de hiperparámetros.
        resultados_fold = pd.DataFrame(
            grid_search.cv_results
        )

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

    # IMPORTANTE:
    # Este bloque está fuera del bucle for porque primero
    # necesitamos reunir los cinco Grid Search.
    resultados_completos = pd.concat(
        resultados_internos,
        ignore_index=True,
    )

    # param_sim_options contiene diccionarios.
    # Extraemos sus componentes para poder agruparlos.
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

    # Calculamos el MAE interno medio obtenido por cada
    # configuración en los cinco folds externos.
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
        )
        .agg(
            mean_test_mae=("mean_test_mae", "mean"),
            std_entre_folds_externos=("mean_test_mae", "std"),
            std_interna_media=("std_test_mae", "mean"),
            rank_medio=("rank_test_mae", "mean"),
        )
        .sort_values("mean_test_mae", ascending=True)
        .reset_index(drop=True)
    )

    # Como la tabla está ordenada de menor a mayor MAE,
    # la primera fila contiene la mejor configuración.
    mejor_fila = resumen_global.iloc[0]

    mejores_parametros = {
        "k": int(
            mejor_fila["param_k"]
        ),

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


    os.makedirs("resultados", exist_ok=True)
    resultados_completos.to_csv(
        "resultados/cv_results_completo.csv", index=False
    )
    resumen_global.to_csv(
        "resultados/resumen_grid_search.csv", index=False
    )

    print("\n=== TOP 5 POR MAE INTERNO MEDIO ===")
    print(resumen_global.head(5).to_string())

    mejor_rango = resumen_global.sort_values("rank_medio").iloc[0]
    print(
        "Mejor por rango medio: "
        f"k={int(mejor_rango['param_k'])}, "
        f"min_k={int(mejor_rango['param_min_k'])}, "
        f"min_support={int(mejor_rango['sim_min_support'])}"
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


# 4. Construcción de los cuatro modelos

def crear_modelos(
    mejores_parametros,
    semilla=42,
):
    """
    Crea una instancia nueva de cada uno de los
    cuatro modelos solicitados.
    """

    return {
        "NormalPredictor": NormalPredictor(),

        "SVD": SVD(
            random_state=semilla
        ),

        "KNNBasic ajustado": KNNBasic(
            k=mejores_parametros["k"],

            min_k=mejores_parametros["min_k"],

            sim_options=(
                mejores_parametros[
                    "sim_options"
                ].copy()
            ),

            verbose=False,
        ),

        "KNNBasic coseno por defecto": KNNBasic(
            sim_options={
                "name": "cosine"
            },

            verbose=False,
        ),
    }

# 5. Apartado 7B: evaluación con MAE

def evaluar_mae(
    dataset,
    folds_externos,
    mejores_parametros,
):
    
    resultados_mae = {
        "NormalPredictor": [],
        "SVD": [],
        "KNNBasic ajustado": [],
        "KNNBasic coseno por defecto": [],
    }

    for numero_fold, (train_raw, test_raw) in enumerate(
        folds_externos,
        start=1,
    ):
        print(
            f"\n=== EVALUACIÓN EXTERNA: "
            f"FOLD {numero_fold} ==="
        )

        # Creamos un Dataset que solo contiene las valoraciones de entrenamiento.
        train_dataset = copy.deepcopy(dataset)
        train_dataset.raw_ratings = train_raw

        # fit() necesita un Trainset de Surprise.
        trainset = train_dataset.build_full_trainset()

        # Creamos otro Dataset que solo contiene las valoraciones del test.
        test_dataset = copy.deepcopy(dataset)
        test_dataset.raw_ratings = test_raw

        # test() necesita un Testset de Surprise.
        testset = test_dataset.construct_testset(
            raw_testset=test_raw
        )

        # Modelos nuevos en cada fold para evitar reutilizar el estado del fold anterior.
        modelos = crear_modelos(
            mejores_parametros
        )

        for nombre, modelo in modelos.items():
            modelo.fit(trainset)

            predicciones = modelo.test(testset)

            mae_fold = accuracy.mae(
                predicciones,
                verbose=False,
            )

            resultados_mae[nombre].append(
                mae_fold
            )

            print(
                f"{nombre}: "
                f"MAE = {mae_fold:.6f}"
            )

    # Este bloque está fuera de los dos bucles y se han evaluado los cinco folds.
    
    print("\n=== MAE MEDIO DE LOS 5 FOLDS ===")

    for nombre, valores in resultados_mae.items():
        media = np.mean(valores)
        desviacion = np.std(valores)

        print(
            f"{nombre}: "
            f"MAE medio={media:.6f}; "
            f"desviación={desviacion:.6f}"
        )

    mejor_modelo = min(
        resultados_mae,
        key=lambda nombre: np.mean(
            resultados_mae[nombre]
        ),
    )

    print(
        "\nMejor modelo en predicción:",
        mejor_modelo,
    )

    print(
        "MAE medio del mejor modelo:",
        f"{np.mean(resultados_mae[mejor_modelo]):.6f}",
    )

    return resultados_mae

# 6. Función coordinadora de los apartados 7A y 7B

def ejecutar_modelos(
    df_filtrado,
    semilla=42,
):
    """
    Coordina la ejecución del apartado 7:

    1. Fija las semillas.
    2. Convierte el DataFrame a Dataset de Surprise.
    3. Crea una única vez los cinco folds externos.
    4. Realiza la búsqueda interna de hiperparámetros.
    5. Evalúa los cuatro modelos mediante MAE.
    """

    print("\n===================================")
    print("APARTADO 7: EVALUACIÓN DE MODELOS")
    print("===================================")

    # Reproducibilidad.
    random.seed(semilla)
    np.random.seed(semilla)

    # Conversión del DataFrame filtrado.
    dataset = crear_dataset_surprise(
        df_filtrado
    )

    print(
        "\nDataset de Surprise creado:",
        len(dataset.raw_ratings),
        "valoraciones",
    )

    # Esta es la ubicación correcta de la llamada.
    # Los folds se crean una sola vez.
    folds_externos = set_my_folds(
        dataset,
        nfolds=5,
        shuffle=True,
    )

    print(
        "\nNúmero de folds externos:",
        len(folds_externos),
    )

    # Apartado 7A.
    (
        mejores_parametros,
        mejor_mae_interno,
        resumen_grid_search,
    ) = buscar_mejores_hiperparametros(
        dataset,
        folds_externos,
    )

    # Apartado 7B.
    resultados_mae = evaluar_mae(
        dataset,
        folds_externos,
        mejores_parametros,
    )

    resultados_recomendacion = evaluar_recomendacion(
    dataset,
    folds_externos,
    mejores_parametros,
    valores_k=(1, 2, 5, 10),
    threshold=4.0,
    )

    graficar_precision_recall(
    resultados_recomendacion,
    valores_k=(1, 2, 5, 10),
    ruta_salida="figures/precision_recall.png",
    )

    return {
        "dataset": dataset,

        "folds_externos": folds_externos,

        "mejores_parametros":
            mejores_parametros,

        "mejor_mae_interno":
            mejor_mae_interno,

        "resumen_grid_search":
            resumen_grid_search,

        "resultados_mae":
            resultados_mae,

        "resultados_recomendacion":
            resultados_recomendacion,
    }
# 7. Apartado 8: Precision@K y Recall@K

def precision_recall_at_k(
    predictions,
    k=10,
    threshold=4.0,
):
    """
    Calcula Precision@K y Recall@K para cada usuario
    y devuelve el promedio entre todos los usuarios.
    """

    predicciones_por_usuario = defaultdict(list)

    for uid, iid, true_r, est, _details in predictions:
        predicciones_por_usuario[uid].append(
            (est, true_r)
        )

    precisiones = {}
    recalls = {}

    for uid, valoraciones in (
        predicciones_por_usuario.items()
    ):
        # Ordenamos las películas por valoración estimada,
        # de mayor a menor.
        valoraciones.sort(
            key=lambda elemento: elemento[0],
            reverse=True,
        )

        # Número total de elementos relevantes del usuario.
        numero_relevantes = sum(
            true_r >= threshold
            for est, true_r in valoraciones
        )

        # Seleccionamos las primeras K estimaciones.
        top_k = valoraciones[:k]

        # Número de elementos recomendados dentro del Top-K.
        numero_recomendados = sum(
            est >= threshold
            for est, true_r in top_k
        )

        # Elementos que son recomendados y relevantes.
        relevantes_recomendados = sum(
            (est >= threshold)
            and (true_r >= threshold)
            for est, true_r in top_k
        )

        precisiones[uid] = (
            relevantes_recomendados
            / numero_recomendados
            if numero_recomendados > 0
            else 0.0
        )

        recalls[uid] = (
            relevantes_recomendados
            / numero_relevantes
            if numero_relevantes > 0
            else 0.0
        )

    precision_media = np.mean(
        list(precisiones.values())
    )

    recall_medio = np.mean(
        list(recalls.values())
    )

    return precision_media, recall_medio


def evaluar_recomendacion(
    dataset,
    folds_externos,
    mejores_parametros,
    valores_k=(1, 2, 5, 10),
    threshold=4.0,
):
    nombres_modelos = [
        "NormalPredictor",
        "SVD",
        "KNNBasic ajustado",
        "KNNBasic coseno por defecto",
    ]

    resultados = {
        nombre: {
            k: {
                "precision": [],
                "recall": [],
            }
            for k in valores_k
        }
        for nombre in nombres_modelos
    }

    for numero_fold, (train_raw, test_raw) in enumerate(
        folds_externos,
        start=1,
    ):
        print(
            f"\n=== PRECISION-RECALL: "
            f"FOLD {numero_fold} ==="
        )

        train_dataset = copy.deepcopy(dataset)
        train_dataset.raw_ratings = train_raw
        trainset = train_dataset.build_full_trainset()

        test_dataset = copy.deepcopy(dataset)
        test_dataset.raw_ratings = test_raw
        testset = test_dataset.construct_testset(
            raw_testset=test_raw
        )

        modelos = crear_modelos(
            mejores_parametros
        )

        for nombre, modelo in modelos.items():
            modelo.fit(trainset)
            predicciones = modelo.test(testset)

            for k in valores_k:
                precision, recall = (
                    precision_recall_at_k(
                        predicciones,
                        k=k,
                        threshold=threshold,
                    )
                )

                resultados[nombre][k][
                    "precision"
                ].append(precision)

                resultados[nombre][k][
                    "recall"
                ].append(recall)
                print(
                    f"{nombre}, K={k}: "
                    f"Precision={precision:.6f}; "
                    f"Recall={recall:.6f}"
        )


    resultados_medios = {}

    print("\n=== PRECISION Y RECALL MEDIOS ===")

    for nombre in nombres_modelos:
        resultados_medios[nombre] = {}

        print(f"\n{nombre}")

        for k in valores_k:
            precision_media = np.mean(
                resultados[nombre][k]["precision"]
            )

            recall_medio = np.mean(
                resultados[nombre][k]["recall"]
            )

            resultados_medios[nombre][k] = {
                "precision": precision_media,
                "recall": recall_medio,
            }

            print(
                f"K={k}: "
                f"Precision={precision_media:.6f}; "
                f"Recall={recall_medio:.6f}"
            )

    return resultados_medios

def graficar_precision_recall(
    resultados_medios,
    valores_k=(1, 2, 5, 10),
    ruta_salida="figures/precision_recall.png",
):
    os.makedirs(
        os.path.dirname(ruta_salida),
        exist_ok=True,
    )

    plt.figure(figsize=(9, 7))

    for nombre, resultados_modelo in (
        resultados_medios.items()
    ):
        precisiones = [
            resultados_modelo[k]["precision"]
            for k in valores_k
        ]

        recalls = [
            resultados_modelo[k]["recall"]
            for k in valores_k
        ]

        plt.plot(
            recalls,
            precisiones,
            marker="o",
            linewidth=2,
            label=nombre,
        )

        for k, recall, precision in zip(
            valores_k,
            recalls,
            precisiones,
        ):
            plt.annotate(
                f"K={k}",
                (recall, precision),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Curvas Precision-Recall")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        ruta_salida,
        dpi=300,
    )

    plt.close()

    print(
        "\nGráfica guardada en:",
        ruta_salida,
    )