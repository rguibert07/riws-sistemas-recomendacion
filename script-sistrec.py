import copy
import io
import os
import random
import urllib.request
import zipfile
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from surprise import Dataset, Reader
from surprise import KNNBasic, NormalPredictor, SVD, accuracy
from surprise.model_selection import GridSearchCV

# Semilla global de toda la práctica.
SEMILLA = 42

# Parámetros de la tarea de recomendación.
VALORES_K = (1, 2, 5, 10)
UMBRAL_RELEVANCIA = 4.0


# ======================================================================
# PASO 1: SEMILLA
# ======================================================================

def fijar_semilla(seed=SEMILLA):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    print(f"[Paso 1] Semilla global fijada en: {seed}")
    return seed


# ======================================================================
# PASO 2: CARGA Y LIMPIEZA
# ======================================================================

def cargar_y_limpiar_datos(
    data_dir=".",
    url="https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
):
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "ml-latest-small", "ratings.csv")
    csv_anidado = os.path.join(
        data_dir, "ml-latest-small", "ml-latest-small", "ratings.csv"
    )

    if not os.path.exists(csv_path):
        if os.path.exists(csv_anidado):
            csv_path = csv_anidado
        else:
            print(f"Descargando dataset desde {url}...")
            response = urllib.request.urlopen(url)
            with zipfile.ZipFile(io.BytesIO(response.read())) as zf:
                zf.extractall(data_dir)

            if not os.path.exists(csv_path) and os.path.exists(csv_anidado):
                csv_path = csv_anidado

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            "No se encontró ratings.csv en la ruta esperada: "
            f"{os.path.abspath(csv_path)}"
        )

    print(f"[Paso 2] Cargando dataset local desde: {os.path.abspath(csv_path)}")

    df = pd.read_csv(csv_path)

    # Comprobación de rango de puntuaciones [0.5, 5.0]
    fuera_rango = df[(df["rating"] < 0.5) | (df["rating"] > 5.0)]
    if not fuera_rango.empty:
        print(f"  - Aviso: {len(fuera_rango)} puntuaciones fuera de [0.5, 5.0] eliminadas.")
        df = df[(df["rating"] >= 0.5) & (df["rating"] <= 5.0)]

    # Eliminación de valores vacíos (NA)
    n_na = int(df.isna().any(axis=1).sum())
    if n_na > 0:
        df = df.dropna().reset_index(drop=True)

    # Eliminación de muestras duplicadas (mismo usuario y mismo producto)
    n_dup = int(df.duplicated(subset=["userId", "movieId"]).sum())
    if n_dup > 0:
        df = df.drop_duplicates(subset=["userId", "movieId"]).reset_index(drop=True)

    print("\n--- Exploración Inicial ---")
    print(f"Valores vacíos (NA) detectados y eliminados: {n_na}")
    print(f"Muestras duplicadas detectadas y eliminadas: {n_dup}")
    print(f"Rango de puntuaciones verificado: [{df['rating'].min()}, {df['rating'].max()}]")
    print(f"Número inicial de usuarios: {df['userId'].nunique()}")
    print(f"Número inicial de productos: {df['movieId'].nunique()}")
    print(f"Número inicial de puntuaciones: {len(df)}")

    return df


# ======================================================================
# PASO 3: FILTRADO SECUENCIAL
# ======================================================================

def filtrar_dataset(df, min_ratings_item=5, min_ratings_user=15):
    print("\n--- Filtrado Secuencial ---")

    # Eliminar productos con < 5 puntuaciones
    conteo_productos = df["movieId"].value_counts()
    productos_validos = conteo_productos[conteo_productos >= min_ratings_item].index
    df_items_filtrados = df[df["movieId"].isin(productos_validos)].copy()

    n_productos = df_items_filtrados["movieId"].nunique()
    n_usuarios = df_items_filtrados["userId"].nunique()
    n_puntuaciones = len(df_items_filtrados)
    densidad = n_puntuaciones / (n_usuarios * n_productos)

    print(f"Productos tras eliminar aquellos con < {min_ratings_item} puntuaciones: {n_productos}")
    print(f"  - Usuarios restantes: {n_usuarios}")
    print(f"  - Puntuaciones restantes: {n_puntuaciones}")
    print(f"  - Densidad: {densidad:.2%}")

    # Sobre el dataset obtenido, eliminar usuarios con < 15 puntuaciones
    conteo_usuarios = df_items_filtrados["userId"].value_counts()
    usuarios_validos = conteo_usuarios[conteo_usuarios >= min_ratings_user].index
    df_filtrado = (
        df_items_filtrados[df_items_filtrados["userId"].isin(usuarios_validos)]
        .reset_index(drop=True)
    )

    print(f"Tras eliminar usuarios con < {min_ratings_user} puntuaciones (sobre el resultado anterior):")
    print(f"  - Usuarios restantes: {df_filtrado['userId'].nunique()}")
    print(f"  - Productos restantes: {df_filtrado['movieId'].nunique()}")
    print(f"  - Puntuaciones restantes: {len(df_filtrado)}")

    return df_filtrado


# ======================================================================
# PASOS 4-6: GRÁFICAS EXPLORATORIAS
# ======================================================================

def generar_graficas_exploratorias(df, figures_dir="figures", mostrar=False):
    os.makedirs(figures_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    ratings_por_usuario = df.groupby("userId")["rating"].count()
    ratings_por_producto = df.groupby("movieId")["rating"].count()

    # Número de puntuaciones por usuario
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(ratings_por_usuario, bins=30, color="#2b5c8f", edgecolor="black", alpha=0.85)
    ax.set_title("Distribución del número de puntuaciones por usuario")
    ax.set_xlabel("Número de puntuaciones")
    ax.set_ylabel("Cantidad de usuarios")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "distribucion_numero_puntuaciones_usuario.png"), dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)

    # Número de puntuaciones por producto
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(ratings_por_producto, bins=30, color="#3b8ea5", edgecolor="black", alpha=0.85)
    ax.set_title("Distribución del número de puntuaciones por producto")
    ax.set_xlabel("Número de puntuaciones")
    ax.set_ylabel("Cantidad de productos")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "distribucion_numero_puntuaciones_producto.png"), dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)

    media_por_usuario = df.groupby("userId")["rating"].mean()
    media_por_producto = df.groupby("movieId")["rating"].mean()

    # Media de puntuaciones por usuario
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(media_por_usuario, bins=25, range=(0.5, 5.0), color="#2b5c8f", edgecolor="black", alpha=0.85)
    ax.set_title("Distribución de la media de puntuaciones por usuario")
    ax.set_xlabel("Valor medio de las puntuaciones")
    ax.set_ylabel("Cantidad de usuarios")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "distribucion_media_puntuaciones_usuario.png"), dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)

    # Media de puntuaciones por producto
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(media_por_producto, bins=25, range=(0.5, 5.0), color="#3b8ea5", edgecolor="black", alpha=0.85)
    ax.set_title("Distribución de la media de puntuaciones por producto")
    ax.set_xlabel("Valor medio de las puntuaciones")
    ax.set_ylabel("Cantidad de productos")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "distribucion_media_puntuaciones_producto.png"), dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)

    # Diagrama de barras de la distribución de puntuaciones
    escala_completa = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    conteo_ratings = df["rating"].value_counts().reindex(escala_completa, fill_value=0)

    fig, ax = plt.subplots(figsize=(8, 5))
    etiquetas = [str(val) for val in conteo_ratings.index]
    barras = ax.bar(etiquetas, conteo_ratings.values, color="#4a7c59", edgecolor="black", alpha=0.88)
    ax.set_title("Distribución de las puntuaciones")
    ax.set_xlabel("Puntuaciones")
    ax.set_ylabel("Número de veces que se ha usado cada puntuación")

    for barra in barras:
        altura = int(barra.get_height())
        ax.annotate(
            f"{altura}",
            xy=(barra.get_x() + barra.get_width() / 2, altura),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "distribucion_numero_puntuaciones.png"), dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)

    print(f"\nLas 5 gráficas exploratorias se han guardado en '{figures_dir}/'.")


def ejecutar_bloque_eda(seed=SEMILLA, mostrar_graficas=False):
    """Ejecuta los pasos 1-6 y devuelve el DataFrame filtrado."""
    fijar_semilla(seed)
    df_raw = cargar_y_limpiar_datos(data_dir=".")
    df_filtrado = filtrar_dataset(df_raw, min_ratings_item=5, min_ratings_user=15)
    generar_graficas_exploratorias(df_filtrado, mostrar=mostrar_graficas)
    return df_filtrado


# ======================================================================
# PASO 7: DATASET DE SURPRISE Y FOLDS EXTERNOS
# ======================================================================

def crear_dataset_surprise(df_filtrado):
    columnas_necesarias = {"userId", "movieId", "rating"}
    columnas_ausentes = columnas_necesarias - set(df_filtrado.columns)

    if columnas_ausentes:
        raise ValueError(f"Faltan columnas: {sorted(columnas_ausentes)}")

    if df_filtrado.empty:
        raise ValueError("El DataFrame filtrado está vacío.")

    if not df_filtrado["rating"].between(0.5, 5.0).all():
        raise ValueError("Hay puntuaciones fuera del rango [0.5, 5.0].")

    reader = Reader(rating_scale=(0.5, 5.0))

    return Dataset.load_from_df(
        df_filtrado[["userId", "movieId", "rating"]],
        reader,
    )


def set_my_folds(dataset, nfolds=5, shuffle=True):
    """
    Divide las valoraciones crudas del Dataset en n folds.
    Basada en la función proporcionada en example_grid_search.py.
    """
    raw_ratings = dataset.raw_ratings

    if shuffle:
        raw_ratings = random.sample(raw_ratings, len(raw_ratings))

    chunk_size = int((1 / nfolds) * len(raw_ratings))
    thresholds = [chunk_size * x for x in range(nfolds)]

    print("set_my_folds> len(raw_ratings):", len(raw_ratings))

    folds = []

    for threshold in thresholds:
        test_raw_ratings = raw_ratings[threshold:threshold + chunk_size]
        train_raw_ratings = (
            raw_ratings[:threshold] + raw_ratings[threshold + chunk_size:]
        )

        print(
            "set_my_folds>",
            f"threshold: {threshold},",
            f"train: {len(train_raw_ratings)},",
            f"test: {len(test_raw_ratings)}",
        )

        folds.append((train_raw_ratings, test_raw_ratings))

    return folds


# ======================================================================
# PASO 7a: BÚSQUEDA DE HIPERPARÁMETROS (BUCLE INTERNO)
# ======================================================================

def buscar_mejores_hiperparametros(dataset, folds_externos):
    """
    Ejecuta un GridSearchCV interno sobre el entrenamiento de cada fold
    externo donde se obtiene el menor MAE interno medio entre los cinco folds externos.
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

    for numero_fold, (train_raw, _test_raw) in enumerate(folds_externos, start=1):
        print(f"\n=== GRID SEARCH INTERNO: FOLD EXTERNO {numero_fold} ===")

        # Copiamos el Dataset para no modificar el original.
        train_dataset = copy.deepcopy(dataset)

        # La búsqueda interna solo usa el entrenamiento del fold externo.
        train_dataset.raw_ratings = train_raw

        grid_search = GridSearchCV(
            algo_class=KNNBasic,
            param_grid=param_grid,
            measures=["mae"],
            cv=3,
            n_jobs=-1,
        )

        grid_search.fit(train_dataset)

        resultados_fold = pd.DataFrame(grid_search.cv_results)
        resultados_fold["fold_externo"] = numero_fold
        resultados_internos.append(resultados_fold)

        print("Mejor MAE interno de este fold:", f"{grid_search.best_score['mae']:.6f}")
        print("Mejores parámetros de este fold:", grid_search.best_params["mae"])

    # Se reúnen los cinco Grid Search.
    resultados_completos = pd.concat(resultados_internos, ignore_index=True)

    # param_sim_options contiene diccionarios: extraemos sus componentes.
    resultados_completos["sim_name"] = resultados_completos[
        "param_sim_options"
    ].apply(lambda opciones: opciones["name"])

    resultados_completos["sim_min_support"] = resultados_completos[
        "param_sim_options"
    ].apply(lambda opciones: opciones["min_support"])

    # MAE interno medio de cada configuración en los cinco folds externos.
    resumen_global = (
        resultados_completos
        .groupby(
            ["param_k", "param_min_k", "sim_name", "sim_min_support"],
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

    # La primera fila contiene la mejor configuración.
    mejor_fila = resumen_global.iloc[0]

    mejores_parametros = {
        "k": int(mejor_fila["param_k"]),
        "min_k": int(mejor_fila["param_min_k"]),
        "sim_options": {
            "name": mejor_fila["sim_name"],
            "min_support": int(mejor_fila["sim_min_support"]),
        },
    }

    mejor_mae_global = float(mejor_fila["mean_test_mae"])

    os.makedirs("resultados", exist_ok=True)
    resultados_completos.to_csv("resultados/cv_results_completo.csv", index=False)
    resumen_global.to_csv("resultados/resumen_grid_search.csv", index=False)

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
    print("MAE interno medio:", f"{mejor_mae_global:.6f}")
    print("Mejores hiperparámetros:", mejores_parametros)

    return mejores_parametros, mejor_mae_global, resumen_global


# ======================================================================
# MODELOS
# ======================================================================

def crear_modelos(mejores_parametros, semilla=SEMILLA):
    """Crea una instancia nueva de cada uno de los cuatro modelos."""

    return {
        "NormalPredictor": NormalPredictor(),

        "SVD": SVD(random_state=semilla),

        "KNNBasic ajustado": KNNBasic(
            k=mejores_parametros["k"],
            min_k=mejores_parametros["min_k"],
            sim_options=mejores_parametros["sim_options"].copy(),
            verbose=False,
        ),

        "KNNBasic coseno por defecto": KNNBasic(
            sim_options={"name": "cosine"},
            verbose=False,
        ),
    }


# ======================================================================
# PASO 8: PRECISION@K Y RECALL@K
# Basado en precision_recall_at_k.py de Surprise.
# ======================================================================

def precision_recall_at_k(predictions, k=10, threshold=UMBRAL_RELEVANCIA):
    """
    Calcula Precision@K y Recall@K para cada usuario y devuelve
    el promedio entre todos los usuarios.
    """

    predicciones_por_usuario = defaultdict(list)

    for uid, _iid, true_r, est, _details in predictions:
        predicciones_por_usuario[uid].append((est, true_r))

    precisiones = {}
    recalls = {}

    for uid, valoraciones in predicciones_por_usuario.items():
        # Ordenamos por valoración estimada, de mayor a menor.
        valoraciones.sort(key=lambda elemento: elemento[0], reverse=True)

        # Número total de elementos relevantes del usuario.
        numero_relevantes = sum(true_r >= threshold for _est, true_r in valoraciones)

        # Primeras K estimaciones.
        top_k = valoraciones[:k]

        # Elementos recomendados dentro del Top-K.
        numero_recomendados = sum(est >= threshold for est, _true_r in top_k)

        # Elementos recomendados que además son relevantes.
        relevantes_recomendados = sum(
            (est >= threshold) and (true_r >= threshold)
            for est, true_r in top_k
        )

        precisiones[uid] = (
            relevantes_recomendados / numero_recomendados
            if numero_recomendados > 0
            else 0.0
        )

        recalls[uid] = (
            relevantes_recomendados / numero_relevantes
            if numero_relevantes > 0
            else 0.0
        )

    return (
        np.mean(list(precisiones.values())),
        np.mean(list(recalls.values())),
    )


# ======================================================================
# PASOS 7b Y 8: EVALUACIÓN EXTERNA (MAE Y PRECISION/RECALL)
# ======================================================================

def evaluar_modelos(
    dataset,
    folds_externos,
    mejores_parametros,
    semilla=SEMILLA,
    valores_k=VALORES_K,
    threshold=UMBRAL_RELEVANCIA,
):
    nombres_modelos = [
        "NormalPredictor",
        "SVD",
        "KNNBasic ajustado",
        "KNNBasic coseno por defecto",
    ]

    resultados_mae = {nombre: [] for nombre in nombres_modelos}

    resultados_pr = {
        nombre: {k: {"precision": [], "recall": []} for k in valores_k}
        for nombre in nombres_modelos
    }

    for numero_fold, (train_raw, test_raw) in enumerate(folds_externos, start=1):
        print(f"\n=== EVALUACIÓN EXTERNA: FOLD {numero_fold} ===")

        # Dataset con las valoraciones de entrenamiento -> Trainset.
        train_dataset = copy.deepcopy(dataset)
        train_dataset.raw_ratings = train_raw
        trainset = train_dataset.build_full_trainset()

        # Testset con las valoraciones del test externo.
        test_dataset = copy.deepcopy(dataset)
        test_dataset.raw_ratings = test_raw
        testset = test_dataset.construct_testset(raw_testset=test_raw)

        # Modelos nuevos en cada fold.
        modelos = crear_modelos(mejores_parametros, semilla=semilla)

        for nombre, modelo in modelos.items():
            # Reentrenamiento con el 100 % del entrenamiento del fold.
            modelo.fit(trainset)
            predicciones = modelo.test(testset)

            # Tarea de predicción (MAE).
            mae_fold = accuracy.mae(predicciones, verbose=False)
            resultados_mae[nombre].append(mae_fold)
            print(f"{nombre}: MAE = {mae_fold:.6f}")

            # Tarea de recomendación (Precision@K y Recall@K).
            for k in valores_k:
                precision, recall = precision_recall_at_k(
                    predicciones, k=k, threshold=threshold
                )
                resultados_pr[nombre][k]["precision"].append(precision)
                resultados_pr[nombre][k]["recall"].append(recall)
                print(
                    f"{nombre}, K={k}: "
                    f"Precision={precision:.6f}; Recall={recall:.6f}"
                )

    # ---- Resumen MAE ----
    print("\n=== MAE MEDIO DE LOS 5 FOLDS ===")

    for nombre, valores in resultados_mae.items():
        print(
            f"{nombre}: "
            f"MAE medio={np.mean(valores):.6f}; "
            f"desviación={np.std(valores):.6f}"
        )

    mejor_modelo = min(
        resultados_mae, key=lambda nombre: np.mean(resultados_mae[nombre])
    )

    print("\nMejor modelo en predicción:", mejor_modelo)
    print("MAE medio del mejor modelo:", f"{np.mean(resultados_mae[mejor_modelo]):.6f}")

    # ---- Resumen Precision/Recall ----
    resultados_medios = {}

    print("\n=== PRECISION Y RECALL MEDIOS ===")

    for nombre in nombres_modelos:
        resultados_medios[nombre] = {}
        print(f"\n{nombre}")

        for k in valores_k:
            precision_media = np.mean(resultados_pr[nombre][k]["precision"])
            recall_medio = np.mean(resultados_pr[nombre][k]["recall"])

            resultados_medios[nombre][k] = {
                "precision": precision_media,
                "recall": recall_medio,
            }

            print(
                f"K={k}: "
                f"Precision={precision_media:.6f}; Recall={recall_medio:.6f}"
            )

    return resultados_mae, resultados_medios


def graficar_precision_recall(
    resultados_medios,
    valores_k=VALORES_K,
    ruta_salida="figures/precision_recall.png",
):
    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)

    plt.figure(figsize=(9, 7))

    for nombre, resultados_modelo in resultados_medios.items():
        precisiones = [resultados_modelo[k]["precision"] for k in valores_k]
        recalls = [resultados_modelo[k]["recall"] for k in valores_k]

        plt.plot(recalls, precisiones, marker="o", linewidth=2, label=nombre)

        for k, recall, precision in zip(valores_k, recalls, precisiones):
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
    plt.savefig(ruta_salida, dpi=300)
    plt.close()

    print("\nGráfica guardada en:", ruta_salida)


# ======================================================================
# COORDINADOR DEL PASO 7 Y 8
# ======================================================================

def ejecutar_modelos(df_filtrado, semilla=SEMILLA):
    print("\n===================================")
    print("APARTADOS 7 Y 8: EVALUACIÓN DE MODELOS")
    print("===================================")

    # Reproducibilidad.
    random.seed(semilla)
    np.random.seed(semilla)

    dataset = crear_dataset_surprise(df_filtrado)
    print("\nDataset de Surprise creado:", len(dataset.raw_ratings), "valoraciones")

   
    folds_externos = set_my_folds(dataset, nfolds=5, shuffle=True)
    print("\nNúmero de folds externos:", len(folds_externos))

   
    mejores_parametros, mejor_mae_interno, resumen_grid_search = (
        buscar_mejores_hiperparametros(dataset, folds_externos)
    )

   
    resultados_mae, resultados_recomendacion = evaluar_modelos(
        dataset,
        folds_externos,
        mejores_parametros,
        semilla=semilla,
    )

    graficar_precision_recall(
        resultados_recomendacion,
        valores_k=VALORES_K,
        ruta_salida="figures/precision_recall.png",
    )

    return {
        "mejores_parametros": mejores_parametros,
        "mejor_mae_interno": mejor_mae_interno,
        "resumen_grid_search": resumen_grid_search,
        "resultados_mae": resultados_mae,
        "resultados_recomendacion": resultados_recomendacion,
    }


# ======================================================================
# MAIN
# ======================================================================

def main():
    print("\n===================================")
    print("SISTEMA DE RECOMENDACIÓN MOVIELENS")
    print("===================================")

    # Pasos 1-6.
    df_filtrado = ejecutar_bloque_eda(seed=SEMILLA, mostrar_graficas=False)

    print("\n=== DATOS ENTREGADOS A LOS MODELOS ===")
    print("Número de valoraciones:", len(df_filtrado))
    print("Número de usuarios:", df_filtrado["userId"].nunique())
    print("Número de películas:", df_filtrado["movieId"].nunique())

    # Pasos 7 y 8.
    resultados = ejecutar_modelos(df_filtrado, semilla=SEMILLA)

    print("\n===================================")
    print("EJECUCIÓN COMPLETA FINALIZADA")
    print("===================================")
    print("Mejores hiperparámetros:", resultados["mejores_parametros"])
    print("Mejor MAE interno:", f"{resultados['mejor_mae_interno']:.6f}")
    print("Gráfica Precision-Recall: figures/precision_recall.png")

    return resultados


if __name__ == "__main__":
    main()