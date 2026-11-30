import io
import os
import random
import urllib.request
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def fijar_semilla(seed: int = 42) -> int:
    """Paso 1: Define una semilla global para garantizar reproducibilidad."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    print(f"[Paso 1] Semilla global fijada en: {seed}")
    return seed


def cargar_y_limpiar_datos(
    data_dir: str = "data",
    url: str = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
) -> pd.DataFrame:
    """
    Paso 2: Descarga (si es necesario) y carga ml-latest-small/ratings.csv en pandas.
    Verifica rango [0.5, 5.0], valores NA y duplicados, y reporta métricas iniciales.
    """
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "ml-latest-small", "ratings.csv")

    if not os.path.exists(csv_path):
        nested_csv_path = os.path.join(data_dir, "ml-latest-small", "ml-latest-small", "ratings.csv")
        if os.path.exists(nested_csv_path):
            csv_path = nested_csv_path
        else:
            print(f"[Paso 2] Descargando dataset desde {url}...")
            response = urllib.request.urlopen(url)
            with zipfile.ZipFile(io.BytesIO(response.read())) as zf:
                zf.extractall(data_dir)

            if not os.path.exists(csv_path):
                nested_csv_path = os.path.join(data_dir, "ml-latest-small", "ml-latest-small", "ratings.csv")
                if os.path.exists(nested_csv_path):
                    csv_path = nested_csv_path

    df = pd.read_csv(csv_path)

    # Comprobación de rango de puntuaciones [0.5, 5.0]
    fuera_rango = df[(df["rating"] < 0.5) | (df["rating"] > 5.0)]
    if not fuera_rango.empty:
        print(f"  - Aviso: {len(fuera_rango)} puntuaciones fuera de [0.5, 5.0] eliminadas.")
        df = df[(df["rating"] >= 0.5) & (df["rating"] <= 5.0)]

    # Comprobación y eliminación de valores vacíos (NA)
    n_na = int(df.isna().any(axis=1).sum())
    if n_na > 0:
        df = df.dropna().reset_index(drop=True)

    # Comprobación y eliminación de muestras duplicadas (mismo usuario y mismo producto)
    n_dup = int(df.duplicated(subset=["userId", "movieId"]).sum())
    if n_dup > 0:
        df = df.drop_duplicates(subset=["userId", "movieId"]).reset_index(drop=True)

    n_usuarios = df["userId"].nunique()
    n_productos = df["movieId"].nunique()
    n_puntuaciones = len(df)

    print("\n--- [Paso 2] Exploración Inicial ---")
    print(f"Valores vacíos (NA) detectados y eliminados: {n_na}")
    print(f"Muestras duplicadas detectadas y eliminadas: {n_dup}")
    print(f"Rango de puntuaciones verificado: [{df['rating'].min()}, {df['rating'].max()}]")
    print(f"Número inicial de usuarios: {n_usuarios}")
    print(f"Número inicial de productos: {n_productos}")
    print(f"Número inicial de puntuaciones: {n_puntuaciones}")

    return df


def filtrar_dataset(df: pd.DataFrame, min_ratings_item: int = 5, min_ratings_user: int = 15) -> pd.DataFrame:
    """
    Paso 3: Filtrado secuencial:
      1) Eliminar productos con menos de 5 puntuaciones.
      2) Sobre el dataset resultante, eliminar usuarios con menos de 15 puntuaciones.
    """
    print("\n--- [Paso 3] Filtrado Secuencial ---")

    # 3.1. Eliminar productos con < 5 puntuaciones
    conteo_productos = df["movieId"].value_counts()
    productos_validos = conteo_productos[conteo_productos >= min_ratings_item].index
    df_items_filtrados = df[df["movieId"].isin(productos_validos)].copy()

    n_productos_tras_filtro = df_items_filtrados["movieId"].nunique()
    print(f"Productos tras eliminar aquellos con < {min_ratings_item} puntuaciones: {n_productos_tras_filtro}")

    # 3.2. Sobre el dataset obtenido, eliminar usuarios con < 15 puntuaciones
    conteo_usuarios = df_items_filtrados["userId"].value_counts()
    usuarios_validos = conteo_usuarios[conteo_usuarios >= min_ratings_user].index
    df_filtrado = df_items_filtrados[df_items_filtrados["userId"].isin(usuarios_validos)].reset_index(drop=True)

    print(f"Tras eliminar usuarios con < {min_ratings_user} puntuaciones (sobre el resultado anterior):")
    print(f"  - Usuarios restantes: {df_filtrado['userId'].nunique()}")
    print(f"  - Productos restantes: {df_filtrado['movieId'].nunique()}")
    print(f"  - Puntuaciones restantes: {len(df_filtrado)}")

    return df_filtrado


def generar_graficas_exploratorias(df: pd.DataFrame, figures_dir: str = "figures", mostrar: bool = True) -> None:
    """
    Pasos 4, 5 y 6: Genera y guarda las 5 gráficas del análisis exploratorio.
    """
    os.makedirs(figures_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # --- PASO 4: Histogramas de número de puntuaciones ---
    ratings_por_usuario = df.groupby("userId")["rating"].count()
    ratings_por_producto = df.groupby("movieId")["rating"].count()

    # 4a. Número de puntuaciones por usuario
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(ratings_por_usuario, bins=30, color="#2b5c8f", edgecolor="black", alpha=0.85)
    ax.set_title("Distribución del número de puntuaciones por usuario")
    ax.set_xlabel("Número de puntuaciones")
    ax.set_ylabel("Cantidad de usuarios")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "paso4_hist_puntuaciones_usuario.png"), dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)

    # 4b. Número de puntuaciones por producto
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(ratings_por_producto, bins=30, color="#3b8ea5", edgecolor="black", alpha=0.85)
    ax.set_title("Distribución del número de puntuaciones por producto")
    ax.set_xlabel("Número de puntuaciones")
    ax.set_ylabel("Cantidad de productos")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "paso4_hist_puntuaciones_producto.png"), dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)

    # --- PASO 5: Histogramas de media de puntuaciones ---
    media_por_usuario = df.groupby("userId")["rating"].mean()
    media_por_producto = df.groupby("movieId")["rating"].mean()

    # 5a. Media de puntuaciones por usuario
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(media_por_usuario, bins=25, range=(0.5, 5.0), color="#2b5c8f", edgecolor="black", alpha=0.85)
    ax.set_title("Distribución de la media de puntuaciones por usuario")
    ax.set_xlabel("Valor medio de las puntuaciones")
    ax.set_ylabel("Cantidad de usuarios")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "paso5_hist_media_usuario.png"), dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)

    # 5b. Media de puntuaciones por producto
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(media_por_producto, bins=25, range=(0.5, 5.0), color="#3b8ea5", edgecolor="black", alpha=0.85)
    ax.set_title("Distribución de la media de puntuaciones por producto")
    ax.set_xlabel("Valor medio de las puntuaciones")
    ax.set_ylabel("Cantidad de productos")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "paso5_hist_media_producto.png"), dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)

    # --- PASO 6: Diagrama de barras de distribución de puntuaciones ---
    escala_completa = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    conteo_ratings = df["rating"].value_counts().reindex(escala_completa, fill_value=0)

    fig, ax = plt.subplots(figsize=(8, 5))
    etiquetas = [str(val) for val in conteo_ratings.index]
    barras = ax.bar(etiquetas, conteo_ratings.values, color="#4a7c59", edgecolor="black", alpha=0.88)
    ax.set_title("Distribución de las puntuaciones")
    ax.set_xlabel("Puntuaciones")
    ax.set_ylabel("Número de veces que se ha usado cada puntuación")

    # Etiquetas numéricas encima de cada barra para facilitar lectura en el informe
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
    fig.savefig(os.path.join(figures_dir, "paso6_barras_distribucion_puntuaciones.png"), dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)

    print(f"\n[Pasos 4-6] Las 5 gráficas exploratorias se han guardado en '{figures_dir}/'.")


def ejecutar_bloque_eda(seed: int = 42, mostrar_graficas: bool = True) -> pd.DataFrame:
    """Ejecuta de forma secuencial los pasos 1 a 6 y devuelve el DataFrame filtrado."""
    fijar_semilla(seed)
    df_raw = cargar_y_limpiar_datos()
    df_filtrado = filtrar_dataset(df_raw, min_ratings_item=5, min_ratings_user=15)
    generar_graficas_exploratorias(df_filtrado, mostrar=mostrar_graficas)
    return df_filtrado


if __name__ == "__main__":
    ejecutar_bloque_eda(seed=42, mostrar_graficas=True)