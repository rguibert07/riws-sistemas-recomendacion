"""
Script principal del sistema de recomendación.

Ejecuta secuencialmente:
1. Carga, limpieza, filtrado y análisis exploratorio.
2. Conversión al formato de Surprise.
3. Selección de hiperparámetros.
4. Evaluación de predicción mediante MAE.
5. Evaluación de recomendación mediante Precision@K y Recall@K.
6. Generación de la gráfica Precision-Recall.
"""

from src.eda import ejecutar_bloque_eda
from src.modelos import ejecutar_modelos


def main():
    """
    Coordina todos los pasos de la práctica.
    """

    semilla = 42

    print("\n===================================")
    print("SISTEMA DE RECOMENDACIÓN MOVIELENS")
    print("===================================")

    # Pasos 1-6:
    # carga, limpieza, filtrado y análisis exploratorio.
    df_filtrado = ejecutar_bloque_eda(
        seed=semilla,
        mostrar_graficas=False,
    )

    print("\n=== DATOS ENTREGADOS A LOS MODELOS ===")
    print(
        "Número de valoraciones:",
        len(df_filtrado),
    )
    print(
        "Número de usuarios:",
        df_filtrado["userId"].nunique(),
    )
    print(
        "Número de películas:",
        df_filtrado["movieId"].nunique(),
    )

    # Pasos 7-8:
    # búsqueda de hiperparámetros y evaluación.
    resultados = ejecutar_modelos(
        df_filtrado,
        semilla=semilla,
    )

    print("\n===================================")
    print("EJECUCIÓN COMPLETA FINALIZADA")
    print("===================================")

    print(
        "Mejores hiperparámetros:",
        resultados["mejores_parametros"],
    )

    print(
        "Mejor MAE interno:",
        f"{resultados['mejor_mae_interno']:.6f}",
    )

    print(
        "Gráfica Precision-Recall:",
        "figures/precision_recall.png",
    )

    return resultados


if __name__ == "__main__":
    main()