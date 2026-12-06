from src.eda import ejecutar_bloque_eda
from src.modelos import ejecutar_modelos


def main():
    # Ejecuta los pasos 1-6.
    df_filtrado = ejecutar_bloque_eda(
        seed=42,
        mostrar_graficas=False,
    )

    print(
        "\nDataFrame recibido por modelos.py:",
        df_filtrado.shape,
    )

    # Ejecuta el apartado 7.
    resultados = ejecutar_modelos(
        df_filtrado,
        semilla=42,
    )

    print("\n=== EJECUCIÓN FINALIZADA ===")

    print(
        "Mejores parámetros:",
        resultados["mejores_parametros"],
    )

    print(
        "Mejor MAE interno:",
        resultados["mejor_mae_interno"],
    )

    print(
        "Resultados MAE:",
        resultados["resultados_mae"],
    )


if __name__ == "__main__":
    main()