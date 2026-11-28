# Práctica de Sistemas de Recomendación — RIWS (UDC 2026/2027)

Implementación y evaluación experimental de algoritmos de filtrado colaborativo (`NormalPredictor`, `KNNBasic` y `SVD`) sobre el dataset **MovieLens Latest Small** utilizando `scikit-surprise`.

## Integrantes y Reparto de Trabajo (Rama `main`)

| Bloque | Responsable | Pasos y Archivo Asignado |
| :--- | :--- | :--- |
| **Bloque 1: Datos y EDA** | *Rosana* | Pasos 1 a 6 (`src/eda.py`) + gráficas exploratorias |
| **Bloque 2: Modelos y Ranking** | *Miryam* | Pasos 7 a 8 (`src/modelos.py`) + curva Precision-Recall |
| **Bloque 3: Integración y Memoria** | *Ambos* | Unificación en `script-sistrec.py`, Pasos 9–10 e `informe-sistrec.pdf` |

## Requisitos e Instalación

* Python `3.14.10` (o versión compatible con `scikit-surprise==1.1.5`)
* Dependencias listadas en `requirements.txt`

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install --upgrade pip
    pip install -r requirements.txt

## Estructura del Repositorio

    ├── data/                  # Descarga automática de ml-latest-small (ignorado en git)
    ├── figures/               # Gráficas generadas (histogramas, barras, curvas P-R)
    ├── src/
    │   ├── eda.py             # Módulo Pasos 1-6 (Miembro 1)
    │   └── modelos.py         # Módulo Pasos 7-8 (Miembro 2)
    ├── script-sistrec.py      # Script principal entregable (ejecución secuencial)
    ├── informe-sistrec.pdf    # Memoria con resultados, gráficas y análisis crítico
    ├── requirements.txt       # Dependencias del proyecto
    └── README.md

## Hoja de Ruta y Pasos de Implementación

- [ ] **Paso 1 — Reproducibilidad:** Fijar semilla aleatoria global (`random.seed`, `np.random.seed`).
- [ ] **Paso 2 — Carga y Limpieza:** Cargar `ml-latest-small/ratings.csv` con `pandas`. Verificar ausencia de valores `NA` y duplicados en el rango `[0.5, 5.0]`. Reportar usuarios, ítems y ratings iniciales.
- [ ] **Paso 3 — Filtrado Secuencial:**
  1. Eliminar productos con `< 5` valoraciones (reportar productos restantes).
  2. Sobre el subconjunto resultante, eliminar usuarios con `< 15` valoraciones (reportar usuarios, productos y valoraciones finales).
- [ ] **Paso 4 — Histogramas de Actividad:**
  - Histograma de número de puntuaciones por usuario (`X`: nº puntuaciones, `Y`: cantidad de usuarios).
  - Histograma de número de puntuaciones por producto (`X`: nº puntuaciones, `Y`: cantidad de productos).
- [ ] **Paso 5 — Histogramas de Valoración Media:**
  - Histograma de media de puntuaciones por usuario (`X`: media, `Y`: cantidad de usuarios).
  - Histograma de media de puntuaciones por producto (`X`: media, `Y`: cantidad de productos).
- [ ] **Paso 6 — Distribución de Puntuaciones:** Diagrama de barras con frecuencia absoluta de cada puntuación (`0.5` a `5.0`).
- [ ] **Paso 7 — Validación Cruzada Anidada (Predicción - MAE):**
  - **7a (Bucle interno):** `GridSearchCV` (`measures=["mae"]`, `cv=3`, `n_jobs=-1`) sobre `KNNBasic` explorando `k` $\in \{20, 40, 60\}$, `min_k` $\in \{1, 2, 5\}$ y `sim_options` con `name="cosine"` y `min_support` $\in \{1, 2, 5\}$. Definir y aplicar un criterio único para fijar la mejor configuración global.
  - **7b (Bucle externo):** 5 folds mediante `set_my_folds(dataset, nfolds=5, shuffle=True)`. Comparar MAE medio en test entre `NormalPredictor`, `SVD`, `KNNBasic (tuned)` y `KNNBasic (cosine, default)`.
- [ ] **Paso 8 — Tarea de Recomendación (Top-N):**
  - Calcular `Precision@K` y `Recall@K` para $K \in \{1, 2, 5, 10\}$ con umbral de relevancia $\ge 4.0$ sobre los 5 folds externos.
  - Generar una única gráfica con las curvas Precision-Recall de los 4 modelos.
- [ ] **Paso 9 — Análisis y Justificación:** Contrastar resultados de predicción (7b) frente a recomendación (8).
- [ ] **Paso 10 — Declaración de IA:** Documentar herramientas de IA empleadas y su finalidad en el informe.

## Regla de Oro en Git (Rama única `main`)

    # SIEMPRE antes de empezar a tocar código:
    git pull origin main

    # Al terminar tu bloque:
    git add .
    git commit -m "feat: descripcion breve del avance"
    git push origin main

## Ejecución y Entregables (Moodle)

* **Ejecución:** `python script-sistrec.py`
* **Fecha límite:** Jueves 10 de diciembre de 2026, 23:59.
* **Ficheros a entregar:** `script-sistrec.py` e `informe-sistrec.pdf` (entrega un único miembro de la pareja).