# MachineLearning — Predicción multiclase de riesgo cardiovascular

Práctica 1 de Machine Learning (Universidad de Murcia, curso 2026/2027). A partir de 2.254 pacientes y 27 variables
clínicas, analíticas y de estilo de vida se clasifica el riesgo cardiovascular en tres niveles
(0: bajo, 1: moderado, 2: alto).

## Estructura del proyecto

| Fichero / carpeta | Contenido |
|---|---|
| `EDA.ipynb` | Análisis exploratorio y detección de problemas del dataset |
| `Dataset_Preprocessing.ipynb` | Limpieza con reglas fijas (se aplica antes de dividir en train/test): lee `BackupDataSet.csv` y genera `enfermedad_cardiovascular.csv` |
| `LogisticRegressionModel.ipynb` | Regresión logística (modelo base) |
| `KNNModel.ipynb` | K vecinos más cercanos (modelo base) |
| `RandomForest.ipynb` | Random Forest (ensamble, *bagging*) |
| `GradientBoosting.ipynb` | Gradient Boosting (ensamble, *boosting*) |
| `XGBoost.ipynb` | XGBoost (ensamble, *boosting*) |
| `Comparacion_Modelos.ipynb` | Comparación de los cinco modelos, test de Friedman + Nemenyi, elección del modelo final y evaluación única en test |
| `src/data.py`, `src/modeling.py` | Flujo de trabajo común de los notebooks de ensamble (partición, preprocesamiento, balanceo, validación, métricas y guardado de resultados) |
| `src/selection.py` | `save_selected_model`: aplica el criterio de selección y guarda resultados por fold y modelo entrenado en los notebooks con su propia búsqueda (regresión logística, KNN) |
| `outputs/` | Resultados generados: tablas del EDA, `results/` (resultados de cada modelo) y `models/` (modelos entrenados; no se suben a GitHub, se regeneran ejecutando los notebooks) |
| `Evaluaci_n_Continua/` | Enunciado, plantillas de la memoria y dataset (`BackupDataSet.csv` = original sin modificar) |

## Cómo reproducir el proyecto

Requiere Python 3.12.

```
python -m venv env
env\Scripts\activate          (Windows)   |   source env/bin/activate   (macOS / Linux)
pip install -r requirements.txt
jupyter lab
```

Orden de ejecución de los notebooks: `EDA.ipynb` → `Dataset_Preprocessing.ipynb` → notebooks de los modelos → `Comparacion_Modelos.ipynb`.
Todas las semillas están fijadas (`random_state=42`), por lo que los resultados son reproducibles.

## Flujo de trabajo común a todos los modelos

Cada notebook de modelo tiene su propia estructura, pero todos siguen las mismas reglas para que los modelos sean comparables:
1. Misma partición: `train_test_split(test_size=0.2, random_state=42, stratify=y)`.
2. Misma validación cruzada: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
3. Mismas opciones de preprocesamiento comparadas en la búsqueda de hiperparámetros: con o sin `colesterol_total`
   y balanceo de clases sin balanceo / `RandomOverSampler` / `SMOTENC`.
4. Mismas métricas: F1 macro, balanced accuracy y recall de la clase 2.
5. Mismo criterio de selección: entre las configuraciones con recall de la clase 2 ≥ 0,75, la de mayor F1 macro.
6. Los resultados por fold de la configuración elegida se guardan en `outputs/results/<modelo>_best_folds.csv`
   y el modelo entrenado en `outputs/models/<modelo>.joblib`, para la comparación final.

En los notebooks de ensamble este flujo está implementado en `src/modeling.py`: para añadir un modelo basta con
definir el clasificador y su rejilla (`model_grid`, hiperparámetros con el prefijo `classifier__`) y llamar a
`run_grid_search`, `results_table` y `save_results`.

## Resultados

Validación cruzada estratificada de 5 folds (configuración elegida de cada modelo con el criterio común):

| Modelo | Configuración elegida | F1 macro | Balanced accuracy | Recall clase 2 |
| --- | --- | --- | --- | --- |
| **Regresión logística** | Todas las variables, SMOTENC, C = 10 | **0,645** | 0,658 | 0,754 |
| XGBoost | Todas las variables, RandomOverSampler, learning rate 0,03, profundidad 3, 300 árboles | 0,643 | 0,657 | 0,765 |
| Gradient Boosting | Todas las variables, RandomOverSampler, learning rate 0,03, 300 árboles de 3 hojas | 0,641 | 0,659 | 0,770 |
| Random Forest | Todas las variables, RandomOverSampler, árboles completos, hojas de ≥ 10 pacientes | 0,634 | 0,650 | 0,765 |
| KNN | Sin colesterol total, RandomOverSampler, k = 401 | 0,596 | 0,620 | 0,759 |

- Test de Friedman sobre el F1 macro: p = 0,013; el post-hoc de Nemenyi solo separa la regresión logística de KNN.
  Los cuatro primeros modelos son estadísticamente equivalentes.
- **Modelo final: regresión logística.** En el conjunto de test (usado una sola vez): F1 macro 0,646,
  balanced accuracy 0,661, recall de la clase 2 0,744, muy cerca de la validación cruzada.
- Detalles y conclusiones en `Comparacion_Modelos.ipynb`.

## Análisis exploratorio (EDA)

Se identificaron varios problemas:
- valores faltantes en 4 columnas: colesterol_ldl (135 valores), glucosa_ayunas (112 valores), horas_sueno_diarias (180 valores) y proteina_c_reactiva (157 valores) -> 533 pacientes se ven afectados por estos valores faltantes.
- valores negativos en 3 columnas: colesterol_hdl (4 valores), trigliceridos (4 valores), consumo_alcohol_semanal (177 valores)
- 1 paciente con anos_fumador > edad
- 44 pacientes con presion_sistolica <= presion_diastolica
- 559 pacientes con colesterol_ldl + colesterol_hdl > colesterol_total
- 4 pacientes que no son adultas

## Decisiones de preprocesamiento

**Limpieza con reglas fijas** (`Dataset_Preprocessing.ipynb`, no aprenden de los datos y se aplican antes de la partición):
- `edad` redondeada hacia abajo (el diccionario la define en *años cumplidos*) y eliminación de los menores de 18 años
  (el estudio es sobre población adulta).
- `consumo_alcohol_semanal` negativo → 0: valores cercanos a 0, interpretados como no bebedores con ruido.
- Resto de valores negativos (`colesterol_hdl`, `trigliceridos`) → NaN, se imputan en la pipeline.
- `frecuencia_ejercicio_semanal` > 7 → 7: casi todos justo por encima del límite de días de una semana.
- `horas_sueno_diarias` < 3 → 3: valor declarado por el paciente; se corrige el extremo sin perder la información
  de que duerme muy poco.
- `presion_diastolica` ≥ `presion_sistolica` (44 pacientes) → ambas a NaN: es imposible y no se puede saber cuál de
  los dos valores es el erróneo.
- El único paciente con `anos_fumador` > `edad` era un menor de edad y ya queda eliminado.

**Dentro de la pipeline** (se ajusta solo con los datos de entrenamiento de cada fold, sin *data leakage*):
- Imputación con la mediana y estandarización de las variables numéricas.
- One-hot de las variables categóricas; las binarias se dejan tal cual.
- Con o sin `colesterol_total`, comparado como hiperparámetro: es la variable redundante en la inconsistencia
  LDL + HDL > total.
- Balanceo de clases (50 / 30 / 20 %) comparado como hiperparámetro: sin balanceo, `RandomOverSampler` o `SMOTENC`
  (pacientes sintéticos; las variables categóricas se codifican después del sobremuestreo).

## Validación y métricas

- Partición estratificada 80/20; el test solo se usa al final con el modelo elegido.
- Validación cruzada estratificada de 5 folds, con las mismas particiones para todos los modelos.
- Métricas: F1 macro, balanced accuracy y recall de la clase 2 (riesgo alto), la más crítica clínicamente porque un
  falso negativo es un paciente de alto riesgo sin detectar.
- Criterio de selección, dentro de cada modelo y entre modelos: entre las configuraciones que detectan al menos el 75 %
  de los pacientes de riesgo alto (recall de la clase 2 ≥ 0,75), la de mayor F1 macro.
- Comparación final: test de Friedman sobre las puntuaciones por fold y post-hoc de Nemenyi; el modelo elegido se
  evalúa una sola vez en el conjunto de test.
