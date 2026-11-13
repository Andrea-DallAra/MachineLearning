# MachineLearning — Predicción multiclase de riesgo cardiovascular

Práctica 1 de Machine Learning (Universidad de Murcia, curso 2026/2027). A partir de 2.254 pacientes y 27 variables
clínicas, analíticas y de estilo de vida se clasifica el riesgo cardiovascular en tres niveles
(0: bajo, 1: moderado, 2: alto).

## Estructura del proyecto

| Fichero / carpeta | Contenido |
|---|---|
| `EDA.ipynb` | Análisis exploratorio y detección de problemas del dataset |
| `Dataset_Preprocessing.ipynb` | Limpieza con reglas fijas (se aplica antes de dividir en train/test) |
| `src/data.py` | Carga de datos, variables excluidas y partición train/test común |
| `src/modeling.py` | Preprocesamiento, opciones de balanceo, validación cruzada y métricas comunes a todos los modelos |
| `LogisticRegression.ipynb` | Regresión logística — **plantilla** para el resto de modelos |
| `outputs/` | Resultados generados (tablas del EDA y `results/` con los resultados de cada modelo) |
| `Evaluaci_n_Continua/` | Enunciado, plantillas de la memoria y dataset (`BackupDataSet.csv` = original sin modificar) |

## Cómo reproducir el proyecto

Requiere Python 3.12.

```
python -m venv env
env\Scripts\activate          (Windows)   |   source env/bin/activate   (macOS / Linux)
pip install -r requirements.txt
jupyter lab
```

Orden de ejecución de los notebooks: `EDA.ipynb` → `Dataset_Preprocessing.ipynb` → notebooks de los modelos.
Todas las semillas están fijadas (`SEED = 42` en `src/data.py`), por lo que los resultados son reproducibles.

## Cómo añadir un modelo

1. Copiar `LogisticRegression.ipynb` con el nombre del nuevo modelo.
2. En la sección 3 cambiar solo `MODEL_NAME`, el clasificador y `model_grid` (hiperparámetros con el prefijo `classifier__`).
3. En `run_grid_search` indicar `supports_class_weight=False` si el clasificador no acepta `class_weight`
   (p. ej. KNN, AdaBoost, XGBoost): en ese caso solo se compara sin balanceo y con `RandomOverSampler`.
4. Ejecutar el notebook: los resultados se guardan automáticamente en `outputs/results/`.

No hay que modificar el preprocesamiento, la validación ni las métricas: así todos los modelos son comparables.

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

**Dentro de la pipeline** (`src/modeling.py`, se ajusta solo con los datos de entrenamiento de cada fold, sin *data leakage*):
- Se excluye `colesterol_total`: es la variable redundante en la inconsistencia LDL + HDL > total y quitarla
  no cambia los resultados (diferencia < 0,005 en F1 macro).
- Imputación con la mediana y estandarización de las variables numéricas.
- `nivel_actividad` con codificación ordinal; `tipo_alimentacion` y `antecedentes_familiares_tipo` con one-hot.
- Balanceo de clases (50 / 30 / 20 %) comparado como hiperparámetro: sin balanceo, `class_weight="balanced"`
  o `RandomOverSampler`.

## Validación y métricas

- Partición estratificada 80/20; el test solo se usa al final con el modelo elegido.
- Validación cruzada estratificada 5 folds × 3 repeticiones, con las mismas particiones para todos los modelos.
- Métricas: F1 macro (usada para elegir la configuración), balanced accuracy y recall de la clase 2 (riesgo alto),
  la más crítica clínicamente porque un falso negativo es un paciente de alto riesgo sin detectar.
