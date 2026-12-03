"""
Data loading and train/test split.

Same split as every model notebook of the project:
train_test_split(test_size=0.2, random_state=42, stratify=y).
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.2

# Repository root = parent of the src/ folder, so paths work from any notebook
ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "Evaluaci_n_Continua" / "enfermedad_cardiovascular.csv"

TARGET = "riesgo_cardiovascular"

# LDL + HDL > total cholesterol in 25% of patients: including it or not is
# evaluated as a preprocessing option in the grid search.
TOTAL_CHOLESTEROL = "colesterol_total"

BINARY_COLUMNS = [
    "fumador_actual",
    "hipertension_previa",
    "diabetes_mellitus",
    "tratamiento_estatinas",
    "uso_antihipertensivos",
]


def load_data():
    """Return X (all features) and y (target)."""
    df = pd.read_csv(DATA_FILE)
    return df.drop(columns=[TARGET]), df[TARGET]


def numerical_columns(X, include_total_cholesterol=True):
    """Continuous numeric columns: every numeric column except the binary ones."""
    cols = [c for c in X.select_dtypes(include="number").columns if c not in BINARY_COLUMNS]
    if not include_total_cholesterol:
        cols = [c for c in cols if c != TOTAL_CHOLESTEROL]
    return cols


def categorical_columns(X):
    """Text columns: tipo_alimentacion, nivel_actividad, antecedentes_familiares_tipo."""
    return X.select_dtypes(include=["object", "string"]).columns.tolist()


def load_train_test():
    """Stratified 80/20 split with fixed seed (identical in every notebook)."""
    X, y = load_data()
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
