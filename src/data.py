"""
Data loading and train/test split shared by every model notebook.

All notebooks must use load_train_test() so that every model is trained and
evaluated on exactly the same patients.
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

# Variables excluded from every model.
# colesterol_total: LDL + HDL > total in 25% of patients (physiologically impossible);
# it is the redundant variable (summary of LDL and HDL) and removing it did not change
# the results (difference < 0.005 in macro F1, see LogisticRegression.ipynb).
DROPPED_COLUMNS = ["colesterol_total"]

BINARY_COLUMNS = [
    "fumador_actual",
    "hipertension_previa",
    "diabetes_mellitus",
    "tratamiento_estatinas",
    "uso_antihipertensivos",
]
NOMINAL_COLUMNS = ["tipo_alimentacion", "antecedentes_familiares_tipo"]
ORDINAL_COLUMNS = ["nivel_actividad"]
ACTIVITY_ORDER = ["Sedentario", "Ligeramente activo", "Moderadamente activo", "Muy activo"]


def load_data():
    """Return X (features, without the dropped columns) and y (target)."""
    df = pd.read_csv(DATA_FILE)
    X = df.drop(columns=[TARGET] + DROPPED_COLUMNS)
    y = df[TARGET]
    return X, y


def numerical_columns(X):
    """Continuous numeric columns: every numeric column except the binary ones."""
    return [c for c in X.select_dtypes(include="number").columns if c not in BINARY_COLUMNS]


def load_train_test():
    """Stratified 80/20 split, identical for every model (fixed seed)."""
    X, y = load_data()
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
