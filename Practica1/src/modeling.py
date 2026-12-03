"""
Common modelling workflow for the ensemble notebooks, aligned with the
choices of LogisticRegressionModel.ipynb so that all models are comparable:

- same split and same CV: StratifiedKFold(5, shuffle=True, random_state=42)
- numeric columns: median imputation + StandardScaler
- categorical columns: one-hot encoding; binary columns: unchanged
- preprocessing options compared in the grid search:
    * with / without colesterol_total
    * class balancing: none / RandomOverSampler / SMOTENC
- same metrics: macro F1, balanced accuracy, recall of class 2
- same selection criterion: the best macro F1 among the configurations whose
  recall of class 2 (high risk) is at least CLINICAL_RECALL_THRESHOLD

Pipeline (imbalanced-learn, so that oversampling is applied only to the
training folds):

    preprocessor_before_sampler -> sampler -> preprocessor_after_sampler -> classifier

SMOTENC creates synthetic patients by interpolating numeric values, so it needs
the categorical columns still as categories (not one-hot): one-hot encoding is
therefore applied after the sampler. Every step that learns from the data is
fitted only on the training folds: no data leakage.

Typical use in a model notebook:

    X_train, X_test, y_train, y_test = load_train_test()
    search = run_grid_search(MyClassifier(random_state=SEED),
                             {"classifier__some_param": [...]}, X_train, y_train)
    results_table(search)
    save_results(search, "My model")
"""

import re

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import (BINARY_COLUMNS, ROOT, SEED, TOTAL_CHOLESTEROL,
                      categorical_columns, numerical_columns)

RESULTS_DIR = ROOT / "outputs" / "results"
MODELS_DIR = ROOT / "outputs" / "models"

# ---------------------------------------------------------------- metrics
SCORING = {
    "f1_macro": "f1_macro",
    "balanced_accuracy": "balanced_accuracy",
    # Recall of class 2 (high risk): share of high-risk patients that are detected
    "recall_class_2": make_scorer(recall_score, labels=[2], average="macro", zero_division=0),
}
# ---------------------------------------------------------------- selection criterion
# A configuration is clinically acceptable if it detects at least 75% of the
# high-risk patients. Among the acceptable ones, the best macro F1 is chosen.
CLINICAL_RECALL_THRESHOLD = 0.75


def select_configuration(cv_results):
    """Index of the chosen configuration (used as GridSearchCV refit).

    Best mean macro F1 among the configurations with mean recall of class 2
    >= CLINICAL_RECALL_THRESHOLD; if none reaches it, the one with the highest
    recall of class 2.
    """
    f1 = np.asarray(cv_results["mean_test_f1_macro"])
    recall2 = np.asarray(cv_results["mean_test_recall_class_2"])
    acceptable = np.flatnonzero(recall2 >= CLINICAL_RECALL_THRESHOLD)
    if acceptable.size == 0:
        return int(np.argmax(recall2))
    return int(acceptable[np.argmax(f1[acceptable])])


# ---------------------------------------------------------------- validation
def get_cv():
    """Stratified 5-fold CV with shuffling and fixed seed (same folds for every model)."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


# ---------------------------------------------------------------- preprocessing
def build_preprocessing_variant(X, include_total_cholesterol=True):
    """Return (preprocessor_before_sampler, smotenc, preprocessor_after_sampler).

    Column order after the first step: numeric | categorical | binary.
    """
    num_cols = numerical_columns(X, include_total_cholesterol)
    cat_cols = categorical_columns(X)
    n_num, n_cat, n_bin = len(num_cols), len(cat_cols), len(BINARY_COLUMNS)

    numerical = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    before = ColumnTransformer([
        ("numerical", numerical, num_cols),
        ("categorical", "passthrough", cat_cols),
        ("binary", "passthrough", BINARY_COLUMNS),
    ], remainder="drop")

    # SMOTENC: categorical and binary columns are treated as categories
    smotenc = SMOTENC(categorical_features=list(range(n_num, n_num + n_cat + n_bin)),
                      random_state=SEED)

    after = ColumnTransformer([
        ("numerical", "passthrough", list(range(n_num))),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), list(range(n_num, n_num + n_cat))),
        ("binary", "passthrough", list(range(n_num + n_cat, n_num + n_cat + n_bin))),
    ], remainder="drop")
    return before, smotenc, after


def build_pipeline(classifier, X):
    before, _, after = build_preprocessing_variant(X)
    return ImbPipeline([
        ("preprocessor_before_sampler", before),
        ("sampler", "passthrough"),
        ("preprocessor_after_sampler", after),
        ("classifier", classifier),
    ])


def build_param_grid(model_grid, X):
    """Model hyperparameters x {with, without colesterol_total} x {none, ROS, SMOTENC}."""
    grid = []
    for include_tc in (True, False):
        before, smotenc, after = build_preprocessing_variant(X, include_tc)
        grid.append({
            **model_grid,
            "preprocessor_before_sampler": [before],
            "preprocessor_after_sampler": [after],
            "sampler": ["passthrough", RandomOverSampler(random_state=SEED), smotenc],
        })
    return grid


# ---------------------------------------------------------------- search
def run_grid_search(classifier, model_grid, X_train, y_train, n_jobs=-1, verbose=1):
    """Grid search over model hyperparameters x preprocessing options with the common CV."""
    search = GridSearchCV(
        estimator=build_pipeline(classifier, X_train),
        param_grid=build_param_grid(model_grid, X_train),
        scoring=SCORING,
        refit=select_configuration,
        cv=get_cv(),
        n_jobs=n_jobs,
        verbose=verbose,
        return_train_score=True,
    )
    return search.fit(X_train, y_train)


def _features_label(preprocessor):
    num_cols = preprocessor.transformers[0][2]
    return "All features" if TOTAL_CHOLESTEROL in num_cols else "Without total cholesterol"


def _balancing_label(sampler):
    if isinstance(sampler, SMOTENC):
        return "SMOTENC"
    if isinstance(sampler, RandomOverSampler):
        return "RandomOverSampler"
    return "No balancing"


def results_table(search, sort_by="Macro F1"):
    """Readable table with one row per configuration."""
    res = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame({
        "Features": res["param_preprocessor_before_sampler"].apply(_features_label),
        "Balancing": res["param_sampler"].apply(_balancing_label),
    })
    for col in res.columns:
        if col.startswith("param_classifier__"):
            table[col.replace("param_classifier__", "")] = res[col]
    table["Macro F1"] = res["mean_test_f1_macro"]
    table["Balanced Accuracy"] = res["mean_test_balanced_accuracy"]
    table["Recall Class 2"] = res["mean_test_recall_class_2"]
    table["F1 Std"] = res["std_test_f1_macro"]
    # Train score to check overfitting: a large train-validation gap means overfitting
    table["Train Macro F1"] = res["mean_train_f1_macro"]
    table["Recall 2 >= threshold"] = res["mean_test_recall_class_2"] >= CLINICAL_RECALL_THRESHOLD
    table["Selected"] = table.index == select_configuration(search.cv_results_)
    return table.sort_values(by=sort_by, ascending=False).round(4)


def best_configuration(search):
    """Readable description of the configuration selected by select_configuration."""
    params = search.best_params_
    desc = {
        "Features": _features_label(params["preprocessor_before_sampler"]),
        "Balancing": _balancing_label(params["sampler"]),
    }
    desc.update({k.replace("classifier__", ""): v for k, v in params.items() if k.startswith("classifier__")})
    res, i = search.cv_results_, search.best_index_
    desc.update({
        "Macro F1": round(float(res["mean_test_f1_macro"][i]), 4),
        "Balanced Accuracy": round(float(res["mean_test_balanced_accuracy"][i]), 4),
        "Recall Class 2": round(float(res["mean_test_recall_class_2"][i]), 4),
    })
    return desc


def save_results(search, model_name):
    """Save the results table, the fold scores of the selected configuration and
    the selected model refitted on the whole training set.

    outputs/results/<model>_cv_results.csv  - one row per configuration
    outputs/results/<model>_best_folds.csv  - fold scores of the selected configuration
    outputs/models/<model>.joblib           - fitted pipeline, for the final test evaluation
    These files are used by the final model comparison.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")

    results_table(search).to_csv(RESULTS_DIR / f"{slug}_cv_results.csv", index=False)

    res = search.cv_results_
    best = search.best_index_
    n_splits = get_cv().get_n_splits()
    folds = pd.DataFrame({
        "model": model_name,
        "fold": range(n_splits),
        **{metric: [res[f"split{i}_test_{metric}"][best] for i in range(n_splits)]
           for metric in SCORING},
    })
    folds.to_csv(RESULTS_DIR / f"{slug}_best_folds.csv", index=False)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, MODELS_DIR / f"{slug}.joblib")
    print(f"Saved results for '{model_name}' in {RESULTS_DIR.relative_to(ROOT).as_posix()}/")
    print("Selected configuration:", best_configuration(search))
