"""
Common modelling framework: the same preprocessing, class balancing options,
validation scheme and metrics for every model.

Typical use in a model notebook:

    from src.data import load_train_test
    from src.modeling import run_grid_search, results_table, save_results

    X_train, X_test, y_train, y_test = load_train_test()
    search = run_grid_search(MyClassifier(random_state=SEED),
                             {"classifier__some_param": [...]},
                             X_train, y_train)
    results_table(search)
    save_results(search, "My model")

Every step that learns from the data (imputer, scaler, encoders, oversampler)
is inside the pipeline, so in cross-validation it is fitted only on the
training folds: no data leakage.
"""

import re

import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.data import (ACTIVITY_ORDER, BINARY_COLUMNS, NOMINAL_COLUMNS, ORDINAL_COLUMNS,
                      ROOT, SEED, numerical_columns)

RESULTS_DIR = ROOT / "outputs" / "results"

# ---------------------------------------------------------------- metrics
SCORING = {
    "f1_macro": "f1_macro",
    "balanced_accuracy": "balanced_accuracy",
    # Recall of class 2 (high risk): share of high-risk patients that are detected
    "recall_class_2": make_scorer(recall_score, labels=[2], average="macro", zero_division=0),
}
# Metric used to pick the configuration that is refitted at the end of the search
REFIT_METRIC = "f1_macro"


# ---------------------------------------------------------------- validation
def get_cv():
    """Stratified 5-fold CV repeated 3 times (15 splits), the same for every model.

    Using the same splits for all models makes their fold scores directly
    comparable (paired), which is needed for the statistical tests.
    """
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)


# ---------------------------------------------------------------- preprocessing
def build_preprocessor(X):
    """Impute + scale numeric columns, encode categorical ones, keep binary ones."""
    numerical = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer([
        ("numerical", numerical, numerical_columns(X)),
        ("ordinal", OrdinalEncoder(categories=[ACTIVITY_ORDER]), ORDINAL_COLUMNS),
        ("nominal", OneHotEncoder(handle_unknown="ignore"), NOMINAL_COLUMNS),
        ("binary", "passthrough", BINARY_COLUMNS),
    ], remainder="drop")


def build_pipeline(classifier, X):
    """preprocessor -> sampler (optional oversampling) -> classifier."""
    return ImbPipeline([
        ("preprocessor", build_preprocessor(X)),
        ("sampler", "passthrough"),
        ("classifier", classifier),
    ])


# ---------------------------------------------------------------- class balancing
def build_param_grid(model_grid, supports_class_weight=True):
    """Combine the model's own hyperparameters with the class balancing options.

    Balancing options:
      - None: no balancing
      - class_weight="balanced": errors on minority classes weigh more (only for
        classifiers that accept class_weight)
      - RandomOverSampler: duplicates minority-class patients in the training folds
    class_weight and oversampling are never combined (it would balance twice).
    """
    oversampler = RandomOverSampler(random_state=SEED)
    if supports_class_weight:
        return [
            {**model_grid, "sampler": ["passthrough"], "classifier__class_weight": [None, "balanced"]},
            {**model_grid, "sampler": [oversampler], "classifier__class_weight": [None]},
        ]
    return [{**model_grid, "sampler": ["passthrough", oversampler]}]


# ---------------------------------------------------------------- search
def run_grid_search(classifier, model_grid, X_train, y_train,
                    supports_class_weight=True, n_jobs=-1, verbose=1):
    """Grid search over model hyperparameters x balancing options with the common CV."""
    search = GridSearchCV(
        estimator=build_pipeline(classifier, X_train),
        param_grid=build_param_grid(model_grid, supports_class_weight),
        scoring=SCORING,
        refit=REFIT_METRIC,
        cv=get_cv(),
        n_jobs=n_jobs,
        verbose=verbose,
        return_train_score=True,
    )
    return search.fit(X_train, y_train)


def _balancing_label(row):
    if isinstance(row.get("param_sampler"), RandomOverSampler):
        return "RandomOverSampler"
    if row.get("param_classifier__class_weight") == "balanced":
        return "class_weight"
    return "None"


def results_table(search, sort_by="Macro F1"):
    """Readable table with one row per configuration."""
    res = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame({"Balancing": res.apply(_balancing_label, axis=1)})
    for col in res.columns:
        if col.startswith("param_classifier__") and col != "param_classifier__class_weight":
            table[col.replace("param_classifier__", "")] = res[col]
    table["Macro F1"] = res["mean_test_f1_macro"]
    table["Balanced Accuracy"] = res["mean_test_balanced_accuracy"]
    table["Recall Class 2"] = res["mean_test_recall_class_2"]
    table["F1 Std"] = res["std_test_f1_macro"]
    # Train score to check overfitting: a large train-validation gap means overfitting
    table["Train Macro F1"] = res["mean_train_f1_macro"]
    return table.sort_values(by=sort_by, ascending=False).round(4)


def save_results(search, model_name):
    """Save the results table and the fold scores of the best configuration.

    Files go to outputs/results/ and are used by the final model comparison.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")

    results_table(search).to_csv(RESULTS_DIR / f"{slug}_cv_results.csv", index=False)

    res = search.cv_results_
    best = search.best_index_
    n_splits = get_cv().get_n_splits()
    folds = pd.DataFrame({
        "model": model_name,
        "split": range(n_splits),
        **{metric: [res[f"split{i}_test_{metric}"][best] for i in range(n_splits)]
           for metric in SCORING},
    })
    folds.to_csv(RESULTS_DIR / f"{slug}_best_folds.csv", index=False)
    print(f"Saved results for '{model_name}' in {RESULTS_DIR.relative_to(ROOT).as_posix()}/")
    print("Best configuration:", search.best_params_)
