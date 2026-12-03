"""
Save the selected configuration of a model for the final comparison
(Comparacion_Modelos.ipynb), for notebooks that run their own GridSearchCV.

Usage, at the end of a model notebook (searches = every fitted GridSearchCV of the notebook):

    from src.selection import save_selected_model
    final_model = save_selected_model([grid_search, grid_search_smotenc], "Logistic Regression", X_train, y_train)

Requirements on each GridSearchCV: the same cv (StratifiedKFold(5, shuffle=True, random_state=42))
and a scoring dict with the keys "f1_macro", "balanced_accuracy" and "recall_class_2".
"""

import re

import joblib
import pandas as pd
from sklearn.base import clone

from src.modeling import CLINICAL_RECALL_THRESHOLD, MODELS_DIR, RESULTS_DIR

METRICS = ["f1_macro", "balanced_accuracy", "recall_class_2"]


def save_selected_model(searches, model_name, X_train, y_train):
    """Choose, across one or more fitted GridSearchCV objects, the configuration with the
    best mean macro F1 among those with mean recall of class 2 >= CLINICAL_RECALL_THRESHOLD
    (if none reaches it, the one with the highest recall of class 2).

    Saves outputs/results/<model>_best_folds.csv (its 5 fold scores) and
    outputs/models/<model>.joblib (the configuration refitted on the whole training set).
    """
    candidates = []
    for search in searches:
        res = search.cv_results_
        for i in range(len(res["params"])):
            candidates.append((res["mean_test_f1_macro"][i], res["mean_test_recall_class_2"][i], search, i))
    acceptable = [c for c in candidates if c[1] >= CLINICAL_RECALL_THRESHOLD]
    f1, recall2, search, i = (max(acceptable, key=lambda c: c[0]) if acceptable
                              else max(candidates, key=lambda c: c[1]))

    res = search.cv_results_
    n_splits = search.cv.get_n_splits()
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "model": model_name,
        "fold": range(n_splits),
        **{m: [res[f"split{k}_test_{m}"][i] for k in range(n_splits)] for m in METRICS},
    }).to_csv(RESULTS_DIR / f"{slug}_best_folds.csv", index=False)

    model = clone(search.estimator).set_params(**res["params"][i]).fit(X_train, y_train)
    joblib.dump(model, MODELS_DIR / f"{slug}.joblib")

    print(f"{model_name}: macro F1 {f1:.4f}, recall class 2 {recall2:.4f}")
    print("Selected configuration:", res["params"][i])
    return model
