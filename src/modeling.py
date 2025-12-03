from __future__ import annotations
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd 
import joblib

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    f1_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.inspection import permutation_importance

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from .utils import ensure_dir, get_feature_lists, save_json

def build_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preproc = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preproc

def build_models(task: str, class_weight: Optional[str] = None):
    if task == "classification":
        models = {
            "log_reg": (
                LogisticRegression(max_iter=2000, class_weight=class_weight),
                {
                    "model__C": [0.1, 1.0, 10.0],
                    "model__penalty": ["l2"],
                    "model__solver": ["lbfgs", "liblinear"],
                },
            ),
            "rf": (
                RandomForestClassifier(class_weight=class_weight, random_state=42),
                {
                    "model__n_estimators": [200],
                    "model__max_depth": [None, 5, 10],
                    "model__min_samples_split": [2, 10],
                },
            ),
            "knn": (
                KNeighborsClassifier(),
                {
                    "model__n_neighbors": [5, 15, 31],
                    "model__weights": ["uniform", "distance"],
                },
            ),
            "gb": (
                GradientBoostingClassifier(random_state=42),
                {
                    "model__n_estimators": [200],
                    "model__learning_rate": [0.05, 0.1],
                    "model__max_depth": [2, 3],
                },
            ),
        }
    else:
        models = {
            "lin_reg": (
                LinearRegression(),
                {},
            ),
            "rf": (
                RandomForestRegressor(random_state=42),
                {
                    "model__n_estimators": [300],
                    "model__max_depth": [None, 5, 10],
                    "model__min_samples_split": [2, 10],
                },
            ),
            "knn": (
                KNeighborsRegressor(),
                {
                    "model__n_neighbors": [5, 15, 31],
                    "model__weights": ["uniform", "distance"],
                },
            ),
            "gb": (
                GradientBoostingRegressor(random_state=42),
                {
                    "model__n_estimators": [300],
                    "model__learning_rate": [0.05, 0.1],
                    "model__max_depth": [2, 3],
                },
            ),
        }
    return models

def _save_fig(path: str): 
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()

def evaluate_classification(model, X_test, y_test, outdir: str, model_name: str) -> Dict:
    ensure_dir(outdir)
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    save_json(report, os.path.join(outdir, f"classification_report_{model_name}.json"))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix – {model_name}")
    _save_fig(os.path.join(outdir, f"confusion_matrix_{model_name}.png"))

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
    }

    # ROC/PR för binär klassificering
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
    except Exception:
        y_proba = None

    if y_proba is not None and len(np.unique(y_test)) == 2:
        roc_auc = roc_auc_score(y_test, y_proba)
        fpr, tpr, thr = roc_curve(y_test, y_proba)
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
        plt.plot([0, 1], [0, 1], linestyle="--", color="black")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve – {model_name}")
        plt.legend(loc="lower right")
        _save_fig(os.path.join(outdir, f"roc_{model_name}.png"))
        metrics["roc_auc"] = float(roc_auc)

        precision, recall, thr_pr = precision_recall_curve(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        plt.figure()
        plt.plot(recall, precision, label=f"AP={ap:.3f}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"Precision-Recall – {model_name}")
        plt.legend(loc="lower left")
        _save_fig(os.path.join(outdir, f"pr_{model_name}.png"))
        metrics["average_precision"] = float(ap)

        # Youden’s J för tröskel
        j_scores = tpr - fpr
        j_idx = int(np.argmax(j_scores))
        best_thr = thr[j_idx] if j_idx < len(thr) else 0.5
        metrics["youden_j_threshold"] = float(best_thr)

    return metrics

def evaluate_regression(model, X_test, y_test, outdir: str, model_name: str) -> Dict:
    ensure_dir(outdir)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred, squared=False)

    # Residualer
    residuals = y_test - y_pred
    plt.figure()
    sns.scatterplot(x=y_pred, y=residuals, s=16)
    plt.axhline(0, color="black", linestyle="--")
    plt.xlabel("Predicted")
    plt.ylabel("Residual (y - yhat)")
    plt.title(f"Residuals vs Predicted – {model_name}")
    _save_fig(os.path.join(outdir, f"residuals_{model_name}.png"))

    # QQ-plot
    import scipy.stats as stats
    plt.figure()
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title(f"QQ-plot of residuals – {model_name}")
    _save_fig(os.path.join(outdir, f"qqplot_{model_name}.png"))

    return {"r2": float(r2), "mae": float(mae), "rmse": float(rmse)}

def fit_models(
    df: pd.DataFrame,
    target: str,
    task: str,
    outdir: str,
    models_to_try: Optional[List[str]] = None,
    cv: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
    class_weight: Optional[str] = None,
) -> Dict:
    ensure_dir(outdir)

    y = df[target]
    X = df.drop(columns=[target])

    numeric_features, categorical_features = get_feature_lists(df, target)
    preproc = build_preprocessor(numeric_features, categorical_features)

    # Train/test-split (stratifiera om klassificering)
    stratify = y if (task == "classification" and y.nunique() > 1) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    # Modellrum
    model_space = build_models(task, class_weight=class_weight)
    if models_to_try:
        model_space = {k: v for k, v in model_space.items() if k in models_to_try}

    # Scoring/Refit
    if task == "classification":
        scoring = "roc_auc" if y.nunique() == 2 else "f1_macro"
    else:
        scoring = "neg_root_mean_squared_error"

    leaderboard = []
    best_estimator = None
    best_rank_score = -np.inf

    for name, (estimator, grid) in model_space.items():
        pipe = Pipeline(steps=[("preprocess", preproc), ("model", estimator)])
        gscv = GridSearchCV(
            pipe,
            param_grid=grid if grid else {"model__": [estimator]},
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            refit=True,
            verbose=1,
        )
        gscv.fit(X_train, y_train)

        # Utvärdera
        if task == "classification":
            metrics = evaluate_classification(gscv.best_estimator_, X_test, y_test, outdir, name)
            rank_score = metrics.get("roc_auc", metrics.get("f1_macro", metrics.get("accuracy", 0)))
        else:
            metrics = evaluate_regression(gscv.best_estimator_, X_test, y_test, outdir, name)
            rank_score = -metrics["rmse"]  # högre är bättre

        # CV-resultat
        cv_df = pd.DataFrame(gscv.cv_results_)
        cv_df.to_csv(os.path.join(outdir, f"cv_{name}.csv"), index=False)

        # Permutation Importance
        try:
            result = permutation_importance(
                gscv.best_estimator_, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
            )
            importances = pd.DataFrame({
                "feature": np.array(X_test.columns)[result.importances_mean.argsort()[::-1]],
                "importance_mean": np.sort(result.importances_mean)[::-1],
                "importance_std": result.importances_std[result.importances_mean.argsort()[::-1]],
            })
            importances.to_csv(os.path.join(outdir, f"permutation_importance_{name}.csv"), index=False)
        except Exception as e:
            print(f"Permutation importance failed for {name}: {e}")

        leaderboard.append({
            "model": name,
            "best_params": gscv.best_params_,
            "test_metrics": metrics,
            "cv_best_score": float(getattr(gscv, "best_score_", np.nan)),
        })

        if rank_score > best_rank_score:
            best_rank_score = rank_score
            best_estimator = gscv.best_estimator_

    # Spara bästa pipeline
    best_path = os.path.join(outdir, "best_model.joblib")
    joblib.dump(best_estimator, best_path)

    return {"leaderboard": leaderboard, "best_model_path": best_path}

