"""Tree-based baseline estimators and temporal hyperparameter search."""
from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor


def get_models(random_state: int = 42):
    """Return two pipelines that impute predictors inside each training fold."""
    prep = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    return {
        "random_forest": Pipeline([
            ("prep", prep),
            ("model", RandomForestRegressor(
                random_state=random_state, n_jobs=1, criterion="squared_error",
            )),
        ]),
        "xgboost": Pipeline([
            ("prep", prep),
            ("model", XGBRegressor(
                objective="reg:squarederror", eval_metric="rmse",
                random_state=random_state, n_jobs=1, tree_method="hist",
            )),
        ]),
    }


def parameter_grid(model):
    name = model.named_steps["model"].__class__.__name__
    if name == "RandomForestRegressor":
        return {
            "model__n_estimators": [200, 400],
            "model__max_depth": [5, 10, None],
            "model__min_samples_leaf": [1, 3],
            "model__max_features": [0.7, 1.0],
        }
    if name == "XGBRegressor":
        return {
            "model__n_estimators": [200, 400],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.03, 0.1],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
            "model__reg_lambda": [1.0, 5.0],
        }
    raise TypeError(f"Model no suportat: {name}")


def tune_model(model, X, y, cv, n_jobs=-1, n_iter=12, random_state=42):
    """Tune only on the supplied (already time-ordered and purged) folds."""
    if not cv:
        raise ValueError("Cal almenys un fold de validació temporal per ajustar el model.")
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=parameter_grid(model),
        n_iter=min(int(n_iter), 24),
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
        error_score="raise",
        return_train_score=True,
        random_state=random_state,
    )
    search.fit(X, y)
    return search
