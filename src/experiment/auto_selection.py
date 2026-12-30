"""Automatic selection of polynomial models using held-out predictions."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold, ParameterGrid

from src.experiment.common import (
    DEFAULT_DEGREE_CANDIDATES,
    format_fitted_polynomial,
    is_better_candidate,
    load_csv_dataset,
    mse_and_rmse,
    train_validation_indices,
    validate_degree_alpha,
)
from src.experiment.evaluation import extract_polynomial_coefficients
from src.experiment.methods import FITTERS, PARAMETER_GRIDS


def _settings(
    methods: Iterable[str] | None, degrees: Iterable[int] | None,
) -> Iterator[dict[str, Any]]:
    """Validate the requested search space before fitting any model."""
    if methods is None:
        methods = FITTERS.keys()
    if degrees is None:
        degrees = DEFAULT_DEGREE_CANDIDATES
    if isinstance(methods, str) or not isinstance(methods, Iterable):
        raise ValueError("methods must be a sequence of method names.")
    if isinstance(degrees, (str, bytes)) or not isinstance(degrees, Iterable):
        raise ValueError("degrees must be a sequence of positive integers.")
    names = list(methods)
    orders = list(degrees)
    if not names or any(not isinstance(name, str) or name not in FITTERS for name in names):
        raise ValueError(f"Select one or more methods from {', '.join(FITTERS)}.")
    if not orders:
        raise ValueError("degrees must contain at least one degree.")
    for degree in orders:
        validate_degree_alpha(degree, 0.0)

    unique_degrees = sorted(set(orders))
    for name in dict.fromkeys(names):
        for degree in unique_degrees:
            for parameters in ParameterGrid(PARAMETER_GRIDS[name]):
                yield {
                    "regularization": name,
                    "degree": degree,
                    "alpha": parameters.get("alpha"),
                    "parameters": parameters,
                }


def _score_candidate(
    candidate: dict[str, Any],
    x: np.ndarray,
    y: np.ndarray,
    columns: list[str],
    splits: Iterable[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Score all folds or exclude the entire candidate on the first failure."""
    name = candidate["regularization"]
    predictions = np.full_like(y, np.nan)
    scores = []
    for fold, (train, valid) in enumerate(splits, start=1):
        if name == "ard" and len(train) < 2:
            return {"fold": fold, "reason": "ARD requires at least two training rows."}, None
        try:
            with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise"):
                warnings.simplefilter("error", ConvergenceWarning)
                model, features, _ = FITTERS[name](
                    x[train], y[train], columns, candidate["degree"], **candidate["parameters"],
                )
                predictions[valid] = model.predict(features.transform(x[valid]))
        except (ConvergenceWarning, FloatingPointError) as error:
            return {"fold": fold, "reason": str(error)}, None
        except ValueError as error:
            # Huber reports an abnormal solver exit as a ValueError. Keep
            # invalid data and parameter errors visible to the caller.
            if name != "huber" or not str(error).startswith("HuberRegressor convergence failed"):
                raise
            return {"fold": fold, "reason": str(error)}, None
        mse, rmse = mse_and_rmse(y[valid], predictions[valid])
        if not np.isfinite(mse):
            return {"fold": fold, "reason": "Non-finite MSE", "validation_mse": mse}, None
        scores.append(mse)

    # In K-fold validation every row is predicted once. Pool residuals so a
    # smaller last fold does not give its individual observations more weight.
    if len(scores) > 1:
        mse, rmse = mse_and_rmse(y, predictions)
    return {"fold_mse": scores, "validation_mse": mse, "validation_rmse": rmse}, predictions


def find_best_regularized_polynomial_from_csv(
    csv_path: str | Path,
    target_column: str = "y",
    *,
    cv_folds: int | None = None,
    random_state: int = 42,
    degrees: Iterable[int] | None = None,
    methods: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Select a model by holdout or shuffled K-fold MSE and refit it on all rows.

    By default, use the original 25% holdout, all methods and degrees 1 to 8.
    Set cv_folds to an integer from 2 through the number of observations for
    out-of-fold predictions. Validation row numbers start at zero, folds at one.
    """
    x, y, columns = load_csv_dataset(csv_path, target_column)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Automatic selection requires finite features and targets.")
    if type(random_state) is not int or not 0 <= random_state < 2**32:
        raise ValueError("random_state must be an integer between 0 and 2**32 - 1.")

    fold_ids = np.zeros(len(y), dtype=int)
    if cv_folds is None:
        holdout = train_validation_indices(len(y), random_state=random_state)
        fold_ids[holdout[1]] = 1
    else:
        if type(cv_folds) is not int or not 2 <= cv_folds <= len(y):
            raise ValueError("cv_folds must be an integer between 2 and the number of rows.")
        splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        for number, (_, valid) in enumerate(splitter.split(x), start=1):
            fold_ids[valid] = number

    rows = np.flatnonzero(fold_ids)
    # Scale the near-perfect-fit tolerance with the target units. Taking the
    # difference after scaling avoids overflow for large opposite endpoints.
    targets = y[rows]
    resolution = 1e-12 * float(targets.max()) - 1e-12 * float(targets.min())
    best = None
    candidates = []
    failed = []
    for candidate in _settings(methods, degrees):
        # An integer seed repeats the same split without storing K training arrays.
        splits = [holdout] if cv_folds is None else splitter.split(x)
        score, predictions = _score_candidate(candidate, x, y, columns, splits)
        candidate.update(score)
        if predictions is None:
            failed.append(candidate)
            continue
        candidates.append(candidate)
        if is_better_candidate(candidate, best, resolution=resolution):
            best = candidate
            best_predictions = predictions[rows]

    if best is None:
        reason = failed[0]["reason"] if failed else "Empty parameter grid."
        raise ValueError(f"No valid regression candidates. {reason}")

    fit = FITTERS[best["regularization"]]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model, features, names = fit(x, y, columns, best["degree"], **best["parameters"])
    except ConvergenceWarning as error:
        raise ValueError(
            f"Selected model did not converge on the full dataset: {error}"
        ) from error

    candidates.sort(key=lambda c: (
        c["validation_rmse"], c["degree"], c["alpha"] or 0.0, c["regularization"],
    ))
    return {
        "best": {
            **best,
            "polynomial": format_fitted_polynomial(model, features, names, x),
            "coefficients": extract_polynomial_coefficients(model, features),
        },
        "candidates": candidates,
        "failed_candidates": failed,
        "validation": {
            "strategy": "holdout" if cv_folds is None else "kfold",
            "random_state": random_state,
            "row_indices": rows.tolist(),
            "fold_ids": fold_ids[rows].tolist(),
            "observed": targets.tolist(),
            "predicted": best_predictions.tolist(),
        },
    }
