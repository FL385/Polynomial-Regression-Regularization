"""Shared helpers for polynomial regression experiments."""

from __future__ import annotations

import csv
from math import isclose, sqrt
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import (
    ARDRegression, BayesianRidge, ElasticNet, HuberRegressor,
    Lasso, LinearRegression, Ridge,
)
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

RegressionModel = (
    Lasso | LinearRegression | Ridge | ElasticNet | BayesianRidge
    | ARDRegression | HuberRegressor
)

DEFAULT_DEGREE_CANDIDATES = tuple(range(1, 9))
DEFAULT_ALPHA_CANDIDATES = (
    1e-6,
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
    100.0,
)


def load_csv_dataset(
    csv_path: str | Path,
    target_column: str = "y",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load feature values and target values from a CSV file."""
    path = Path(csv_path)
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError("CSV file must include a header row.")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("CSV column names must be unique.")
        if target_column not in reader.fieldnames:
            raise ValueError(f"CSV file must include a '{target_column}' column.")

        feature_columns = [
            column for column in reader.fieldnames if column != target_column
        ]
        if not feature_columns:
            raise ValueError("CSV file must include at least one feature column.")

        x_rows: list[list[float]] = []
        y_values: list[float] = []
        for row in reader:
            # DictReader uses a None key for extra fields and None values for
            # missing fields. Reject both before converting the numeric data.
            if None in row or any(value is None for value in row.values()):
                raise ValueError(
                    f"CSV row ending at line {reader.line_num} must have the "
                    "same number of fields as the header."
                )
            x_rows.append([float(row[column]) for column in feature_columns])
            y_values.append(float(row[target_column]))

    if not x_rows:
        raise ValueError("CSV file must include at least one data row.")

    return np.array(x_rows, dtype=float), np.array(y_values, dtype=float), feature_columns


def validate_degree_alpha(degree: int, alpha: float) -> None:
    """Validate polynomial degree and regularization strength."""
    if not isinstance(degree, int) or isinstance(degree, bool) or degree <= 0:
        raise ValueError("degree must be positive.")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and non-negative.")


def format_feature_name(feature_name: str) -> str:
    """Format a scikit-learn polynomial feature name for display."""
    return feature_name.replace(" ", "*")


def train_validation_indices(
    n_samples: int,
    validation_fraction: float = 0.25,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the shuffled training and validation row numbers for a holdout."""
    if n_samples < 2:
        raise ValueError("CSV file must include at least two data rows.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    rng = np.random.default_rng(random_state)
    row_indices = rng.permutation(n_samples)
    validation_size = max(1, int(round(n_samples * validation_fraction)))
    validation_size = min(validation_size, n_samples - 1)
    return row_indices[validation_size:], row_indices[:validation_size]


def train_validation_split(
    x_values: np.ndarray,
    y_values: np.ndarray,
    validation_fraction: float = 0.25,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split a dataset into deterministic training and validation subsets."""
    train_indices, validation_indices = train_validation_indices(
        len(x_values), validation_fraction, random_state,
    )
    return (
        x_values[train_indices],
        x_values[validation_indices],
        y_values[train_indices],
        y_values[validation_indices],
    )


def polynomial_preprocessors(degree: int) -> tuple[PolynomialFeatures, StandardScaler]:
    """Create fresh polynomial expansion and scaling steps for one fit."""
    return (
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(with_mean=False),
    )


def fit_polynomial_model(
    model: RegressionModel,
    x_values: np.ndarray,
    y_values: np.ndarray,
    feature_columns: list[str],
    degree: int,
) -> tuple[RegressionModel, PolynomialFeatures, list[str]]:
    """Fit scaled polynomial terms and restore original-unit coefficients.

    Scaling is learned only from the supplied training rows. No centering is
    applied, so restoring coefficients does not alter the intercept.
    """
    polynomial_features, scaler = polynomial_preprocessors(degree)
    x_polynomial = polynomial_features.fit_transform(x_values)
    polynomial_feature_names = polynomial_features.get_feature_names_out(
        feature_columns
    ).tolist()
    model.fit(scaler.fit_transform(x_polynomial), y_values)
    model.coef_ = model.coef_ / scaler.scale_
    if isinstance(model, (BayesianRidge, ARDRegression)):
        covariance_scale = scaler.scale_
        if isinstance(model, ARDRegression):
            covariance_scale = covariance_scale[model.lambda_ < model.threshold_lambda]
        model.sigma_ = model.sigma_ / np.outer(covariance_scale, covariance_scale)
        model.X_offset_ = model.X_offset_ * scaler.scale_

    return model, polynomial_features, polynomial_feature_names


def mse_and_rmse(y_true: np.ndarray, y_predicted: np.ndarray) -> tuple[float, float]:
    """Compute both metrics before rescaling, so RMSE survives MSE underflow."""
    errors = y_true - y_predicted
    if errors.size == 0:
        return float("nan"), float("nan")
    scale = float(np.max(np.abs(errors)))
    if scale == 0 or not np.isfinite(scale):
        return scale, scale
    scaled_mse = float(np.mean((errors / scale) ** 2))
    return (scaled_mse * scale) * scale, sqrt(scaled_mse) * scale


def mean_squared_error(y_true: np.ndarray, y_predicted: np.ndarray) -> float:
    """Calculate MSE without overflowing the intermediate sum of squares."""
    return mse_and_rmse(y_true, y_predicted)[0]


def is_better_candidate(
    candidate: dict[str, Any],
    best: dict[str, Any] | None,
    tolerance: float = 0.0,
    *,
    resolution: float | None = None,
) -> bool:
    """Prefer simpler models for MSE ties.

    A resolution in target units overrides the legacy squared tolerance.
    """
    if best is None:
        return True

    candidate_mse = float(candidate["validation_mse"])
    best_mse = float(best["validation_mse"])
    if "validation_rmse" in candidate and "validation_rmse" in best:
        # Put both RMSEs and the target resolution on the same scale before
        # squaring. This preserves the MSE tie rule even for very small errors.
        if resolution is None:
            resolution = sqrt(tolerance)
        scale = max(candidate["validation_rmse"], best["validation_rmse"], resolution)
        if scale > 0:
            candidate_mse = (candidate["validation_rmse"] / scale) ** 2
            best_mse = (best["validation_rmse"] / scale) ** 2
            tolerance = (resolution / scale) ** 2
    if not isclose(candidate_mse, best_mse, rel_tol=1e-12, abs_tol=tolerance):
        return candidate_mse < best_mse

    return (
        int(candidate["degree"]),
        float(candidate["alpha"] or 0.0),
        str(candidate["regularization"]),
    ) < (
        int(best["degree"]),
        float(best["alpha"] or 0.0),
        str(best["regularization"]),
    )


def format_polynomial(
    intercept: float,
    feature_names: list[str],
    coefficients: np.ndarray,
    zero_tolerance: float | None = None,
    *,
    term_scales: np.ndarray | None = None,
) -> str:
    """Format an equation, optionally accounting for each term's peak magnitude."""
    if zero_tolerance is None:
        largest = max(abs(intercept), max(map(abs, coefficients), default=0.0))
        zero_tolerance = 1e-10 * min(1.0, largest)
    intercept = 0.0 if abs(intercept) < zero_tolerance else intercept
    polynomial = f"y = {intercept:.6g}"

    for index, (feature_name, coefficient) in enumerate(zip(feature_names, coefficients)):
        scale = 1.0 if term_scales is None else max(1.0, float(term_scales[index]))
        if coefficient == 0 or abs(coefficient) < zero_tolerance / scale:
            continue

        sign = "+" if coefficient >= 0 else "-"
        formatted_name = format_feature_name(feature_name)
        polynomial += f" {sign} {abs(coefficient):.6g}*{formatted_name}"

    return polynomial


def format_fitted_polynomial(
    model: RegressionModel,
    features: PolynomialFeatures,
    feature_names: list[str],
    x_values: np.ndarray,
) -> str:
    """Keep small coefficients when their terms matter on the observed rows."""
    terms = features.transform(x_values)
    term_scales = np.maximum(terms.max(axis=0), -terms.min(axis=0))
    return format_polynomial(
        float(model.intercept_), feature_names, model.coef_, term_scales=term_scales,
    )
