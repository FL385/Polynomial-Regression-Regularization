"""Compare fitted polynomials with known synthetic ground truth."""

from __future__ import annotations

from math import frexp, fsum, hypot, inf, isinf, ldexp
from typing import Any

import numpy as np
from sklearn.preprocessing import PolynomialFeatures

from src.data_generator import (
    PolynomialCoefficients,
    evaluate_polynomial,
    validate_coefficients,
)
from src.experiment.common import RegressionModel


def extract_polynomial_coefficients(
    model: RegressionModel, polynomial_features: PolynomialFeatures,
) -> PolynomialCoefficients:
    """Extract full-precision coefficients in the original variable order."""
    coefficients = {
        tuple(int(power) for power in powers): float(coefficient)
        for powers, coefficient in zip(polynomial_features.powers_, model.coef_)
    }
    coefficients[(0,) * polynomial_features.n_features_in_] = float(model.intercept_)
    return coefficients


def _sum_terms(values: tuple[float, ...]) -> float:
    """Preserve small terms when large contributions cancel."""
    try:
        return fsum(values)
    except OverflowError:
        # An intermediate sum can overflow even when the residual fits.
        scale = max(map(abs, values))
        return fsum(value / scale for value in values) * float(scale)


def _scaled_l2(values: list[float]) -> tuple[float, int]:
    """Return a norm as a scaled length times two to an integer power."""
    # Shift the largest nonzero magnitude into [0.5, 1) without rounding it.
    _, exponent = frexp(max(map(abs, values)))
    scaled = [ldexp(value, -exponent) for value in values]
    return hypot(*scaled), exponent


def _relative_coefficient_l2(
    fitted: PolynomialCoefficients,
    truth: PolynomialCoefficients,
    differences: PolynomialCoefficients,
) -> float | None:
    """Divide the scaled lengths before restoring their relative scale."""
    true_length, true_power = _scaled_l2(list(truth.values()))
    if true_length == 0:
        return None

    errors = list(differences.values())
    if any(isinf(error) for error in errors):
        # Opposite signs can overflow even before computing the norm.
        # Halve both operands first, then restore that factor of two.
        half_errors = [
            float(fitted.get(term, 0.0)) / 2 - float(truth.get(term, 0.0)) / 2
            for term in differences
        ]
        error_length, error_power = _scaled_l2(half_errors)
        error_power += 1
    else:
        error_length, error_power = _scaled_l2(errors)
    try:
        return ldexp(error_length / true_length, error_power - true_power)
    except OverflowError:
        return inf


def _function_errors(
    fitted: PolynomialCoefficients,
    truth: PolynomialCoefficients,
    points: np.ndarray,
) -> np.ndarray:
    """Accumulate residuals without rounding two separate predictions first."""
    signed_terms = []
    for powers, weight in fitted.items():
        if weight and weight != truth.get(powers):
            signed_terms.append({powers: weight})
    for powers, weight in truth.items():
        if weight and weight != fitted.get(powers):
            signed_terms.append({powers: -float(weight)})

    errors = np.zeros(len(points))
    if not signed_terms:
        return errors

    # Keep at most about a million term values in memory per batch.
    batch_size = max(1, 1_000_000 // len(signed_terms))
    for start in range(0, len(points), batch_size):
        batch = points[start:start + batch_size]
        values = [evaluate_polynomial(batch, term) for term in signed_terms]
        if any(not np.isfinite(column).all() for column in values):
            raise ValueError("polynomial evaluation produced non-finite errors.")
        errors[start:start + len(batch)] = [_sum_terms(row) for row in zip(*values)]
    return errors


def compare_polynomials(
    fitted_coefficients: PolynomialCoefficients,
    true_coefficients: PolynomialCoefficients,
    x_evaluation: np.ndarray,
) -> dict[str, Any]:
    """Measure coefficient and noiseless output errors on supplied points.

    Missing terms count as zero. Exponent tuples follow the feature column
    order. Output errors describe only the supplied evaluation points; use
    independent points for evaluating generalization. Relative coefficient L2
    error is None when the true coefficient vector is zero.
    """
    x_evaluation = np.asarray(x_evaluation, dtype=float)
    if x_evaluation.ndim != 2 or x_evaluation.shape[0] == 0:
        raise ValueError("x_evaluation must be a non-empty 2D array.")
    if not np.all(np.isfinite(x_evaluation)):
        raise ValueError("x_evaluation must contain only finite values.")
    for coefficients in (fitted_coefficients, true_coefficients):
        n_features = validate_coefficients(coefficients)
        if x_evaluation.shape[1] != n_features:
            raise ValueError(f"x_evaluation must have shape (n_samples, {n_features}).")

    terms = sorted(set(fitted_coefficients) | set(true_coefficients))
    differences = {}
    for term in terms:
        fitted = fitted_coefficients.get(term, 0.0)
        truth = true_coefficients.get(term, 0.0)
        # Use Python arithmetic for NumPy scalars, keeping integers exact.
        if isinstance(fitted, np.generic):
            fitted = fitted.item()
        if isinstance(truth, np.generic):
            truth = truth.item()
        differences[term] = fitted - truth

    relative_l2 = _relative_coefficient_l2(
        fitted_coefficients, true_coefficients, differences,
    )
    output_error = _function_errors(fitted_coefficients, true_coefficients, x_evaluation)
    if not np.all(np.isfinite(output_error)):
        raise ValueError("polynomial evaluation produced non-finite errors.")
    # Normalize before squaring or summing so intermediate values stay bounded.
    error_scale = float(np.max(np.abs(output_error)))
    scaled_error = output_error / error_scale if error_scale else output_error
    scaled_mse = float(np.mean(scaled_error ** 2))
    mse = (scaled_mse * error_scale) * error_scale
    return {
        "coefficient_differences": differences,
        "coefficient_l2": hypot(*differences.values()),
        "relative_coefficient_l2": relative_l2,
        "function_mse": mse,
        "function_rmse": float(np.sqrt(scaled_mse)) * error_scale,
        "function_mae": float(np.mean(np.abs(scaled_error))) * error_scale,
        "function_max_absolute_error": error_scale,
        "n_evaluation_samples": int(x_evaluation.shape[0]),
    }
