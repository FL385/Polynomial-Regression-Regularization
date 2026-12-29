"""Visualization helpers for polynomial regression experiments."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _one_dimensional_x(x_values: Any) -> np.ndarray:
    """Return a 1D feature array for simple educational plots."""
    x_array = np.asarray(x_values, dtype=float)
    if x_array.ndim == 1:
        return x_array
    if x_array.ndim == 2 and x_array.shape[1] == 1:
        return x_array[:, 0]

    raise ValueError("plot_model_predictions only supports one feature column.")


def plot_model_predictions(
    x_values: Any,
    y_values: Any,
    predictions: dict[str, Any],
) -> Any:
    """Plot observed data and model predictions for one feature.

    Parameters
    ----------
    x_values:
        Feature values used for the scatter plot. This helper supports a single
        feature because fitted curves are easiest for beginners to read in 2D.
    y_values:
        Target values used for the scatter plot.
    predictions:
        Mapping of model names to predicted values.

    Returns
    -------
    Any
        A matplotlib figure.
    """
    x_array = _one_dimensional_x(x_values)
    y_array = np.asarray(y_values, dtype=float)
    if y_array.shape[0] != x_array.shape[0]:
        raise ValueError("x_values and y_values must have the same row count.")

    sort_order = np.argsort(x_array)
    fig, ax = plt.subplots()
    ax.scatter(x_array, y_array, label="observed", alpha=0.7)

    for model_name, predicted_values in predictions.items():
        prediction_array = np.asarray(predicted_values, dtype=float)
        if prediction_array.shape[0] != x_array.shape[0]:
            raise ValueError("Each prediction array must match x_values length.")
        ax.plot(
            x_array[sort_order],
            prediction_array[sort_order],
            label=model_name,
        )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Model Predictions")
    ax.legend()
    fig.tight_layout()

    return fig


def plot_metric_comparison(metrics: dict[str, Any]) -> Any:
    """Plot model comparison metrics as a bar chart.

    Parameters
    ----------
    metrics:
        Mapping of model names to evaluation metric values.

    Returns
    -------
    Any
        A matplotlib figure.
    """
    if not metrics:
        raise ValueError("metrics must contain at least one value.")

    model_names = list(metrics)
    metric_values = [float(metrics[model_name]) for model_name in model_names]

    fig, ax = plt.subplots()
    ax.bar(model_names, metric_values)
    ax.set_xlabel("model")
    ax.set_ylabel("metric")
    ax.set_title("Metric Comparison")
    fig.tight_layout()

    return fig


def _mse_underflowed(candidate: dict[str, Any]) -> bool:
    """Check whether a nonzero validation error rounded to zero when squared."""
    return candidate["validation_mse"] == 0 and candidate.get("validation_rmse", 0) > 0


def plot_best_validation_mse_by_degree(candidates: list[dict[str, Any]]) -> Any:
    """Plot the best validation MSE at each degree for each regression type.

    If any MSE underflows, show all series in RMSE to keep the units consistent.

    Parameters
    ----------
    candidates:
        Candidate dictionaries returned by
        ``find_best_regularized_polynomial_from_csv``.

    Returns
    -------
    Any
        A matplotlib figure.
    """
    if not candidates:
        raise ValueError("candidates must contain at least one result.")

    metric = "RMSE" if any(_mse_underflowed(c) for c in candidates) else "MSE"
    best_by_group: dict[tuple[str, int], float] = {}
    for candidate in candidates:
        regularization = str(candidate["regularization"])
        degree = int(candidate["degree"])
        score = float(candidate["validation_mse"])
        if metric == "RMSE":
            # Older search results only recorded MSE.
            score = float(candidate.get("validation_rmse", np.sqrt(score)))
        key = (regularization, degree)

        if key not in best_by_group or score < best_by_group[key]:
            best_by_group[key] = score

    regularization_names = sorted({key[0] for key in best_by_group})

    fig, ax = plt.subplots()
    for regularization in regularization_names:
        points = sorted(
            (degree, score)
            for (name, degree), score in best_by_group.items()
            if name == regularization
        )
        degrees = [point[0] for point in points]
        scores = [point[1] for point in points]
        ax.plot(degrees, scores, marker="o", label=regularization)

    ax.set_xlabel("degree")
    ax.set_ylabel(f"best validation {metric}")
    ax.set_title(f"Validation {metric} by Degree")
    ax.legend()
    fig.tight_layout()

    return fig


def plot_validation_diagnostics(results: dict[str, Any]) -> plt.Figure:
    """Plot observed values and residuals against held-out predictions.

    Pass the full result of automatic model selection. Each prediction comes
    from a model trained without that row, even for multivariate polynomials.
    A positive residual means the model underestimated the observed target.
    """
    if "validation" not in results or "best" not in results:
        raise ValueError("Expected automatic selection results with validation data.")
    validation = results["validation"]
    observed = np.asarray(validation["observed"], dtype=float)
    predicted = np.asarray(validation["predicted"], dtype=float)
    if observed.ndim != 1 or not observed.size or predicted.shape != observed.shape:
        raise ValueError("Expected matching, non-empty 1D observed and predicted values.")
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(predicted)):
        raise ValueError("Validation values must be finite.")

    best = results["best"]
    strategy = "Holdout"
    if validation["strategy"] == "kfold":
        strategy = f"{len(set(validation['fold_ids']))}-fold cross-validation"
    score = f"MSE {best['validation_mse']:.4g}"
    if _mse_underflowed(best):
        score = f"RMSE {best['validation_rmse']:.4g}"
    fig, (agreement, residuals) = plt.subplots(1, 2, figsize=(9, 4.5), layout="constrained")
    fig.suptitle(
        f"{strategy}  ·  {best['regularization']}  ·  degree {best['degree']}  ·  {score}",
        weight="bold",
    )
    for ax in (agreement, residuals):
        ax.set_xlabel("Predicted value")
        ax.set_axisbelow(True)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

    agreement.scatter(predicted, observed, color="#1963a4", alpha=0.7, s=24)
    # Share the data range before Matplotlib expands a constant axis.
    limits = (min(predicted.min(), observed.min()), max(predicted.max(), observed.max()))
    if limits[0] == limits[1]:
        limits = agreement.get_xlim()
    agreement.plot(limits, limits, "--", color="#4b5563", lw=1.2, zorder=0)
    agreement.set(title="Prediction accuracy", ylabel="Observed value")

    residuals.scatter(predicted, observed - predicted, color="#087e73", alpha=0.7, s=24)
    residuals.axhline(0, linestyle="--", color="#4b5563", lw=1.2, zorder=0)
    residuals.set(title="Residuals", ylabel="Observed − predicted")
    return fig
