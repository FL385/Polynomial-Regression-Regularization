"""Tests for plotting helpers."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.plots import (
    plot_best_validation_mse_by_degree,
    plot_metric_comparison,
    plot_model_predictions,
    plot_validation_diagnostics,
)


def test_plot_model_predictions_returns_figure() -> None:
    """Prediction plots should create a matplotlib figure."""
    x_values = np.array([0.0, 1.0, 2.0])
    y_values = np.array([1.0, 2.0, 5.0])
    predictions = {"model": np.array([1.1, 2.1, 4.9])}

    fig = plot_model_predictions(x_values, y_values, predictions)

    assert fig.axes[0].get_title() == "Model Predictions"
    plt.close(fig)


def test_plot_model_predictions_rejects_multi_feature_input() -> None:
    """Prediction plots should stay explicit about their one-feature limit."""
    x_values = np.array([[0.0, 1.0], [1.0, 2.0]])
    y_values = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="one feature"):
        plot_model_predictions(x_values, y_values, {"model": y_values})


def test_plot_metric_comparison_returns_figure() -> None:
    """Metric comparisons should create a bar chart."""
    fig = plot_metric_comparison({"none": 3.0, "l1": 1.0, "l2": 2.0})

    assert fig.axes[0].get_title() == "Metric Comparison"
    assert len(fig.axes[0].patches) == 3
    plt.close(fig)


def test_plot_best_validation_mse_by_degree_returns_figure() -> None:
    """Candidate search plots should group best validation MSE by degree."""
    candidates = [
        {"regularization": "none", "degree": 1, "validation_mse": 4.0, "validation_rmse": 2.0},
        {"regularization": "none", "degree": 2, "validation_mse": 2.0},
        {"regularization": "l1", "degree": 1, "validation_mse": 3.0},
        {"regularization": "l1", "degree": 2, "validation_mse": 1.5},
        {"regularization": "l1", "degree": 2, "validation_mse": 1.0},
    ]

    fig = plot_best_validation_mse_by_degree(candidates)

    assert fig.axes[0].get_title() == "Validation MSE by Degree"
    assert len(fig.axes[0].lines) == 2
    plt.close(fig)


def test_degree_curve_distinguishes_errors_when_mse_underflows() -> None:
    candidates = [
        {"regularization": "l2", "degree": degree, "validation_mse": 0.0,
         "validation_rmse": error}
        for degree, error in [(1, 4e-200), (2, 3e-200), (2, 1e-200)]
    ]
    candidates.append({"regularization": "l2", "degree": 3, "validation_mse": 4e-300})
    fig = plot_best_validation_mse_by_degree(candidates)
    ax = fig.axes[0]
    assert "RMSE" in ax.get_title() and "RMSE" in ax.get_ylabel()
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), [1, 2, 3])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [4e-200, 1e-200, 2e-150], atol=0)
    plt.close(fig)


def test_plot_helpers_reject_empty_inputs() -> None:
    """Empty plot inputs should fail clearly."""
    with pytest.raises(ValueError, match="metrics"):
        plot_metric_comparison({})

    with pytest.raises(ValueError, match="candidates"):
        plot_best_validation_mse_by_degree([])


@pytest.mark.parametrize("strategy,fold_ids", [("holdout", [1, 1]), ("kfold", [2, 1])])
def test_validation_diagnostics_use_held_out_pairs(strategy, fold_ids):
    """Keep each target paired with its prediction and show signed errors."""
    results = {
        "best": {"regularization": "l2", "degree": 2, "validation_mse": 2.5},
        "validation": {
            "strategy": strategy, "fold_ids": fold_ids, "row_indices": [1, 0],
            "observed": [5, 1], "predicted": [3, 2],
        },
    }
    fig = plot_validation_diagnostics(results)
    assert "MSE 2.5" in fig.get_suptitle()
    agreement, residuals = fig.axes
    np.testing.assert_allclose(agreement.collections[0].get_offsets(), [[3, 5], [2, 1]])
    np.testing.assert_allclose(residuals.collections[0].get_offsets(), [[3, 2], [2, -1]])
    np.testing.assert_allclose(agreement.get_xlim(), agreement.get_ylim())
    np.testing.assert_allclose(agreement.lines[0].get_xdata(), agreement.lines[0].get_ydata())
    np.testing.assert_allclose(residuals.lines[0].get_ydata(), 0)
    plt.close(fig)


@pytest.mark.parametrize("scale,metric", [(1e-8, "MSE 1e-16"), (1e-200, "RMSE 1e-200")])
def test_zero_predictions_keep_small_observations_visible(scale, metric):
    fig = plot_validation_diagnostics({
        "best": {"regularization": "none", "degree": 1,
                 "validation_mse": scale * scale, "validation_rmse": scale},
        "validation": {"strategy": "holdout", "predicted": [0, 0],
                       "observed": [-scale, scale]},
    })
    assert metric in fig.get_suptitle()
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.get_xlim(), ax.get_ylim(), atol=0)
    low, high = ax.get_ylim()
    assert -2 * scale < low <= -scale and scale <= high < 2 * scale
    plt.close(fig)


def test_validation_diagnostics_reject_unpaired_rows():
    """A column vector must not broadcast into a matrix of residuals."""
    with pytest.raises(ValueError, match="1D"):
        plot_validation_diagnostics({
            "best": {},
            "validation": {"observed": [[1], [2]], "predicted": [1, 2]},
        })
