"""Tests for experiment-level polynomial regression helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data_generator import generate_polynomial_data, save_dataset_to_csv
from src.experiment.l1_regression import fit_l1_polynomial_from_csv
from src.experiment.l2_regression import fit_l2_polynomial_from_csv
from src.experiment.no_regularization import fit_no_regularization_polynomial_from_csv
from src.experiments import (
    find_best_regularized_polynomial_from_csv,
    fit_ard_polynomial_from_csv,
    fit_bayesian_ridge_polynomial_from_csv,
    fit_elastic_net_polynomial_from_csv,
    fit_huber_polynomial_from_csv,
    fit_regularized_polynomial_from_csv,
    run_experiment,
    run_l1_l2_regression_from_csv,
    run_regression_comparison_from_csv,
    summarize_results,
)


def test_fixed_degree_equations_keep_small_slopes_on_large_inputs(tmp_path: Path) -> None:
    """A slope near 1e-12 changes the target by two across this feature range."""
    t = np.linspace(-1, 1, 48)
    path = tmp_path / "large_inputs.csv"
    save_dataset_to_csv(1e12 * t[:, None], 2 + t, path)
    polynomials = run_experiment({"csv_path": path, "degree": 1})["polynomials"]
    helpers = {
        "none": fit_no_regularization_polynomial_from_csv,
        "l1": fit_l1_polynomial_from_csv,
        "l2": fit_l2_polynomial_from_csv,
        "elastic_net": fit_elastic_net_polynomial_from_csv,
        "bayesian_ridge": fit_bayesian_ridge_polynomial_from_csv,
        "ard": fit_ard_polynomial_from_csv,
        "huber": fit_huber_polynomial_from_csv,
    }
    for name, fit in helpers.items():
        equation = fit(path, degree=1)
        assert "*x1" in equation, name
        assert polynomials[name] == equation, name


def test_generic_csv_equation_keeps_small_interaction_on_large_inputs(tmp_path: Path) -> None:
    """The product of the features is a million times larger than either feature."""
    u, v = np.meshgrid([-1, 0, 1], [-1, 0, 1])
    x = 1e6 * np.column_stack((u.ravel(), v.ravel()))
    path = tmp_path / "interaction.csv"
    save_dataset_to_csv(x, 2 + (u * v).ravel(), path)

    equation = fit_regularized_polynomial_from_csv(path, "none", degree=2)
    assert "+ 1e-12*x1*x2" in equation


@pytest.mark.parametrize("degree", [1.9, True, "2", 0, -1])
@pytest.mark.parametrize("entry_point", ["experiment", "comparison"])
def test_fixed_degree_entry_points_reject_invalid_degree(
    tmp_path: Path, degree: object, entry_point: str,
) -> None:
    """Invalid degrees must not silently become a different regression model."""
    csv_path = tmp_path / "dataset.csv"
    csv_path.write_text(
        "x1,y\n" + "\n".join(f"{x},{1 + 2 * x}" for x in range(20)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="degree"):
        if entry_point == "experiment":
            run_experiment({"csv_path": csv_path, "degree": degree})
        else:
            run_regression_comparison_from_csv(csv_path, degree=degree)


def test_fit_regularized_polynomial_from_csv_returns_l2_polynomial(
    tmp_path: Path,
) -> None:
    """L2 regression should fit a readable polynomial from a generated CSV."""
    coefficients = {
        (0, 0): 1.0,
        (1, 0): 2.0,
        (0, 2): -0.5,
    }
    x_values, y_values = generate_polynomial_data(
        n_samples=120,
        noise=0.0,
        random_state=42,
        coefficients=coefficients,
    )
    csv_path = tmp_path / "dataset.csv"
    save_dataset_to_csv(x_values, y_values, csv_path)

    polynomial = fit_l2_polynomial_from_csv(
        csv_path=csv_path,
        degree=2,
        alpha=0.001,
    )

    assert polynomial.startswith("y =")
    assert "x1" in polynomial
    assert "x2^2" in polynomial


def test_fit_no_regularization_polynomial_from_csv_returns_polynomial(
    tmp_path: Path,
) -> None:
    """The no-regularization baseline should be available from its own file."""
    coefficients = {
        (0, 0): 1.0,
        (1, 0): 2.0,
        (0, 2): -0.5,
    }
    x_values, y_values = generate_polynomial_data(
        n_samples=120,
        noise=0.0,
        random_state=42,
        coefficients=coefficients,
    )
    csv_path = tmp_path / "dataset.csv"
    save_dataset_to_csv(x_values, y_values, csv_path)

    polynomial = fit_no_regularization_polynomial_from_csv(
        csv_path=csv_path,
        degree=2,
    )

    assert polynomial.startswith("y =")
    assert "x1" in polynomial
    assert "x2^2" in polynomial


def test_fit_l1_polynomial_from_csv_returns_l1_polynomial(tmp_path: Path) -> None:
    """L1 regression should be available from its own experiment file."""
    coefficients = {
        (0, 0): 1.0,
        (1, 0): 2.0,
        (0, 2): -0.5,
    }
    x_values, y_values = generate_polynomial_data(
        n_samples=120,
        noise=0.0,
        random_state=42,
        coefficients=coefficients,
    )
    csv_path = tmp_path / "dataset.csv"
    save_dataset_to_csv(x_values, y_values, csv_path)

    polynomial = fit_l1_polynomial_from_csv(
        csv_path=csv_path,
        degree=2,
        alpha=0.0001,
    )

    assert polynomial.startswith("y =")
    assert "x1" in polynomial


def test_run_l1_l2_regression_from_csv_returns_both_polynomials(
    tmp_path: Path,
) -> None:
    """The experiment helper should return both L1 and L2 polynomial strings."""
    coefficients = {
        (0, 0): 1.0,
        (1, 0): 2.0,
        (0, 2): -0.5,
    }
    x_values, y_values = generate_polynomial_data(
        n_samples=120,
        noise=0.0,
        random_state=42,
        coefficients=coefficients,
    )
    csv_path = tmp_path / "dataset.csv"
    save_dataset_to_csv(x_values, y_values, csv_path)

    polynomials = run_l1_l2_regression_from_csv(
        csv_path=csv_path,
        degree=2,
        l1_alpha=0.0001,
        l2_alpha=0.001,
    )

    assert set(polynomials) == {"l1", "l2"}
    assert polynomials["l1"].startswith("y =")
    assert polynomials["l2"].startswith("y =")


def test_run_regression_comparison_from_csv_returns_baseline_l1_and_l2(
    tmp_path: Path,
) -> None:
    """The comparison helper should include no regularization, L1, and L2."""
    coefficients = {
        (0, 0): 1.0,
        (1, 0): 2.0,
        (0, 2): -0.5,
    }
    x_values, y_values = generate_polynomial_data(
        n_samples=120,
        noise=0.0,
        random_state=42,
        coefficients=coefficients,
    )
    csv_path = tmp_path / "dataset.csv"
    save_dataset_to_csv(x_values, y_values, csv_path)

    polynomials = run_regression_comparison_from_csv(
        csv_path=csv_path,
        degree=2,
        l1_alpha=0.0001,
        l2_alpha=0.001,
    )

    assert set(polynomials) == {
        "none", "l1", "l2", "elastic_net", "bayesian_ridge", "ard", "huber",
    }
    assert polynomials["none"].startswith("y =")
    assert polynomials["l1"].startswith("y =")
    assert polynomials["l2"].startswith("y =")


def test_run_experiment_and_summarize_results(tmp_path: Path) -> None:
    """run_experiment should support CSV-based L1/L2 comparisons."""
    coefficients = {
        (0, 0): 1.0,
        (1, 0): 2.0,
        (0, 2): -0.5,
    }
    x_values, y_values = generate_polynomial_data(
        n_samples=120,
        noise=0.0,
        random_state=42,
        coefficients=coefficients,
    )
    csv_path = tmp_path / "dataset.csv"
    save_dataset_to_csv(x_values, y_values, csv_path)

    results = run_experiment(
        {
            "csv_path": csv_path,
            "degree": 2,
            "l1_alpha": 0.0001,
            "l2_alpha": 0.001,
        }
    )
    summary = summarize_results(results)

    assert results["degree"] == 2
    assert "No regularization polynomial:" in summary
    assert "L1 polynomial:" in summary
    assert "L2 polynomial:" in summary


def test_find_best_regularized_polynomial_from_csv_selects_settings(
    tmp_path: Path,
) -> None:
    """Automatic search should choose degree, alpha, and regularization."""
    coefficients = {
        (0, 0): 1.0,
        (1, 0): 2.0,
        (0, 2): -0.5,
    }
    x_values, y_values = generate_polynomial_data(
        n_samples=160,
        noise=0.05,
        random_state=42,
        coefficients=coefficients,
    )
    csv_path = tmp_path / "dataset.csv"
    save_dataset_to_csv(x_values, y_values, csv_path)

    results = find_best_regularized_polynomial_from_csv(csv_path)
    best = results["best"]

    assert best["regularization"] in {
        "none", "l1", "l2", "elastic_net", "bayesian_ridge", "ard", "huber",
    }
    assert 1 <= best["degree"] <= 8
    assert best["alpha"] is None or best["alpha"] >= 0
    assert best["validation_mse"] >= 0
    assert best["polynomial"].startswith("y =")
    assert results["candidates"][0]["validation_mse"] <= results["candidates"][-1][
        "validation_mse"
    ]


def test_run_experiment_can_auto_select_from_csv_only(tmp_path: Path) -> None:
    """run_experiment should support a config whose only required input is CSV."""
    coefficients = {
        (0, 0): 1.0,
        (1, 0): 2.0,
        (0, 2): -0.5,
    }
    x_values, y_values = generate_polynomial_data(
        n_samples=160,
        noise=0.05,
        random_state=42,
        coefficients=coefficients,
    )
    csv_path = tmp_path / "dataset.csv"
    save_dataset_to_csv(x_values, y_values, csv_path)

    results = run_experiment({"csv_path": csv_path})
    summary = summarize_results(results)

    assert "best" in results
    assert "Best degree:" in summary
    assert "Best alpha:" in summary
    assert "Polynomial:" in summary


def test_fit_regularized_polynomial_from_csv_rejects_invalid_settings(
    tmp_path: Path,
) -> None:
    """Invalid experiment settings should fail with clear errors."""
    csv_path = tmp_path / "dataset.csv"
    csv_path.write_text("x1,y\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="regularization"):
        fit_regularized_polynomial_from_csv(
            csv_path=csv_path,
            regularization="elastic",
            degree=2,
        )

    with pytest.raises(ValueError, match="degree"):
        fit_regularized_polynomial_from_csv(
            csv_path=csv_path,
            regularization="l2",
            degree=0,
        )
