"""End-to-end checks for held-out predictions and automatic model selection."""

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data_generator import evaluate_polynomial, save_dataset_to_csv
from src.experiment.methods import FITTERS, PARAMETER_GRIDS
from src.experiments import (
    find_best_regularized_polynomial_from_csv, run_experiment, summarize_results,
)


def test_uneven_folds_match_independent_ridge_pipeline(tmp_path):
    """Fit scaling inside each fold, weight each row equally, then refit on all rows."""
    x = np.array([-5, -3, -2, -1, 0, 1, 2, 3, 4, 6, 20]).reshape(-1, 1)
    y = np.array([7, 3, 2, 1, 0, 2, 1, 5, 6, 10, 19], dtype=float)
    path = tmp_path / "uneven.csv"
    save_dataset_to_csv(x, y, path)
    result = find_best_regularized_polynomial_from_csv(
        path, cv_folds=3, random_state=17, methods=["l2"], degrees=[2],
    )
    validation = result["validation"]
    assert validation["strategy"] == "kfold"
    assert validation["row_indices"] == list(range(len(y)))
    np.testing.assert_array_equal(validation["observed"], y)
    folds = list(KFold(3, shuffle=True, random_state=17).split(x))
    for number, (_, held_out) in enumerate(folds, start=1):
        assert np.all(np.asarray(validation["fold_ids"])[held_out] == number)

    best = result["best"]
    assert len(result["candidates"]) > 1
    winner = min(result["candidates"], key=lambda item: item["validation_mse"])
    assert best["alpha"] == winner["alpha"]
    assert best["validation_mse"] == winner["validation_mse"]
    for candidate in result["candidates"]:
        pipeline = make_pipeline(
            PolynomialFeatures(2, include_bias=False),
            StandardScaler(with_mean=False),
            Ridge(alpha=candidate["alpha"]),
        )
        predictions = cross_val_predict(pipeline, x, y, cv=folds)
        errors = (predictions - y) ** 2
        fold_mse = [errors[held_out].mean() for _, held_out in folds]
        np.testing.assert_allclose(candidate["fold_mse"], fold_mse)
        assert candidate["validation_mse"] == pytest.approx(errors.mean())
        assert candidate["validation_rmse"] == pytest.approx(np.sqrt(errors.mean()))
        if candidate["alpha"] == best["alpha"]:
            np.testing.assert_allclose(validation["predicted"], predictions)
            np.testing.assert_allclose(best["fold_mse"], fold_mse)
            full_predictions = pipeline.fit(x, y).predict(x)
            np.testing.assert_allclose(
                evaluate_polynomial(x, best["coefficients"]), full_predictions,
            )


def test_search_options_reach_runner_and_control_the_split(tmp_path):
    path = tmp_path / "custom.csv"
    rows = [f"{x},{x ** 2 + 2}" for x in range(-8, 9)]
    path.write_text("x,response\n" + "\n".join(rows), encoding="utf-8")
    config = {
        "csv_path": path, "target_column": "response", "cv_folds": 4,
        "methods": ["none", "bayesian_ridge"], "degrees": [1, 2], "random_state": 3,
    }
    result = run_experiment(config)
    assert {(c["regularization"], c["degree"]) for c in result["candidates"]} == {
        ("none", 1), ("none", 2), ("bayesian_ridge", 1), ("bayesian_ridge", 2),
    }
    assert result["best"]["degree"] == 2
    assert "4-fold cross-validation (17 validation rows, seed 3)" in summarize_results(result)
    assert result["validation"] == run_experiment(config)["validation"]
    other = run_experiment({**config, "random_state": 4})
    assert result["validation"]["fold_ids"] != other["validation"]["fold_ids"]


def test_default_holdout_preserves_seed_and_validation_rows(tmp_path):
    x = np.arange(12, dtype=float)
    y = x ** 2
    path = tmp_path / "holdout.csv"
    save_dataset_to_csv(x[:, None], y, path)
    result = find_best_regularized_polynomial_from_csv(path, methods=["none"], degrees=[1])
    validation = result["validation"]
    assert validation["strategy"] == "holdout"
    indices = np.random.default_rng(42).permutation(len(x))
    rows = validation["row_indices"]
    assert sorted(rows) == sorted(indices[:3])
    train = indices[3:]
    line = np.polyfit(x[train], y[train], deg=1)
    np.testing.assert_array_equal(validation["observed"], y[rows])
    np.testing.assert_allclose(validation["predicted"], np.polyval(line, x[rows]))


@pytest.mark.parametrize("cv_folds", [None, 4])
@pytest.mark.parametrize("scale", [1e-180, 1e-12, 1.0, 1e8])
def test_rescaling_noiseless_target_preserves_quadratic(tmp_path, cv_folds, scale):
    """A small error in target units can still be a very poor linear fit."""
    path = tmp_path / "quadratic.csv"
    x = np.linspace(-1, 1, 40)
    save_dataset_to_csv(x[:, None], scale * x**2, path)
    result = find_best_regularized_polynomial_from_csv(
        path, methods=["none"], degrees=[1, 2, 3], cv_folds=cv_folds,
    )
    best = result["best"]
    assert best["degree"] == 2
    assert best["coefficients"][(2,)] == pytest.approx(scale, rel=1e-10, abs=0)
    assert "x1^2" in best["polynomial"]
    # Even if every MSE rounds to zero, the poor linear fit must rank last.
    linear = result["candidates"][-1]
    assert linear["degree"] == 1
    assert linear["validation_rmse"] > 0.1 * scale
    assert best["validation_rmse"] < 1e-12 * scale
    assert f"Validation RMSE: {best['validation_rmse']}" in summarize_results(result)


@pytest.mark.parametrize("cubic_weight, expected_degree", [(1e-12, 2), (1e-10, 3)])
def test_mse_underflow_preserves_the_simplicity_tie_rule(tmp_path, cubic_weight, expected_degree):
    """Prefer the quadratic only when the cubic improvement is within tolerance."""
    path = tmp_path / "tiny_cubic.csv"
    x = np.linspace(-1, 1, 40)
    save_dataset_to_csv(x[:, None], 1e-180 * (x**2 + cubic_weight * x**3), path)
    result = find_best_regularized_polynomial_from_csv(
        path, methods=["none"], degrees=[2, 3],
    )
    cubic, quadratic = result["candidates"]
    assert cubic["degree"] == 3
    assert cubic["validation_mse"] == quadratic["validation_mse"] == 0
    assert cubic["validation_rmse"] < quadratic["validation_rmse"]
    assert result["best"]["degree"] == expected_degree


@pytest.mark.parametrize("options,match", [
    ({"cv_folds": 1}, "cv_folds"),
    ({"cv_folds": 4}, "cv_folds"),
    ({"cv_folds": 2.5}, "cv_folds"),
    ({"random_state": True}, "random_state"),
    ({"degrees": []}, "degree"),
    ({"degrees": [True]}, "degree"),
    ({"methods": ["unknown"]}, "methods"),
    ({"methods": []}, "methods"),
    ({"degree": 1, "cv_folds": 2}, "degrees"),
])
def test_invalid_search_settings_are_rejected(tmp_path, options, match):
    path = tmp_path / "values.csv"
    path.write_text("x,y\n1,1\n2,4\n3,9\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        run_experiment({"csv_path": path, **options})


def test_one_failed_fold_excludes_entire_candidate(tmp_path, monkeypatch):
    """A partial score must never outrank a fully validated model."""
    path = tmp_path / "failure.csv"
    x = np.arange(12)
    save_dataset_to_csv(x[:, None], x**2, path)
    original_fit = FITTERS["none"]
    calls = []

    def fail_second_fold(x_train, y_train, columns, degree, **parameters):
        if degree == 2:
            calls.append(len(x_train))
            if len(calls) == 2:
                warnings.warn("did not converge", ConvergenceWarning)
        return original_fit(x_train, y_train, columns, degree, **parameters)

    monkeypatch.setitem(FITTERS, "none", fail_second_fold)
    result = find_best_regularized_polynomial_from_csv(
        path, methods=["none"], degrees=[1, 2], cv_folds=3,
    )
    assert result["best"]["degree"] == 1
    assert len(result["candidates"]) == 1
    failure, = result["failed_candidates"]
    assert failure["degree"] == 2
    assert failure["fold"] == 2
    assert "did not converge" in failure["reason"]


def test_huber_solver_failure_keeps_other_candidates_eligible(tmp_path, monkeypatch):
    path = tmp_path / "constant.csv"
    path.write_text("x,y\n0,1e10\n1,1e10\n2,1e10\n", encoding="utf-8")
    reason = "HuberRegressor convergence failed: l-BFGS-b solver terminated with ABNORMAL"

    # Reproduce the solver's exception independently of the installed SciPy version.
    def fail_huber(*args, **kwargs):
        raise ValueError(reason)

    monkeypatch.setitem(FITTERS, "huber", fail_huber)
    monkeypatch.setitem(PARAMETER_GRIDS, "huber", {"alpha": [0.01], "epsilon": [2.0]})
    result = find_best_regularized_polynomial_from_csv(
        path, methods=["huber", "none"], degrees=[2],
    )
    assert result["best"]["regularization"] == "none"
    assert result["best"]["validation_mse"] == 0
    failure, = result["failed_candidates"]
    assert failure["parameters"] == {"alpha": 0.01, "epsilon": 2.0}
    assert failure["fold"] == 1
    assert failure["reason"] == reason


def test_invalid_huber_parameters_still_raise(tmp_path, monkeypatch):
    path = tmp_path / "invalid.csv"
    path.write_text("x,y\n0,1\n1,2\n2,3\n", encoding="utf-8")
    monkeypatch.setitem(PARAMETER_GRIDS, "huber", {"epsilon": [0.5]})
    with pytest.raises(ValueError, match="epsilon"):
        find_best_regularized_polynomial_from_csv(path, methods=["none", "huber"], degrees=[1])


def test_nonconverged_refit_cannot_be_reported_as_final_model(tmp_path, monkeypatch):
    path = tmp_path / "refit.csv"
    x = np.arange(12)
    save_dataset_to_csv(x[:, None], x**2, path)
    original_fit = FITTERS["none"]

    def fail_on_full_data(x_train, *args, **kwargs):
        if len(x_train) == len(x):
            warnings.warn("did not converge", ConvergenceWarning)
        return original_fit(x_train, *args, **kwargs)

    monkeypatch.setitem(FITTERS, "none", fail_on_full_data)
    with pytest.raises(ValueError, match="full dataset"):
        find_best_regularized_polynomial_from_csv(
            path, methods=["none"], degrees=[2], cv_folds=3,
        )


def test_single_training_row_skips_only_unsupported_method(tmp_path):
    path = tmp_path / "two.csv"
    path.write_text("x,y\n1,1\n2,4\n", encoding="utf-8")
    result = run_experiment({
        "csv_path": path, "cv_folds": 2, "methods": ["ard", "none"], "degrees": [1],
    })
    assert result["best"]["regularization"] == "none"
    assert result["validation"]["predicted"] == [4, 1]
    assert {c["regularization"] for c in result["failed_candidates"]} == {"ard"}


@pytest.mark.parametrize("cv_folds", [None, 3])
def test_overflowing_degree_does_not_hide_valid_large_scale_fit(tmp_path, cv_folds):
    """An eighth power overflows, but the small linear slope matters at this scale."""
    t = np.linspace(-1, 1, 24)
    x = np.column_stack([1e40 * t, np.cos(5 * t)])
    path = tmp_path / "large.csv"
    save_dataset_to_csv(x, 2 + t - 0.5 * x[:, 1], path)

    result = find_best_regularized_polynomial_from_csv(
        path, methods=["none"], degrees=[1, 8], cv_folds=cv_folds,
    )
    best = result["best"]
    assert best["degree"] == 1
    assert best["validation_mse"] < 1e-25
    assert best["coefficients"][(1, 0)] == pytest.approx(1e-40, rel=1e-12, abs=0)
    assert "1e-40*x1" in best["polynomial"]
    assert "0.5*x2" in best["polynomial"]
    failure, = result["failed_candidates"]
    assert failure["degree"] == 8
    assert failure["fold"] == 1
    assert "overflow" in failure["reason"].lower()


def test_power_overflow_only_on_held_out_row(tmp_path):
    """Validation can encounter a larger input than any training row."""
    x = np.linspace(-1, 1, 24)
    held_out = np.random.default_rng(42).permutation(len(x))[0]
    x[held_out] = 1e40
    path = tmp_path / "outlier.csv"
    save_dataset_to_csv(x[:, None], x, path)
    result = find_best_regularized_polynomial_from_csv(
        path, methods=["none"], degrees=[8, 1],
    )
    assert result["best"]["degree"] == 1
    failure, = result["failed_candidates"]
    assert failure["degree"] == 8
    assert "overflow" in failure["reason"].lower()
