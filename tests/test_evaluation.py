"""Tests for comparing polynomials with noiseless ground truth."""

import numpy as np
import pytest

from src.data_generator import generate_polynomial_data, save_dataset_to_csv
from src.experiments import compare_polynomials, run_experiment


def test_known_errors_include_missing_and_extra_terms():
    true = {(0, 0): 1.0, (1, 1): 2.0}
    fitted = {(0, 0): 2.0, (2, 0): 3.0}
    result = compare_polynomials(fitted, true, np.array([[0, 0], [1, 1]]))
    assert result["coefficient_differences"] == {
        (0, 0): 1.0, (1, 1): -2.0, (2, 0): 3.0,
    }
    assert result["coefficient_l2"] == pytest.approx(np.sqrt(14))
    assert result["relative_coefficient_l2"] == pytest.approx(np.sqrt(14 / 5))
    assert result["function_mse"] == pytest.approx(2.5)
    assert result["function_rmse"] == pytest.approx(np.sqrt(2.5))
    assert result["function_mae"] == pytest.approx(1.5)
    assert result["function_max_absolute_error"] == pytest.approx(2)


def test_large_shared_intercept_does_not_hide_a_slope_error():
    fitted = {(0,): 1e16, (1,): 1.0}
    true = {(0,): 1e16}
    result = compare_polynomials(fitted, true, np.array([[-1.0], [1.0]]))
    assert result["function_mse"] == 1.0
    assert result["function_rmse"] == 1.0
    assert result["function_mae"] == 1.0
    assert result["function_max_absolute_error"] == 1.0


def test_identical_polynomials_have_zero_error_regardless_of_term_order():
    fitted = {(0,): 1e16, (1,): 1.0, (2,): -1e16}
    true = {(0,): 1e16, (2,): -1e16, (1,): 1.0}
    result = compare_polynomials(fitted, true, np.array([[-1.0], [1.0]]))
    assert result["function_max_absolute_error"] == 0.0


def test_small_term_survives_cancellation_of_large_terms():
    # At x=1 the fitted terms cancel. Rounding the slope difference first
    # would lose the true slope of 1.
    fitted = {(0,): -1e16, (1,): 1e16}
    result = compare_polynomials(fitted, {(1,): 1.0}, np.array([[1.0]]))
    assert result["function_rmse"] == 1.0


@pytest.mark.parametrize("number", [float, np.float64])
def test_finite_errors_when_coefficient_difference_overflows(number):
    with np.errstate(over="raise", invalid="raise"):
        result = compare_polynomials(
            {(1,): number(1e308)}, {(1,): number(-1e308)}, np.array([[0.25]]),
        )
    assert result["coefficient_differences"][(1,)] == np.inf
    assert result["coefficient_l2"] == np.inf
    assert result["relative_coefficient_l2"] == pytest.approx(2.0)
    assert result["function_rmse"] == pytest.approx(5e307)


@pytest.mark.parametrize("truth, fitted, absolute, relative", [
    (1.6e308, 8e307, np.sqrt(2) * 8e307, 0.5),  # Only the true norm overflows.
    (1.6e308, 0.0, np.inf, 1.0),                # Both norms overflow.
    (8e307, -8e307, np.inf, 2.0),              # Only the error norm overflows.
])
def test_relative_error_survives_overflowing_norms(truth, fitted, absolute, relative):
    with np.errstate(over="raise", invalid="raise"):
        result = compare_polynomials(
            {(1,): fitted, (2,): fitted}, {(1,): truth, (2,): truth}, np.zeros((1, 1)),
        )
    assert result["coefficient_l2"] == pytest.approx(absolute)
    assert result["relative_coefficient_l2"] == pytest.approx(relative)


def test_relative_error_for_subnormal_coefficients():
    tiny = np.finfo(float).smallest_subnormal
    result = compare_polynomials(
        {(1,): tiny}, {(1,): tiny, (2,): tiny}, np.zeros((1, 1)),
    )
    assert result["relative_coefficient_l2"] == pytest.approx(1 / np.sqrt(2))


def test_relative_error_preserves_one_ulp_difference_in_large_coefficients():
    truth = {(1,): 1e308, (2,): 7e307}
    fitted = {(1,): 1e308, (2,): np.nextafter(7e307, np.inf)}
    result = compare_polynomials(fitted, truth, np.zeros((1, 1)))
    expected = np.spacing(7e307) / np.hypot(1e308, 7e307)
    assert result["relative_coefficient_l2"] == pytest.approx(expected, rel=1e-12, abs=0)


def test_integer_difference_is_taken_before_rounding_to_float():
    slope = 10**16
    result = compare_polynomials({(1,): slope + 1}, {(1,): slope}, np.zeros((1, 1)))
    assert result["coefficient_l2"] == 1
    assert result["relative_coefficient_l2"] == pytest.approx(1e-16, abs=0)


def test_relative_error_itself_can_exceed_float_range():
    result = compare_polynomials({(1,): 1e308}, {(1,): 1e-308}, np.zeros((1, 1)))
    assert result["relative_coefficient_l2"] == np.inf


def test_large_terms_can_cancel_after_an_intermediate_sum_overflows():
    fitted = {(0,): 1e308, (1,): 1e308, (2,): -1e308}
    result = compare_polynomials(fitted, {(0,): 0.0}, np.array([[1.0]]))
    assert result["function_rmse"] == pytest.approx(1e308)


@pytest.mark.parametrize("fitted, true", [({}, {(0,): 1.0}), ({(0,): 1.0}, {})])
def test_each_polynomial_must_contain_at_least_one_term(fitted, true):
    with pytest.raises(ValueError, match="at least one term"):
        compare_polynomials(fitted, true, np.zeros((2, 1)))


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_coefficient_errors_remain_accurate_at_extreme_scales(scale):
    """Representable norms must not underflow or overflow while squaring."""
    true = {(1,): 3 * scale, (2,): 4 * scale}
    fitted = {(1,): 6 * scale, (2,): 8 * scale}
    result = compare_polynomials(fitted, true, np.zeros((2, 1)))
    assert result["coefficient_l2"] == pytest.approx(5 * scale, rel=1e-12, abs=0)
    assert result["relative_coefficient_l2"] == pytest.approx(1.0)
    assert result["function_mse"] == 0


@pytest.mark.parametrize("scale", [1e-200, 1e154, 1e200, 1e308])
def test_function_errors_remain_accurate_at_extreme_scales(scale):
    """RMSE and MAE remain finite even when MSE cannot be represented."""
    with np.errstate(over="raise", invalid="raise"):
        result = compare_polynomials(
            {(1,): scale}, {(0,): 0.0}, np.array([[-1.0], [0.0], [1.0]]),
        )
    assert result["function_rmse"] == pytest.approx(
        np.sqrt(2 / 3) * scale, rel=1e-12, abs=0,
    )
    assert result["function_mae"] == pytest.approx(
        (2 / 3) * scale, rel=1e-12, abs=0,
    )
    expected_mse = ((2 / 3) * scale) * scale
    assert result["function_mse"] == pytest.approx(expected_mse, rel=1e-12, abs=0)
    assert result["function_max_absolute_error"] == scale


def test_zero_high_degree_terms_do_not_break_ground_truth_comparison():
    true = {(0,): 2.0, (1,): 1e-200}
    fitted = {**true, (2,): 0.0}
    with np.errstate(over="raise", invalid="raise"):
        result = compare_polynomials(fitted, true, np.array([[-1e200], [1e200]]))
    assert result["function_mse"] == 0
    assert result["coefficient_l2"] == 0


def test_zero_truth_has_no_relative_coefficient_error():
    result = compare_polynomials({(0,): 2.0}, {(0,): 0.0}, np.zeros((2, 1)))
    assert result["relative_coefficient_l2"] is None
    assert result["function_rmse"] == 2


@pytest.mark.parametrize("points", [np.empty((0, 1)), np.array([[np.nan]])])
def test_invalid_evaluation_points(points):
    with pytest.raises(ValueError):
        compare_polynomials({(0,): 0.0}, {(0,): 0.0}, points)


def test_mismatched_variables_are_rejected():
    with pytest.raises(ValueError, match="shape"):
        compare_polynomials({(0, 0): 1.0}, {(0,): 1.0}, np.zeros((2, 1)))


@pytest.mark.parametrize("automatic", [False, True])
def test_experiment_compares_with_truth_on_independent_points(tmp_path, automatic):
    true = {(0,): 1.0, (1,): 2.0, (2,): -0.5}
    x, y = generate_polynomial_data(80, noise=0, random_state=42, coefficients=true)
    path = tmp_path / "data.csv"
    save_dataset_to_csv(x, y, path)
    points = np.linspace(-3, 3, 51).reshape(-1, 1)
    config = {"csv_path": path, "true_coefficients": true, "x_evaluation": points}
    if not automatic:
        config["degree"] = 2
    result = run_experiment(config)
    if automatic:
        deviation = result["best"]["deviation"]
        assert (2,) in result["best"]["coefficients"]
    else:
        assert set(result["deviations"]) == {
            "none", "l1", "l2", "elastic_net", "bayesian_ridge", "ard", "huber",
        }
        deviation = result["deviations"]["none"]
    tolerance = 1e-7 if automatic else 1e-10
    assert deviation["function_rmse"] < tolerance
    assert deviation["coefficient_l2"] < tolerance
    assert deviation["n_evaluation_samples"] == 51


def test_truth_requires_explicit_evaluation_points():
    with pytest.raises(ValueError, match="x_evaluation"):
        run_experiment({"csv_path": "unused.csv", "true_coefficients": {(0,): 0.0}})
