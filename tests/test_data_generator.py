"""Tests for synthetic polynomial data generation."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_generator import (
    evaluate_polynomial,
    generate_polynomial_data,
    generate_polynomial_data_from_input,
    generate_random_coefficients,
    generate_random_polynomial_data,
    parse_coefficient_input,
    save_dataset_to_csv,
    true_quadratic_function,
)


@pytest.mark.parametrize("noise", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("generator,kwargs", [
    (generate_polynomial_data, {}),
    (generate_polynomial_data_from_input, {"input_text": "1;(0)=1;(1)=2"}),
    (generate_random_polynomial_data, {"n_features": 1, "degree": 1}),
])
def test_data_generators_reject_nonfinite_noise(generator, kwargs, noise) -> None:
    """Invalid noise must not create noiseless or non-finite datasets."""
    with pytest.raises(ValueError, match="noise"):
        generator(n_samples=5, noise=noise, random_state=42, **kwargs)


def test_generate_polynomial_data_shapes() -> None:
    """Generated features and targets should have predictable shapes."""
    x_values, y_values = generate_polynomial_data(n_samples=25, random_state=42)

    assert x_values.shape == (25, 3)
    assert y_values.shape == (25,)


def test_generate_polynomial_data_is_reproducible() -> None:
    """The same random seed should produce the same dataset."""
    first_x, first_y = generate_polynomial_data(n_samples=10, random_state=42)
    second_x, second_y = generate_polynomial_data(n_samples=10, random_state=42)

    np.testing.assert_allclose(first_x, second_x)
    np.testing.assert_allclose(first_y, second_y)


def test_generate_polynomial_data_without_noise_matches_true_function() -> None:
    """Noiseless targets should match the fixed quadratic function."""
    x_values, y_values = generate_polynomial_data(
        n_samples=10,
        noise=0.0,
        random_state=42,
    )

    np.testing.assert_allclose(y_values, true_quadratic_function(x_values))


def test_evaluate_polynomial_uses_custom_coefficients() -> None:
    """Custom coefficients should define the generated relationship."""
    coefficients = {
        (0, 0): 2.0,
        (1, 0): 3.0,
        (0, 1): -1.0,
        (1, 1): 0.5,
    }
    x_values = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    np.testing.assert_allclose(
        evaluate_polynomial(x_values, coefficients),
        np.array([4.0, 13.0]),
    )


@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_zero_terms_do_not_evaluate_overflowing_powers(zero) -> None:
    """Zero square and interaction terms must not corrupt finite predictions."""
    coefficients = {
        (0, 0): 2.0, (1, 0): 1e-200, (2, 0): zero, (1, 1): zero,
    }
    points = np.array([[1e200, 1e200], [-1e200, 1e200]])
    with np.errstate(over="raise", invalid="raise"):
        values = evaluate_polynomial(points, coefficients)
    np.testing.assert_allclose(values, [3.0, 1.0])


def test_zero_terms_keep_generated_targets_finite() -> None:
    coefficients = {(0,): 2.0, (1,): 1e-200, (2,): 0.0}
    with np.errstate(over="raise", invalid="raise"):
        x_values, y_values = generate_polynomial_data(
            n_samples=8, noise=0, random_state=42,
            feature_range=(-1e200, 1e200), coefficients=coefficients,
        )
    np.testing.assert_allclose(y_values, 2 + 1e-200 * x_values[:, 0])


def test_generate_polynomial_data_accepts_custom_coefficients() -> None:
    """Generated data should support arbitrary feature counts and coefficients."""
    coefficients = {
        (0, 0): 1.0,
        (1, 0): 2.0,
        (0, 2): -0.5,
    }
    x_values, y_values = generate_polynomial_data(
        n_samples=12,
        noise=0.0,
        random_state=42,
        coefficients=coefficients,
    )

    assert x_values.shape == (12, 2)
    np.testing.assert_allclose(y_values, evaluate_polynomial(x_values, coefficients))


def test_parse_coefficient_input_accepts_requested_format() -> None:
    """Coefficient input strings should parse into exponent tuples."""
    input_text = "3;(0,0,0)=1.5;(1,0,0)=-0.8;(0,2,1)=0.25"

    assert parse_coefficient_input(input_text) == {
        (0, 0, 0): 1.5,
        (1, 0, 0): -0.8,
        (0, 2, 1): 0.25,
    }


def test_generate_polynomial_data_from_input_returns_parsed_coefficients() -> None:
    """Input-based generation should reuse the parsed coefficient map."""
    input_text = "2;(0,0)=1;(1,0)=2;(0,2)=-0.5"
    x_values, y_values, coefficients = generate_polynomial_data_from_input(
        input_text,
        n_samples=12,
        noise=0.0,
        random_state=42,
    )

    assert x_values.shape == (12, 2)
    np.testing.assert_allclose(y_values, evaluate_polynomial(x_values, coefficients))


def test_generate_random_coefficients_is_reproducible() -> None:
    """Random coefficient generation should be reproducible with a seed."""
    first = generate_random_coefficients(n_features=2, degree=2, random_state=42)
    second = generate_random_coefficients(n_features=2, degree=2, random_state=42)

    assert first == second
    assert len(first) == 6
    assert all(sum(exponents) <= 2 for exponents in first)


@pytest.mark.parametrize("include_bias", [True, False])
def test_random_coefficients_preserve_seeded_term_order(include_bias) -> None:
    """Changing term enumeration must preserve existing seeded experiments."""
    expected_terms = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0)]
    if not include_bias:
        expected_terms = expected_terms[1:]
    coefficients = generate_random_coefficients(
        2, 2, random_state=42, include_bias=include_bias,
    )
    assert list(coefficients) == expected_terms
    expected_values = np.random.default_rng(42).uniform(-1, 1, len(expected_terms))
    np.testing.assert_array_equal(list(coefficients.values()), expected_values)


@pytest.mark.parametrize("include_bias", [True, False])
def test_high_dimensional_quadratic_includes_squares_and_interactions(include_bias):
    """Twenty features need only 231 quadratic terms, including the constant."""
    x_values, y_values, coefficients = generate_random_polynomial_data(
        n_samples=8, n_features=20, degree=2, noise=0, random_state=42,
        include_bias=include_bias,
    )
    assert x_values.shape == (8, 20)
    assert len(coefficients) == (231 if include_bias else 230)
    assert ((0,) * 20 in coefficients) == include_bias
    assert (2,) + (0,) * 19 in coefficients
    assert (1,) + (0,) * 18 + (1,) in coefficients
    assert all(len(term) == 20 and sum(term) <= 2 for term in coefficients)
    np.testing.assert_allclose(y_values, evaluate_polynomial(x_values, coefficients))


def test_generate_random_polynomial_data_returns_coefficients() -> None:
    """Random polynomial datasets should include the generated coefficients."""
    x_values, y_values, coefficients = generate_random_polynomial_data(
        n_samples=8,
        n_features=4,
        degree=2,
        noise=0.0,
        random_state=42,
    )

    assert x_values.shape == (8, 4)
    np.testing.assert_allclose(y_values, evaluate_polynomial(x_values, coefficients))


def test_seeded_features_do_not_repeat_the_coefficient_sequence() -> None:
    """Use the same range for all six coefficients and six feature values."""
    x, _, coefficients = generate_random_polynomial_data(
        n_samples=3, n_features=2, degree=2, random_state=42,
        feature_range=(-1, 1), coefficient_range=(-1, 1),
    )
    assert coefficients == generate_random_coefficients(2, 2, random_state=42)
    assert not np.array_equal(x.ravel(), list(coefficients.values()))


def test_seeded_random_data_repeats_with_noise_and_keeps_features_across_degrees() -> None:
    settings = dict(n_samples=12, n_features=2, noise=0.2, random_state=42)
    x, y, coefficients = generate_random_polynomial_data(degree=2, **settings)
    repeat_x, repeat_y, repeat_coefficients = generate_random_polynomial_data(
        degree=2, **settings,
    )
    assert repeat_coefficients == coefficients
    np.testing.assert_array_equal(repeat_x, x)
    np.testing.assert_array_equal(repeat_y, y)
    noise = y - evaluate_polynomial(x, coefficients)
    assert np.any(noise)

    cubic_x, cubic_y, cubic = generate_random_polynomial_data(degree=3, **settings)
    np.testing.assert_array_equal(cubic_x, x)
    np.testing.assert_allclose(cubic_y - evaluate_polynomial(cubic_x, cubic), noise, atol=1e-13)


def test_save_dataset_to_csv_writes_expected_columns(tmp_path) -> None:
    """Generated datasets should save in the CSV format experiments read."""
    x_values = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_values = np.array([5.0, 6.0])
    csv_path = tmp_path / "dataset.csv"

    save_dataset_to_csv(x_values, y_values, csv_path)

    assert csv_path.read_text(encoding="utf-8").splitlines() == [
        "x1,x2,y",
        "1.0,2.0,5.0",
        "3.0,4.0,6.0",
    ]


def test_true_quadratic_function_known_value() -> None:
    """The fixed equation should be easy to verify at a simple point."""
    x_values = np.array([[1.0, 2.0, 3.0]])

    np.testing.assert_allclose(true_quadratic_function(x_values), np.array([7.2]))


def test_generate_polynomial_data_rejects_invalid_arguments() -> None:
    """Invalid generator settings should fail with clear errors."""
    with pytest.raises(ValueError, match="n_samples"):
        generate_polynomial_data(n_samples=0)

    with pytest.raises(ValueError, match="noise"):
        generate_polynomial_data(noise=-1.0)

    with pytest.raises(ValueError, match="feature_range"):
        generate_polynomial_data(feature_range=(1.0, 1.0))

    with pytest.raises(ValueError, match="same row count"):
        save_dataset_to_csv(np.array([[1.0, 2.0]]), np.array([1.0, 2.0]), "bad.csv")


def test_evaluate_polynomial_rejects_invalid_coefficients() -> None:
    """Invalid custom coefficient maps should fail with clear errors."""
    x_values = np.array([[1.0, 2.0]])

    with pytest.raises(ValueError, match="at least one term"):
        evaluate_polynomial(x_values, {})

    with pytest.raises(ValueError, match="same length"):
        evaluate_polynomial(x_values, {(1,): 1.0, (0, 1): 2.0})

    with pytest.raises(ValueError, match="non-negative integers"):
        evaluate_polynomial(x_values, {(-1, 0): 1.0})


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("operation", ["evaluate", "generate"])
def test_nonfinite_polynomial_coefficients_are_rejected(value, operation) -> None:
    """Invalid ground truth must not silently create non-finite target values."""
    coefficients = {(0,): value}
    with pytest.raises(ValueError, match="coefficients must contain only finite"):
        if operation == "evaluate":
            evaluate_polynomial(np.zeros((3, 1)), coefficients)
        else:
            generate_polynomial_data(n_samples=3, noise=0, coefficients=coefficients)


@pytest.mark.parametrize("value", ["1e999", "-1e999"])
def test_coefficient_input_rejects_values_that_overflow_float(value) -> None:
    """A syntactically numeric coefficient must still be finite after parsing."""
    with pytest.raises(ValueError, match="coefficients must contain only finite"):
        parse_coefficient_input(f"1;(0)={value}")


def test_parse_coefficient_input_rejects_invalid_input() -> None:
    """Invalid input strings should fail with clear errors."""
    with pytest.raises(ValueError, match="feature count"):
        parse_coefficient_input("(0,0)=1")

    with pytest.raises(ValueError, match="number of variables"):
        parse_coefficient_input("0;(0)=1")

    with pytest.raises(ValueError, match="positive integer"):
        parse_coefficient_input("n=2;(0,0)=1")

    with pytest.raises(ValueError, match="tuple length"):
        parse_coefficient_input("2;(1)=1")

    with pytest.raises(ValueError, match="invalid coefficient term"):
        parse_coefficient_input("2;(1,0):1")
