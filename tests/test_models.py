"""Check that reusable pipelines agree with the polynomial experiments."""

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from src.data_generator import evaluate_polynomial
from src.experiment.methods import FITTERS
from src.models import (
    create_lasso_regression,
    create_polynomial_regression,
    create_ridge_regression,
    train_model,
)


@pytest.mark.parametrize("create,method,parameters", [
    (create_polynomial_regression, "none", {}),
    (create_lasso_regression, "l1", {"alpha": 0.15}),
    (create_ridge_regression, "l2", {"alpha": 4.0}),
])
def test_pipeline_predicts_on_raw_held_out_rows(create, method, parameters):
    """Exercise interactions and regularization with unequal feature scales."""
    rng = np.random.default_rng(17)
    x = rng.normal(size=(80, 2)) * [0.01, 100.0]
    truth = {(0, 0): 1.5, (1, 0): 80, (0, 1): -0.02, (1, 1): 3}
    y = evaluate_polynomial(x, truth)
    held_out = rng.normal(size=(12, 2)) * [0.01, 100.0]

    pipeline = create(degree=2, **parameters)
    assert isinstance(pipeline, Pipeline)
    trained = train_model(pipeline, x, y)
    assert trained is pipeline

    model, features, _ = FITTERS[method](x, y, ["x1", "x2"], 2, **parameters)
    expected = model.predict(features.transform(held_out))
    predictions = trained.predict(held_out)
    np.testing.assert_allclose(predictions, expected, atol=1e-10)
    if method == "none":
        np.testing.assert_allclose(predictions, evaluate_polynomial(held_out, truth), atol=1e-10)


@pytest.mark.parametrize("create", [
    create_polynomial_regression, create_lasso_regression, create_ridge_regression,
])
@pytest.mark.parametrize("degree", [0, True, 1.5])
def test_invalid_degree_is_rejected(create, degree):
    with pytest.raises(ValueError, match="degree"):
        create(degree=degree)


@pytest.mark.parametrize("create", [create_lasso_regression, create_ridge_regression])
@pytest.mark.parametrize("alpha", [-1.0, np.inf, np.nan])
def test_invalid_alpha_is_rejected(create, alpha):
    with pytest.raises(ValueError, match="alpha"):
        create(degree=2, alpha=alpha)
