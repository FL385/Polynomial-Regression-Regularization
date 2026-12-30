"""Build and train polynomial regression pipelines on in-memory data."""

from __future__ import annotations

from typing import Any

from numpy.typing import ArrayLike
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline

from src.experiment.common import polynomial_preprocessors, validate_degree_alpha


def create_polynomial_regression(degree: int) -> Pipeline:
    """Create an unregularized polynomial pipeline with interaction terms."""
    validate_degree_alpha(degree, 0.0)
    features, scaler = polynomial_preprocessors(degree)
    return make_pipeline(features, scaler, LinearRegression())


def create_ridge_regression(degree: int, alpha: float = 1.0) -> Pipeline:
    """Create a polynomial pipeline with an L2 penalty on the scaled terms."""
    validate_degree_alpha(degree, alpha)
    features, scaler = polynomial_preprocessors(degree)
    return make_pipeline(features, scaler, Ridge(alpha=alpha))


def create_lasso_regression(degree: int, alpha: float = 0.01) -> Pipeline:
    """Create a polynomial pipeline with an L1 penalty on the scaled terms."""
    validate_degree_alpha(degree, alpha)
    features, scaler = polynomial_preprocessors(degree)
    return make_pipeline(features, scaler, Lasso(alpha=alpha, max_iter=50000))


def train_model(model: Any, x_train: ArrayLike, y_train: ArrayLike) -> Any:
    """Fit and return the model using only the supplied training rows.

    Pass a two-dimensional feature matrix with one row per target. The
    pipelines above learn term scales during fitting and reuse them when
    predicting from new rows in the original feature units.
    """
    model.fit(x_train, y_train)
    return model
