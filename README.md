# Polynomial Regression and Regularization

This project is a beginner-friendly demonstration of overfitting and
regularization with polynomial regression.

It compares:

- Unregularized polynomial regression
- Ridge regression
- Lasso regression
- Elastic Net regression
- Bayesian Ridge regression
- ARD regression
- Huber regression

The goal is educational clarity. Each module should stay small, readable, and
easy to review.

## Project Structure

```text
Polynomial-Regression-Regularization/
├── README.md
├── requirements.txt
├── src/
│   ├── data_generator.py
│   ├── models.py
│   ├── experiments.py
│   ├── experiment/
│   │   ├── no_regularization.py
│   │   ├── l1_regression.py
│   │   ├── l2_regression.py
│   │   ├── elastic_net_regression.py
│   │   ├── bayesian_ridge_regression.py
│   │   ├── ard_regression.py
│   │   ├── huber_regression.py
│   │   ├── methods.py
│   │   ├── evaluation.py
│   │   ├── auto_selection.py
│   │   ├── runner.py
│   │   └── common.py
│   └── plots.py
└── tests/
```

## Workflow

1. Generate a synthetic regression dataset.
2. Fit polynomial regression models with different degrees.
3. Select a model using a holdout or shuffled K-fold cross-validation.
4. Examine held-out residuals and compare the final fit with known ground truth.

## Data Generation

The data generator supports both the reference essay dataset and custom
polynomial datasets.
Random polynomial generation enumerates only terms within the total-degree
limit, including interactions, rather than testing every combination of powers.
This keeps low-degree experiments practical with many input features while
preserving term order and seeded coefficient values.
Polynomial evaluation skips exactly zero coefficients before computing powers,
so unused high-degree terms cannot introduce overflow or `NaN` into an otherwise
finite result. Small nonzero coefficients are still evaluated.
All supplied coefficients must be finite. This includes parsed numeric strings:
values such as `1e999` that become infinity are rejected before data generation.

`noise` is the Gaussian noise standard deviation and must be finite and
non-negative. Set it to `0` for noiseless targets; `NaN` and infinity are rejected.

Use the default reference relationship:

```python
from src.data_generator import generate_polynomial_data

x_values, y_values = generate_polynomial_data(
    n_samples=100,
    noise=0.1,
    random_state=42,
)
```

Use custom coefficients for any number of input variables:

```python
from src.data_generator import generate_polynomial_data

coefficients = {
    (0, 0): 1.0,
    (1, 0): 2.0,
    (0, 2): -0.5,
}

x_values, y_values = generate_polynomial_data(
    n_samples=100,
    noise=0.1,
    random_state=42,
    coefficients=coefficients,
)
```

Generate a random polynomial dataset and keep the coefficients:

```python
from src.data_generator import generate_random_polynomial_data

x_values, y_values, coefficients = generate_random_polynomial_data(
    n_samples=100,
    n_features=4,
    degree=2,
    random_state=42,
)
```

With a fixed seed, `generate_random_polynomial_data` draws the same coefficients
as `generate_random_coefficients`. A separate random stream supplies the features
and noise. Changing the degree alone therefore keeps the input rows and noise
draws fixed, which makes comparisons reproducible.

Earlier versions reused the coefficient draws as feature values. To reproduce
an older dataset, pass the original coefficients and seed directly to
`generate_polynomial_data` with the same sample count, feature range, and noise.

Use a compact coefficient input string:

```python
from src.data_generator import generate_polynomial_data_from_input

input_text = "2;(0,0)=1;(1,0)=2;(0,2)=-0.5"

x_values, y_values, coefficients = generate_polynomial_data_from_input(
    input_text,
    n_samples=100,
    noise=0.1,
    random_state=42,
)
```

The input format is:

```text
n;(e1,e2,...,en)=a;(e1,e2,...,en)=b;...
```

The first field `n` is a single positive integer. Here, `(e1,e2,...,en)` is
the exponent tuple for one polynomial term. For example, `(0,2)` means the term
using `x2^2`, and `(1,0)` means the term using `x1`.

Save generated data to CSV:

```python
from src.data_generator import generate_polynomial_data, save_dataset_to_csv

x_values, y_values = generate_polynomial_data(
    n_samples=100,
    noise=0.1,
    random_state=42,
)

save_dataset_to_csv(x_values, y_values, "dataset.csv")
```

## Fitting and Predicting With Arrays

Use a scikit-learn pipeline to train on a feature matrix and predict on new
rows. This example holds out the last 20 samples for evaluation.

```python
import numpy as np

from src.data_generator import generate_polynomial_data
from src.models import create_ridge_regression, train_model

x, y = generate_polynomial_data(n_samples=100, random_state=42)
model = create_ridge_regression(degree=2, alpha=1.0)
train_model(model, x[:80], y[:80])
predictions = model.predict(x[80:])
print("Test RMSE", np.sqrt(np.mean((predictions - y[80:]) ** 2)))
```

Use `create_polynomial_regression(degree=2)` for ordinary least squares or
`create_lasso_regression(degree=2, alpha=0.01)` for L1 regularization.
All three pipelines expand interactions and learn term scales from the
training rows. Pass raw features in the same column order to `predict`.
The final estimator's coefficients refer to scaled terms. The CSV experiments
below report equations in the original feature units.

## CSV Regression Experiments

Experiment helpers read generated datasets from CSV files. The expected CSV
format is:

```text
x1,x2,...,y
1.0,2.0,...,3.5
```

The `y` column is the target value, and all other columns are treated as input
features. All column names must be unique; duplicate feature or target names
are rejected before fitting to prevent silently overwriting data.
Each data row must have the same number of fields as the header; extra or
missing fields raise an error before fitting.

Run all seven polynomial regression methods from a CSV file:

```python
from src.experiments import run_regression_comparison_from_csv

polynomials = run_regression_comparison_from_csv(
    csv_path="dataset.csv",
    degree=2,
    l1_alpha=0.01,
    l2_alpha=1.0,
)

print(polynomials["none"])
print(polynomials["l1"])
print(polynomials["l2"])
print(polynomials["elastic_net"])
print(polynomials["bayesian_ridge"])
print(polynomials["ard"])
print(polynomials["huber"])
```

Each regression type is also available as a separate experiment file:

```python
from src.experiment.no_regularization import fit_no_regularization_polynomial_from_csv
from src.experiment.l1_regression import fit_l1_polynomial_from_csv
from src.experiment.l2_regression import fit_l2_polynomial_from_csv
from src.experiment.elastic_net_regression import fit_elastic_net_polynomial_from_csv
from src.experiment.bayesian_ridge_regression import fit_bayesian_ridge_polynomial_from_csv
from src.experiment.ard_regression import fit_ard_polynomial_from_csv
from src.experiment.huber_regression import fit_huber_polynomial_from_csv
```

The output is a readable fitted polynomial, such as:

```text
y = 1.02 + 1.98*x1 - 0.49*x2^2
```

Fixed-degree fits and automatic selection use the same display rule. Even a
small coefficient is shown when its term contributes appreciably on the
observed rows. For interaction terms, the rule uses the actual products
of the inputs in each row.

The regression degree must be a positive integer; floats, booleans, and strings
are rejected rather than converted to a different model setting.
For a fixed-degree comparison, supply a degree because polynomial regression first
expands the input features up to a chosen maximum degree. L1 and L2
regularization shrink or remove coefficients after that feature expansion; they
do not decide the maximum degree by themselves.

Automatically choose the regression type, degree, and regularization strength:

```python
from src.experiments import find_best_regularized_polynomial_from_csv

results = find_best_regularized_polynomial_from_csv("dataset.csv")

print(results["best"]["regularization"])
print(results["best"]["degree"])
print(results["best"]["alpha"])
print(results["best"]["polynomial"])
```

The target column defaults to `y`. For a different target, use
`find_best_regularized_polynomial_from_csv("dataset.csv", target_column="response")`
or `run_experiment({"csv_path": "dataset.csv", "target_column": "response"})`.
Every other CSV column is treated as an input feature, including a column named
`y` when a different target is selected.

This automatic search only requires the CSV file. It uses a deterministic
train/validation split and searches degrees from `1` to `8` for all seven
methods. Parameter grids are defined in `src/experiment/methods.py`:

| Method | Search parameters |
| --- | --- |
| Unregularized | No penalty; alpha `0` |
| L1 / L2 | Alpha from `1e-6` to `100`, in powers of ten |
| Elastic Net | Same alpha grid; `l1_ratio` of `0.1`, `0.5`, `0.9` |
| Bayesian Ridge | Default priors; noise and coefficient precisions estimated during fitting |
| ARD | `threshold_lambda` of `1000`, `10000`, `100000`; per-term precisions estimated during fitting |
| Huber | Alpha `0.0001`, `0.01`, `1`; epsilon `1.1`, `1.35`, `2` |

`best["parameters"]` contains the selected method's parameters. Bayesian Ridge
and ARD do not use the same alpha parameter as Ridge/Lasso, so their result
`alpha` is `None`. Automatic selection records convergence warnings, Huber
solver convergence failures, floating-point overflow during fitting or prediction,
and non-finite validation MSE in `failed_candidates`. Other candidates remain
eligible. Invalid model parameters still raise an error.

Each successful candidate reports `validation_mse` and `validation_rmse`.
Both use scaled residuals to avoid overflow when summing squares. RMSE is
computed directly in target units, so it can still distinguish fits when
several MSEs round to zero.

The search minimizes validation MSE and prefers a lower degree for numerical
ties. For validation targets spanning a range $R$, the relative tolerance is
$10^{-12}$ and the absolute tolerance is $(10^{-12}R)^2$. To check for a tie,
the search puts both RMSEs and $10^{-12}R$ on a common scale before squaring.
The default equation display also lowers its cutoff when all coefficients
are small.
All methods fit polynomial terms
scaled to unit standard deviation using only their training rows. Coefficients
and Bayesian covariance matrices are then restored to the original variable
units for predictions, equation output, and ground-truth evaluation. This
changes the regularization behavior of the earlier unscaled L1/L2 fits.

For fixed-degree comparisons, customize the new methods using
`method_parameters` (or call their individual CSV helpers):

```python
polynomials = run_regression_comparison_from_csv(
    "dataset.csv", degree=2,
    method_parameters={
        "elastic_net": {"alpha": 0.01, "l1_ratio": 0.5},
        "huber": {"alpha": 0.0001, "epsilon": 1.35},
        "ard": {"threshold_lambda": 10000},
    },
)
```

Fixed-degree `run_experiment` accepts the same `method_parameters` mapping.
For L1 and L2, a per-method `alpha` overrides `l1_alpha` or `l2_alpha`.
The returned alpha fields and text summary report the value actually used.
The defaults are alpha `0.01` and ratio `0.5` for Elastic Net, alpha `0.0001`
and epsilon `1.35` for Huber, and threshold `10000` for ARD. Degree-free
automatic selection always uses the built-in search grids.

## Cross-validation and prediction diagnostics

Try all seven methods on a noisy quadratic with an interaction. The example
uses 121 rows so that the five folds have different sizes. Run it from the
repository root after installing the dependencies.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.data_generator import generate_polynomial_data, save_dataset_to_csv
from src.experiments import run_experiment, summarize_results
from src.plots import plot_validation_diagnostics

truth = {(0, 0): 1.0, (1, 0): 2.0, (1, 1): -0.8, (0, 2): 0.5}
x, y = generate_polynomial_data(121, coefficients=truth, noise=0.35, random_state=42)
points = np.random.default_rng(43).uniform(-3, 3, size=(1000, 2))

with TemporaryDirectory() as folder:
    path = Path(folder) / "sample.csv"
    save_dataset_to_csv(x, y, path)
    results = run_experiment({
        "csv_path": path, "degrees": [1, 2, 3, 4],
        "cv_folds": 5, "random_state": 17,
        "true_coefficients": truth, "x_evaluation": points,
    })

print(summarize_results(results))
print("Noiseless RMSE on independent points", results["best"]["deviation"]["function_rmse"])
fig = plot_validation_diagnostics(results)
fig.savefig("validation_diagnostics.png", dpi=180)
```

The left panel compares held-out predictions with observations. On the right,
a positive residual means the model predicted too low. A curve in the residuals
can indicate missing terms. Both plots work with any number of input features.

You can also pass the search options directly to
`find_best_regularized_polynomial_from_csv`. For example, to compare just
ordinary least squares and Ridge at a single degree, use
`methods=["none", "l2"], degrees=[2], cv_folds=5`. In `run_experiment`,
the singular `degree` selects the separate fixed-degree comparison workflow.

- Omit `cv_folds` for the original 25% holdout. Otherwise choose 2 through
  the sample count. The same shuffled folds are used for every candidate.
  `random_state` defaults to 42. Scaling and fitting use only the training
  rows of each fold. Use shuffled folds for independent observations.
- `best["fold_mse"]` and each candidate's `fold_mse` list the scores in fold
  order. `validation_mse` pools all held-out residuals, giving each row equal
  weight even when folds differ in size. A failed fold excludes that setting
  and records its one-based fold number and reason in `failed_candidates`.
- `results["validation"]` pairs `observed` and `predicted` in CSV order, with
  zero-based data `row_indices` and one-based `fold_ids`. K-fold covers every
  row once. Holdout includes only validation rows.
- The final polynomial is refitted on all rows. Its coefficients may differ
  from those fitted within each fold. Because validation guided the search, use
  separate test data for a final estimate. Here the independent points measure
  error against the noiseless function after selection.

## Comparing With the Original Polynomial

CSV values alone do not identify the original polynomial. Keep the coefficient
mapping returned by the generator and pass it separately for evaluation:

```python
from src.data_generator import generate_random_polynomial_data, save_dataset_to_csv
from src.experiments import run_experiment
import numpy as np

x, y, coefficients = generate_random_polynomial_data(
    n_samples=120, n_features=2, degree=2, noise=0.1, random_state=42,
)
save_dataset_to_csv(x, y, "dataset.csv")
evaluation_points = np.random.default_rng(43).uniform(-3, 3, size=(1000, 2))
results = run_experiment({
    "csv_path": "dataset.csv",
    "true_coefficients": coefficients,
    "x_evaluation": evaluation_points,
})
print(results["best"]["deviation"])
```

With an explicit `degree`, comparisons are returned in `results["deviations"]`
for all seven methods. Without a degree, only the selected final model is
compared. Ground truth is not used to select that model.

Metrics include signed per-term coefficient differences, coefficient L2 error,
relative coefficient L2 error, and function MSE, RMSE, MAE, and maximum absolute
error. Missing terms count as zero; relative coefficient error is `None` for a
zero original polynomial. Comparisons use full-precision fitted coefficients,
including the intercept, rather than parsing rounded equation strings.
Coefficient L2 norms use a stable calculation to avoid intermediate squaring
overflow or underflow when coefficients have very large or small magnitudes.
The relative error scales the coefficient differences and the true coefficients
separately using powers of two. For example, slopes of $10^{308}$ and
$-10^{308}$ give a relative error of $2$ even though their absolute difference
exceeds the floating-point range and is reported as infinity.
To compute function errors, the comparison cancels identical terms and uses
`math.fsum` to add the remaining fitted terms and subtract the true terms at
each point. This keeps a large shared intercept from hiding small differences.
Errors are scaled before squaring or averaging. RMSE and MAE remain
accurate at extreme magnitudes even if MSE itself is too large or small for a
floating-point number (reported as infinity or zero, respectively).

Function errors compare predictions with the noiseless original polynomial at
the supplied points. They depend on the chosen input range and sample
distribution; the maximum is a sampled maximum, not a bound over the domain.
Use independent points to assess generalization. Coefficient errors depend on
the variable units and polynomial basis, so assess them alongside function
errors. Exponent tuple order must match the CSV feature column order.

## Plotting

Basic matplotlib plots are available in `src.plots`.

Plot model predictions for a one-feature dataset:

```python
from src.plots import plot_model_predictions

fig = plot_model_predictions(x_values, y_values, predictions)
fig.savefig("predictions.png")
```

Plot a simple model metric comparison:

```python
from src.plots import plot_metric_comparison

fig = plot_metric_comparison({"none": 3.0, "l1": 1.0, "l2": 2.0})
fig.savefig("metrics.png")
```

Plot automatic-search validation MSE by degree:

```python
from src.experiments import find_best_regularized_polynomial_from_csv
from src.plots import plot_best_validation_mse_by_degree

results = find_best_regularized_polynomial_from_csv("dataset.csv")
fig = plot_best_validation_mse_by_degree(results["candidates"])
fig.savefig("validation_mse_by_degree.png")
```

If a nonzero validation RMSE has an MSE that rounds to zero, the degree
plot switches every series to RMSE and labels the axis accordingly. The
diagnostic plot also shows RMSE in its title when the selected model's MSE
rounds to zero despite nonzero errors.

## Setup

Install the project dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Run tests:

```bash
.venv/bin/python -m pytest
```
