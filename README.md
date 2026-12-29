# End-to-End Box Office Revenue Forecasting & Risk-Band Estimator

**Python · pandas · scikit-learn**

[![Tests](https://github.com/mahwishsada/BoxOfficePredictor/actions/workflows/tests.yml/badge.svg)](https://github.com/mahwishsada/BoxOfficePredictor/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mahwishsada/BoxOfficePredictor/blob/main/BoxOfficePredictor.ipynb)

A pre-release forecasting proof of concept that uses production budget, release
season, and a title-based sequel signal to estimate a film's worldwide gross.
It also reports a budget-tiered historical error range to make forecast
uncertainty more visible.

## Business question

Could a studio use information available before theatrical release to form a
baseline revenue expectation and compare financial risk across projects? This
project builds and evaluates a transparent regression workflow against
historical film records. It is an educational example—not investment advice,
not a calibrated financial risk model, and not a forecast for the modern Indian
market or any specific studio.

## Results at a glance

The figures below are reproduced by the checked-in pipeline using its fixed
seed (`42`) and 70/30 random train/test split. Gross and budget values are
nominal US dollars, shown in millions.

| Model | Held-out MAE | Held-out R² |
| --- | ---: | ---: |
| Training-set mean baseline | $89.58M | -0.005 |
| Production budget only | $60.87M | 0.413 |
| Budget + release season + sequel heuristic | **$60.58M** | **0.439** |

The multi-feature model reduces held-out MAE by **32.4%** versus the mean
baseline on this split. It uses 2,062 training films and 885 held-out films
after cleaning 3,201 source rows down to 2,947 usable records. Seasonal signals
cover 699 summer releases and 660 holiday releases; the title heuristic flags
133 potential sequels.

The fitted multi-feature model's coefficients are approximately **$2.81M per
$1M of budget**, **+$46.40M for summer**, **+$32.25M for holiday**, and
**+$46.88M for the sequel signal**, with other included features held fixed.
These are associations within this fitted historical sample, not causal
effects or guaranteed revenue premiums.

For a new estimate, the project returns a point prediction plus/minus the
average absolute error observed on held-out films in the corresponding budget
tier: under $20M, $20M–$60M, and $60M or more. These are descriptive error
bands, **not calibrated confidence or prediction intervals**. Each tier's
error is data-dependent and can be affected by blockbuster outliers.

## What the project demonstrates

- **Data quality:** validates required columns and numeric/date inputs; reports
  exclusions for missing values, unreported gross, budgets below $1M, and
  placeholder release dates outside 1888–2010.
- **Feature engineering:** derives summer (May–July), holiday
  (November–December), and a title-ending sequel heuristic from pre-release
  fields.
- **Iterative evaluation:** compares a training-mean baseline, budget-only
  linear regression, and a four-feature linear regression on the same
  reproducible holdout.
- **Risk communication:** reports budget-band holdout errors and example
  estimates without presenting those empirical errors as certainty.
- **Reproducibility:** includes a runnable notebook, reusable Python module,
  focused unit tests, and GitHub Actions checks.

## Run it

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Open `BoxOfficePredictor.ipynb` in Jupyter or Google Colab and run the cells in
order. In Colab, the notebook clones this repository to access the dataset and
the reusable Python module.

## Repository contents

- `BoxOfficePredictor.ipynb` — guided exploration, evaluation, and example
  estimates.
- `box_office.py` — reusable cleaning, feature engineering, training,
  evaluation, and prediction functions.
- `movies.csv` — the project dataset: title, release date, production budget,
  and worldwide gross.
- `tests/` — tests for cleaning, features, metrics, and prediction inputs.
- `.github/workflows/tests.yml` — automated tests on pushes and pull requests.

## Scope and limitations

The CSV contains historical film records, not a current release slate.
Worldwide totals are in nominal dollars; the model does not account for
inflation, marketing spend, distribution, audience response, competition, or
changes in the film market. The random split measures performance on held-out
rows from this dataset, not future-time generalization. The sequel flag is a
simple title-ending heuristic and can misclassify titles. Use the results as
an educational baseline, not for investment, production, or marketing-budget
decisions.

## License

The project code, notebook, tests, and documentation are licensed under the MIT
License; see [`LICENSE`](LICENSE). The included `movies.csv` is excluded from
that license and remains subject to the dataset's own rights and the upload
permission obtained for this project.
