# Box Office Predictor

A small, reproducible project that demonstrates how a film's production budget,
release season, and a simple sequel-title heuristic relate to worldwide gross.
It uses historical film data as an educational stand-in; it is not a forecast
for BookMyShow, PVR, or the modern Indian market.

## Files

- `BoxOfficePredictor.ipynb` walks through the question, data cleaning, model
  evaluation, and example estimates.
- `box_office.py` contains reusable data preparation, training, scoring, and
  prediction functions.
- `movies.csv` contains the authorized project data: title, release date,
  production budget, and worldwide gross.
- `tests/` covers data validation, features, metrics, and prediction inputs.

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

## Data and evaluation notes

The CSV is a historical movie dataset supplied for this project. The training
code drops rows with missing or non-numeric fields, gross of zero (treated as
unreported), budgets below $1 million, and release dates outside 1888–2010.
The year cap avoids known placeholder dates such as `Dec 31 2046` in this
dataset. Cleaning counts are returned for inspection.

The model uses a seeded random 70/30 train/test split. Mean absolute error
(MAE) is reported in millions of dollars, alongside R². Per-budget-band errors
are average absolute errors on the held-out sample, **not** calibrated
prediction intervals or guarantees. The historical data, nominal dollars,
small feature set, and title-based sequel rule all limit the estimates.

## License

The project code, notebook, tests, and documentation are licensed under the
MIT License; see `LICENSE`. The included `movies.csv` is excluded from that
license and remains subject to the dataset's own rights and the upload
permission obtained for this project.
