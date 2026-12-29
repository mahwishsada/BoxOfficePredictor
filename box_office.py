"""Data preparation and baseline box-office estimation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

REQUIRED_COLUMNS = ("Title", "Release_Date", "Production_Budget", "Worldwide_Gross")
FEATURES = ("budget_m", "summer", "holiday", "sequel")
SEED = 42
MIN_BUDGET = 1_000_000
MAX_RELEASE_YEAR = 2010
_SEQUEL_TITLE = re.compile(r"\s(?:[2-9]|II|III|IV|V|VI)(?::.*)?$", re.IGNORECASE)
_BUDGET_BANDS = (
    (0, 20, "under $20M"),
    (20, 60, "$20M to $60M"),
    (60, math.inf, "$60M and over"),
)


@dataclass(frozen=True)
class Evaluation:
    """Fitted model and held-out metrics in millions of US dollars."""

    model: LinearRegression
    metrics: pd.DataFrame
    test_predictions: pd.DataFrame
    band_errors: dict[str, float]
    train_rows: int
    test_rows: int


def prepare_movies(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Validate, clean, and add release-month features to the source data."""
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")

    movies = raw.loc[:, REQUIRED_COLUMNS].copy()
    movies["Title"] = movies["Title"].astype("string").str.strip()
    movies["Release_Date"] = pd.to_datetime(movies["Release_Date"], errors="coerce")
    movies["Production_Budget"] = pd.to_numeric(movies["Production_Budget"], errors="coerce")
    movies["Worldwide_Gross"] = pd.to_numeric(movies["Worldwide_Gross"], errors="coerce")

    title_ok = movies["Title"].notna() & movies["Title"].ne("")
    date_ok = movies["Release_Date"].notna()
    supported_year = movies["Release_Date"].dt.year.between(1888, MAX_RELEASE_YEAR)
    budget_finite = np.isfinite(movies["Production_Budget"])
    gross_finite = np.isfinite(movies["Worldwide_Gross"])
    budget_ok = budget_finite & movies["Production_Budget"].ge(MIN_BUDGET)
    gross_ok = gross_finite & movies["Worldwide_Gross"].gt(0)
    keep = title_ok & date_ok & supported_year & budget_ok & gross_ok

    report = {
        "rows_received": len(movies),
        "rows_kept": int(keep.sum()),
        "rows_dropped": int((~keep).sum()),
        "missing_or_invalid_title": int((~title_ok).sum()),
        "missing_or_invalid_date": int((~date_ok).sum()),
        "outside_supported_years": int((date_ok & ~supported_year).sum()),
        "missing_or_invalid_budget": int((~budget_finite).sum()),
        "budget_below_minimum": int((budget_finite & movies["Production_Budget"].lt(MIN_BUDGET)).sum()),
        "missing_or_invalid_gross": int((~gross_finite).sum()),
        "zero_or_negative_gross": int((gross_finite & movies["Worldwide_Gross"].le(0)).sum()),
    }

    movies = movies.loc[keep].copy()
    movies["budget_m"] = movies["Production_Budget"] / 1_000_000
    movies["gross_m"] = movies["Worldwide_Gross"] / 1_000_000
    movies["month"] = movies["Release_Date"].dt.month
    movies["summer"] = movies["month"].isin((5, 6, 7)).astype(int)
    movies["holiday"] = movies["month"].isin((11, 12)).astype(int)
    movies["sequel"] = movies["Title"].str.contains(_SEQUEL_TITLE, na=False).astype(int)
    return movies.reset_index(drop=True), report


def budget_band(budget_m: float) -> str:
    """Map a positive budget, in millions, to its evaluation band."""
    for lower, upper, label in _BUDGET_BANDS:
        if lower <= budget_m < upper:
            return label
    raise ValueError("budget_m must be a finite positive number")


def train_evaluate(movies: pd.DataFrame) -> Evaluation:
    """Fit budget-only and four-feature models; score both on one fixed holdout."""
    required = {"Title", "gross_m", *FEATURES}
    missing_columns = sorted(required - set(movies.columns))
    if missing_columns:
        raise ValueError(f"Prepared data is missing columns: {', '.join(missing_columns)}")
    if len(movies) < 10:
        raise ValueError("At least 10 cleaned films are required for a train/test split")

    X = movies.loc[:, FEATURES]
    y = movies["gross_m"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=SEED
    )

    budget_model = LinearRegression().fit(X_train[["budget_m"]], y_train)
    model = LinearRegression().fit(X_train, y_train)
    baseline_prediction = np.full(y_test.shape[0], float(y_train.mean()))
    budget_prediction = np.maximum(budget_model.predict(X_test[["budget_m"]]), 0)
    prediction = np.maximum(model.predict(X_test), 0)

    metrics = pd.DataFrame(
        [
            {
                "model": "training-average baseline",
                "MAE_$M": mean_absolute_error(y_test, baseline_prediction),
                "R2": r2_score(y_test, baseline_prediction),
            },
            {
                "model": "budget only",
                "MAE_$M": mean_absolute_error(y_test, budget_prediction),
                "R2": r2_score(y_test, budget_prediction),
            },
            {
                "model": "budget + release season + sequel heuristic",
                "MAE_$M": mean_absolute_error(y_test, prediction),
                "R2": r2_score(y_test, prediction),
            },
        ]
    )

    held_out = movies.loc[X_test.index, ["Title", "budget_m"]].copy()
    held_out["Actual_M"] = y_test
    held_out["Predicted_M"] = prediction
    held_out["Absolute_Error_M"] = (held_out["Actual_M"] - prediction).abs()
    held_out["Budget_Band"] = held_out["budget_m"].map(budget_band)
    overall_error = float(held_out["Absolute_Error_M"].mean())
    band_errors = (
        held_out.groupby("Budget_Band", observed=True)["Absolute_Error_M"]
        .mean()
        .to_dict()
    )
    band_errors = {
        label: float(band_errors.get(label, overall_error))
        for _, _, label in _BUDGET_BANDS
    }
    return Evaluation(
        model=model,
        metrics=metrics,
        test_predictions=held_out.sort_values("Absolute_Error_M", ascending=False),
        band_errors=band_errors,
        train_rows=len(X_train),
        test_rows=len(X_test),
    )


def estimate(
    evaluation: Evaluation,
    budget_m: float,
    release_month: int,
    sequel: bool | int = False,
) -> dict[str, float | str]:
    """Estimate worldwide gross and a descriptive holdout-error range."""
    try:
        budget = float(budget_m)
    except (TypeError, ValueError) as error:
        raise ValueError("budget_m must be a finite positive number") from error
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("budget_m must be a finite positive number")
    if isinstance(release_month, bool) or not isinstance(release_month, (int, np.integer)):
        raise ValueError("release_month must be an integer from 1 to 12")
    if not 1 <= release_month <= 12:
        raise ValueError("release_month must be an integer from 1 to 12")
    if not isinstance(sequel, (bool, int, np.integer)) or sequel not in (0, 1, False, True):
        raise ValueError("sequel must be True, False, 0, or 1")

    features = pd.DataFrame(
        [
            [
                budget,
                int(release_month in (5, 6, 7)),
                int(release_month in (11, 12)),
                int(bool(sequel)),
            ]
        ],
        columns=FEATURES,
    )
    band = budget_band(budget)
    predicted = max(0.0, float(evaluation.model.predict(features)[0]))
    typical_error = evaluation.band_errors[band]
    return {
        "prediction_m": predicted,
        "lower_m": max(0.0, predicted - typical_error),
        "upper_m": predicted + typical_error,
        "typical_holdout_error_m": typical_error,
        "budget_band": band,
    }
