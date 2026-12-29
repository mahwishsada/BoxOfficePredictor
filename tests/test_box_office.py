import unittest

import numpy as np
import pandas as pd

from box_office import estimate, prepare_movies, train_evaluate


class PrepareMoviesTests(unittest.TestCase):
    def test_drops_missing_invalid_unreported_and_out_of_period_rows(self):
        raw = pd.DataFrame(
            [
                ["Good film", "Jun 12 2009", 10_000_000, 30_000_000],
                ["Missing gross", "Jun 12 2009", 10_000_000, None],
                ["Unreported gross", "Jun 12 2009", 10_000_000, 0],
                ["Tiny budget", "Jun 12 2009", 999_999, 30_000_000],
                ["Placeholder date", "Dec 31 2046", 10_000_000, 30_000_000],
                ["Bad date", "not a date", 10_000_000, 30_000_000],
            ],
            columns=["Title", "Release_Date", "Production_Budget", "Worldwide_Gross"],
        )

        cleaned, report = prepare_movies(raw)

        self.assertEqual(cleaned["Title"].tolist(), ["Good film"])
        self.assertEqual(report["rows_received"], 6)
        self.assertEqual(report["rows_kept"], 1)
        self.assertEqual(report["rows_dropped"], 5)

    def test_creates_release_features_and_sequel_heuristic(self):
        raw = pd.DataFrame(
            [
                ["Film II", "Dec 12 2008", 10_000_000, 30_000_000],
                ["Film", "Aug 12 2008", 10_000_000, 30_000_000],
            ],
            columns=["Title", "Release_Date", "Production_Budget", "Worldwide_Gross"],
        )

        cleaned, _ = prepare_movies(raw)

        self.assertEqual(cleaned[["summer", "holiday", "sequel"]].values.tolist(), [[0, 1, 1], [0, 0, 0]])

    def test_requires_source_columns(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            prepare_movies(pd.DataFrame({"Title": ["Movie"]}))


class EstimatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = pd.DataFrame(
            [
                [
                    f"Film {index}",
                    f"{['Jan', 'May', 'Dec'][index % 3]} 15 {1990 + index % 20}",
                    (index + 1) * 2_000_000,
                    (index + 1) * 5_000_000 + (index % 7) * 1_000_000,
                ]
                for index in range(60)
            ],
            columns=["Title", "Release_Date", "Production_Budget", "Worldwide_Gross"],
        )
        cls.movies, _ = prepare_movies(raw)
        cls.evaluation = train_evaluate(cls.movies)

    def test_holdout_baseline_and_predictions_have_matching_rows(self):
        result = self.evaluation

        self.assertEqual(len(result.test_predictions), result.test_rows)
        self.assertEqual(len(result.metrics), 3)
        self.assertTrue(np.isfinite(result.metrics[["MAE_$M", "R2"]].to_numpy()).all())
        self.assertTrue((result.test_predictions["Predicted_M"] >= 0).all())

    def test_estimate_returns_nonnegative_prediction_and_range(self):
        result = estimate(self.evaluation, 40, 12, sequel=True)

        self.assertEqual(result["budget_band"], "$20M to $60M")
        self.assertGreaterEqual(result["lower_m"], 0)
        self.assertLessEqual(result["lower_m"], result["prediction_m"])
        self.assertGreaterEqual(result["upper_m"], result["prediction_m"])

    def test_estimate_rejects_invalid_inputs(self):
        for budget, month, sequel in ((0, 5, False), (10, 13, False), (10, 5, "yes")):
            with self.subTest(budget=budget, month=month, sequel=sequel):
                with self.assertRaises(ValueError):
                    estimate(self.evaluation, budget, month, sequel)


if __name__ == "__main__":
    unittest.main()
