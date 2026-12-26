"""Run with: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smogcast as sc
import webpage as web


class ChanceAbove(unittest.TestCase):
    def test_is_the_share_of_past_misses_that_cross_the_level(self):
        misses = np.log([0.5, 1.0, 1.5, 2.0])  # actual divided by forecast
        self.assertEqual(sc.chance_above([100], misses, 125.4)[0], 0.5)

    def test_grows_with_the_forecast(self):
        misses = np.log(np.linspace(0.5, 2, 50))
        chances = sc.chance_above([50, 150, 250, 500], misses, 225.4)
        self.assertTrue((np.diff(chances) >= 0).all())
        self.assertEqual((chances[0], chances[-1]), (0, 1))


class LikelyRange(unittest.TestCase):
    def test_covers_the_middle_80_percent_of_past_misses(self):
        misses = np.log(np.linspace(0.5, 1.5, 101))  # actual divided by forecast
        low, high = sc.likely_range(200, misses)
        self.assertAlmostEqual(low, 200 * 0.6, delta=0.5)
        self.assertAlmostEqual(high, 200 * 1.4, delta=0.5)


class PastMisses(unittest.TestCase):
    def test_the_last_year_is_never_learned_from(self):
        days = pd.date_range("2020-01-01", periods=800)
        rows = pd.DataFrame({"target_date": days, "x": 1.0, "target": 100.0})
        rows.loc[rows.target_date >= days[-1] - pd.Timedelta(days=365), "target"] = 200.0

        class Mean:
            def get_params(self, deep=True): return {}
            def fit(self, x, y): self.mean = y.mean(); return self
            def predict(self, x): return np.full(len(x), self.mean)
        misses = sc.past_misses(Mean(), rows, ["x"])
        self.assertEqual(len(misses), 366)
        np.testing.assert_allclose(misses, np.log(2))


class AlarmOnThePage(unittest.TestCase):
    def test_warns_from_the_alarm_level(self):
        self.assertIn("Warning", web.alarm_line("Lahore", {"chance_hazardous": 0.25}, "tomorrow"))

    def test_shows_nothing_below_the_alarm_level(self):
        self.assertEqual(web.alarm_line("Lahore", {"chance_hazardous": 0.24}, "tomorrow"), "")

    def test_islamabad_uses_the_level_it_can_be_warned_of(self):
        self.assertIn("very unhealthy", web.alarm_line("Islamabad", {"chance_very_unhealthy": 0.4}, "tomorrow").lower())

    def test_is_hidden_without_a_chance(self):
        self.assertEqual(web.alarm_line("Lahore", {"chance_hazardous": np.nan}, "tomorrow"), "")
        self.assertEqual(web.alarm_line("Lahore", {}, "tomorrow"), "")

    def test_never_claims_certainty(self):
        self.assertIn("under 5%", web.chance_text(0.0))
        self.assertIn("over 95%", web.chance_text(1.0))

    def test_old_logs_without_chances_still_open(self):
        old = pd.DataFrame({"city": ["Lahore"], "target_date": ["2026-12-20"], "issued_at": ["2026-12-19 22:01:00"],
                            "pm25_last_24h": [200], "forecast": [210], "low": [150], "high": [280], "actual": [np.nan]})
        path, keep = Path(self.enterContext(__import__("tempfile").TemporaryDirectory())) / "log.csv", web.LOG
        old.to_csv(path, index=False)
        web.LOG = path
        self.addCleanup(setattr, web, "LOG", keep)
        self.assertEqual(list(web.read_log().columns), web.LOG_COLUMNS)


if __name__ == "__main__":
    unittest.main()
