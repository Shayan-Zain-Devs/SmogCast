"""Run with: python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import webpage as web

BAD, WORSE = "Unhealthy", "Very unhealthy"


def day(night, morning, afternoon, evening):
    return dict(zip(web.TIMES, (night, morning, afternoon, evening)))


class BestTimes(unittest.TestCase):
    def test_nothing_is_best_when_the_level_never_changes(self):
        self.assertEqual(web.best_times(day(WORSE, WORSE, WORSE, WORSE)), ("Very unhealthy all day, so no time is clearly better.", []))
        self.assertIn("any time is fine", web.best_times(day("Good", "Good", "Good", "Good"))[0])

    def test_names_every_time_in_the_best_level(self):
        self.assertEqual(web.best_times(day(WORSE, WORSE, BAD, WORSE)), ("Cleanest air: afternoon.", ["Afternoon"]))
        self.assertEqual(web.best_times(day(WORSE, WORSE, BAD, BAD))[0], "Cleanest air: afternoon and evening.")
        self.assertEqual(web.best_times(day(WORSE, BAD, BAD, BAD))[0], "Cleanest air: morning, afternoon and evening.")
        self.assertEqual(web.best_times(day(BAD, WORSE, WORSE, WORSE))[0], "Cleanest air: night.")
        self.assertEqual(web.best_times(day(BAD, WORSE, WORSE, BAD))[0], "Cleanest air: night and evening.")


class ColourGuide(unittest.TestCase):
    def test_names_every_level_and_marks_only_the_forecast(self):
        guide = web.color_guide(180, "Tomorrow")
        self.assertTrue(all(name in guide for *_, name, _ in web.CATEGORIES))
        self.assertEqual(guide.count("Tomorrow"), 1)
        self.assertLess(guide.index("Very unhealthy"), guide.index("Tomorrow"))
        self.assertLess(guide.index("Tomorrow"), guide.index("Hazardous"))


class Graph(unittest.TestCase):
    def test_peaks_go_on_above_500(self):
        self.assertEqual(web.chart_aqi(150), web.aqi(150)[0])
        self.assertEqual(web.chart_aqi(325.4), 500)
        self.assertEqual(web.chart_aqi(425.4), 700)

    def test_labels_start_on_the_first_day(self):
        first, last = pd.Timestamp("2026-09-13"), pd.Timestamp("2026-12-23")
        self.assertEqual([f"{d:%d %b}" for d in web.date_labels(first, last)], ["13 Sep", "01 Oct", "01 Nov", "01 Dec"])
        self.assertLessEqual(len(web.date_labels(pd.Timestamp("2024-10-01"), pd.Timestamp("2026-02-16"))), 7)


class PastMonth(unittest.TestCase):
    def log(self, days):
        dates = pd.date_range("2026-12-27", periods=days)
        return pd.DataFrame({"city": "Lahore", "target_date": dates, "forecast": 100.0, "actual": 100.0})

    def test_a_few_saved_days_do_not_replace_the_replay(self):
        self.assertFalse(web.past_month(self.log(6))[1])

    def test_a_week_of_saved_days_does(self):
        rows, saved = web.past_month(self.log(40))
        self.assertTrue(saved)
        self.assertEqual(len(rows), 30)

    def test_days_still_waiting_are_left_out(self):
        self.assertFalse(web.past_month(self.log(10).assign(actual=np.nan))[1])


class LastResult(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(setattr, web, "LAST", web.LAST)
        web.LAST = Path(folder.name) / "last.joblib"

    def test_shows_a_result_from_earlier_today(self):
        joblib.dump(({"Lahore": {}}, web.now().normalize()), web.LAST)
        self.assertEqual(web.last_result()[0], {"Lahore": {}})

    def test_never_shows_yesterdays(self):
        joblib.dump(({"Lahore": {}}, web.now() - pd.Timedelta(days=1)), web.LAST)
        self.assertIsNone(web.last_result())

    def test_a_missing_or_damaged_file_is_ignored(self):
        self.assertIsNone(web.last_result())
        web.LAST.write_bytes(b"broken")
        self.assertIsNone(web.last_result())


if __name__ == "__main__":
    unittest.main()
