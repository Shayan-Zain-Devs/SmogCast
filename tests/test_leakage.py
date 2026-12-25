"""Nothing after a forecast is made may change it. Uses made-up data, so no downloads are needed."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smogcast as sc


def made_up(days=900):
    """The columns load_merged() gives, filled with random values."""
    random, rows = np.random.default_rng(0), []
    for city in sc.CITIES:
        table = pd.DataFrame({"city": city, "date": pd.date_range("2020-01-01", periods=days),
                              "pm25": np.exp(random.normal(4, 0.6, days)), "late_log_ratio": random.normal(0, 0.2, days)})
        for column in ("temp_mean_c", "rain_sum_mm", "wind_speed_mean_ms", "next_temp_mean_c", "next_rain_sum_mm"):
            table[column] = random.gamma(2, 2, days)
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


class NoLeakage(unittest.TestCase):
    def test_later_days_do_not_change_earlier_inputs(self):
        before = made_up()
        cut = pd.Timestamp("2021-06-15")
        after = before.copy()
        numbers = [c for c in before if c not in ("city", "date")]
        after.loc[after.date > cut, numbers] *= 7
        columns = sc.feature_columns(sc.add_features(before))
        known = before.date <= cut
        old, new = (sc.add_features(t).loc[lambda t: t.date <= cut, columns] for t in (before, after))
        self.assertEqual(len(old), known.sum())
        pd.testing.assert_frame_equal(old, new)

    def test_tomorrow_is_the_target_and_never_an_input(self):
        table = sc.add_features(made_up())
        self.assertFalse({"target", "target_date", "pm25"} & set(sc.feature_columns(table)))
        lahore = table[table.city == "Lahore"]
        np.testing.assert_array_equal(lahore.target[:-1], lahore.pm25[1:])

    def test_a_missing_calendar_day_is_refused(self):
        with self.assertRaises(ValueError):
            sc.add_features(made_up().drop(index=5))

    def test_tuning_rounds_learn_only_from_earlier_days(self):
        dates = pd.Series(pd.date_range("2020-01-01", "2025-02-17"))
        for learn, check in sc.tuning_splits(dates):
            self.assertLess(dates.iloc[learn].max(), dates.iloc[check].min())
            self.assertLess(dates.iloc[check].max(), sc.TEST_START)


class Cleaning(unittest.TestCase):
    def readings(self, values):
        times = pd.date_range("2021-01-01", periods=len(values), freq="h").strftime("%Y-%m-%dT%H:%M:%S+05:00")
        return pd.DataFrame({"sensor_id": 25135, "time_local": times, "pm25": values})

    def test_zeros_and_stuck_spells_are_dropped(self):
        good = np.arange(1.0, 25.0)
        kept = sc.good_hours(self.readings(np.concatenate([good, np.zeros(3), np.full(12, 50.0)])))
        np.testing.assert_array_equal(kept.pm25, good)


if __name__ == "__main__":
    unittest.main()
