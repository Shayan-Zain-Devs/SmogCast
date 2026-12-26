"""Step 12: an alarm for very polluted days.

    python experiments/hazard_alarm.py

Compares ways to give the chance that tomorrow passes a pollution level. The
method is chosen on the tuning years. The chosen one is then scored once on the
winter test and once on the live replay. Needs "python smogcast.py download".
"""
import sys
import warnings
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smogcast as sc

LEVELS = {"Hazardous": sc.ALARM_LEVELS["chance_hazardous"], "Very unhealthy or worse": sc.ALARM_LEVELS["chance_very_unhealthy"]}
ALARM_FROM = sc.ALARM_FROM
MODEL = sc.build_pipeline(SVR(C=30, epsilon=0.05, gamma=0.001))  # the settings chosen in step 7


def fit_svr(rows, columns):
    return clone(MODEL).fit(rows[columns], rows.target, **sc.day_weights(SVR(), rows.target))


def alarm_scores(data, where, level_name):
    """Days caught and false alarms, for the present rule and the new alarm."""
    level, results = LEVELS[level_name], []
    for city, part in data.groupby("city"):
        bad = part.target > level
        rules = {"forecast above the level": part.forecast > level,
                 f"chance of {ALARM_FROM:.0%} or more": part[level_name] >= ALARM_FROM,
                 "same as today": part.today > level}
        for rule, alarm in rules.items():
            results.append({"data": where, "level": level_name, "city": city, "rule": rule, "days": len(part),
                            "bad_days": bad.sum(), "caught": (bad & alarm).sum(), "false_alarms": (alarm & ~bad).sum()})
    return results


def main():
    warnings.filterwarnings("ignore")
    table = sc.add_features(sc.load_merged())
    columns = sc.feature_columns(table)
    rows = table.dropna(subset=["pm25", "target"]).sort_values(["target_date", "city"])
    past = rows[rows.target_date < sc.TEST_START].reset_index(drop=True)

    parts = []
    for learn, check in sc.tuning_splits(past.target_date):
        old, new = past.iloc[learn], past.iloc[check]
        part = new[["city", "target_date", "target"]].assign(today=new.pm25, forecast=fit_svr(old, columns).predict(new[columns]))
        misses = sc.past_misses(MODEL, old, columns)
        for name, level in LEVELS.items():
            part[name] = sc.chance_above(part.forecast, misses, level)
            for label, model in (("Logistic regression", LogisticRegression(C=0.03, max_iter=3000)),
                                 ("Random Forest", RandomForestClassifier(500, min_samples_leaf=5, n_jobs=6, random_state=sc.SEED))):
                classifier = make_pipeline(StandardScaler(), KNNImputer(n_neighbors=10), model)
                part[f"{label}: {name}"] = classifier.fit(old[columns], old.target > level).predict_proba(new[columns])[:, 1]
        parts.append(part)
    tuning = pd.concat(parts)

    print("Tuning years. Brier: lower is better. Average precision: higher is better.")
    methods = []
    for name, level in LEVELS.items():
        for label, column in (("SVR with its past misses", name), ("Logistic regression", f"Logistic regression: {name}"),
                              ("Random Forest", f"Random Forest: {name}")):
            methods.append({"level": name, "method": label, "brier": brier_score_loss(tuning.target > level, tuning[column]),
                            "average_precision": average_precision_score(tuning.target > level, tuning[column])})
    methods = pd.DataFrame(methods).round(4)
    print(methods.to_string(index=False))
    methods.to_csv(sc.RESULTS / "hazard_methods.csv", index=False)

    print("\nAre the chances honest? (tuning years)")
    for name, level in LEVELS.items():
        groups = pd.cut(tuning[name], [-0.01, 0.05, 0.25, 0.5, 0.75, 1])
        check = pd.DataFrame({"said": tuning[name], "happened": tuning.target > level}).groupby(groups, observed=True).agg(
            days=("said", "size"), said=("said", "mean"), happened=("happened", "mean"))
        print(name, "\n" + check.round(2).to_string())

    # The chosen method on days that played no part in choosing it.
    misses = sc.past_misses(MODEL, past, columns)
    test = rows[(rows.target_date >= sc.TEST_START) & (rows.target_date <= sc.TEST_END)]
    winter = test[["city", "target_date", "target"]].assign(today=test.pm25, forecast=fit_svr(past, columns).predict(test[columns]))
    replay = pd.read_csv(sc.RESULTS / "live_replay.csv").rename(columns={"actual": "target", sc.BASELINE: "today"}).dropna()
    results = []
    for where, data in (("tuning years", tuning), ("winter 2024-25", winter), ("live replay 2026", replay)):
        for name, level in LEVELS.items():
            if where != "tuning years":
                data[name] = sc.chance_above(data.forecast, misses, level)
            results += alarm_scores(data, where, name)
    results = pd.DataFrame(results)
    print("\n" + results.to_string(index=False))
    results.to_csv(sc.RESULTS / "hazard_alarm.csv", index=False)


if __name__ == "__main__":
    main()
