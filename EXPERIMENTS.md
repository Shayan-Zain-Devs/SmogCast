# Experiment log

How the forecasts changed, step by step: what we tried, why, and whether it helped, hurt or made no difference.

## How to read the numbers

- **Error** is the mean absolute error (MAE) in µg/m³. Lower is better.
- **Tuning error** covers October 2021 to September 2024. Each year is predicted by a model trained only on earlier days. **All decisions are made on this number.**
- **Winter error** is the winter 2024-25 test for both cities (278 days). It is reported, not used to decide.
- **The winter test has been scored several times** (steps 1 to 4, twice in step 4, and again in step 6), so it is slightly optimistic. From step 7 on it is scored only for a final choice.
- **The tuning days changed once.** Step 3 removed faulty readings, so tuning errors before and after it are not exactly comparable. The baseline shows the size of that effect (19.11 before, 19.16 after). The winter test days never changed.
- The **baseline** is "tomorrow = today". Its winter error is 35.15 throughout.

## Summary (SVR, the chosen model)

| Step | Change | Tuning error | Winter error | Verdict |
|---|---|---|---|---|
| 0 | Baseline: tomorrow = today | 19.11 (19.16 after step 3) | 35.15 | Starting point |
| 1 | Five models on past PM2.5 and today's weather | 16.93 | 34.04 | Helped |
| 2 | Added a forecast of tomorrow's weather | 15.34 | 30.34 | **Helped most** |
| 3 | Removed faulty monitor readings | 15.31 | 30.04 | Small gain, cleaner data |
| 4 | Stricter forecast cutoff (48 hours) | 15.41 | 29.98 | Cost almost nothing, removed a leakage doubt |
| 5 | Other architectures and blends | 15.31 at best | not scored | No meaningful gain |
| 6 | Satellite crop fires | 15.44 to 15.48 | 29.67 to 30.10 | No gain |

## Step 1: first models

**Why:** see whether machine learning beats simply repeating today's value.
**What:** Ridge, KNN, SVR, Random Forest and MLP, all with the same preparation, using recent PM2.5, today's weather, season and city.

| Model | Tuning error | Winter error |
|---|---|---|
| Baseline | 19.11 | 35.15 |
| Ridge | 17.56 | 33.18 |
| KNN | 19.36 | 38.38 |
| SVR | 16.93 | 34.04 |
| Random Forest | 17.35 | 35.62 |
| MLP | 17.64 | 35.67 |

**Result:** SVR won on the tuning years, but its winter gain over the baseline was only 1.1, with a 95% range of -3.3 to 5.2. That could be luck.

## Step 2: a forecast of tomorrow's weather

**Why:** smog depends on tomorrow's wind and rain, which today's weather does not tell us. Using tomorrow's actual weather would be data leakage, so we used archived forecasts made 24 hours ahead. SVR also got a wider search of settings, which alone moved it from 16.93 to 16.78.
**Result:** SVR's tuning error fell from 16.78 to 15.34 and its winter error to 30.34. The winter gain over the baseline became 4.8 (0.5 to 8.5). This was the biggest improvement of the project.

## Step 3: faulty monitor readings

**Why:** the charts showed Lahore's monitor reading about 8 every day from 1 to 10 February 2020, while normal was about 100. Islamabad's did something similar in September 2023.
**What:** remove spells of three or more days far below the usual level, and the day on each side. This removed 16 training rows and no test rows.

| Model | Tuning error | Winter error |
|---|---|---|
| Baseline | 19.16 | 35.15 |
| Ridge | 15.97 | 31.69 |
| KNN | 18.12 | 36.18 |
| SVR | 15.31 | 30.04 |
| Random Forest | 15.68 | 31.42 |
| MLP | 15.91 | 32.25 |

**Result:** a small gain. The winter gain over the baseline became 5.1 (1.1 to 8.7).

## Step 4: a stricter forecast cutoff

**Why:** a forecast for late tomorrow evening, made 24 hours ahead, may only be published after midnight. That left a small doubt about leakage.
**What:** use forecasts made 48 hours ahead, which all existed by the end of yesterday.

| Model | Tuning error | Winter error |
|---|---|---|
| Ridge | 16.06 | 31.56 |
| KNN | 18.10 | 35.86 |
| SVR | 15.41 | 29.98 |
| Random Forest | 15.90 | 32.58 |
| MLP | 15.94 | 32.71 |

**Result:** the tuning error rose by 0.1 and the winter error did not get worse, so we kept the stricter version. The first winter run of this step also included a raw wind direction by mistake (SVR 30.09). It was removed because the wind is already described by two better features.

## Step 5: other architectures

**Why:** check that the choice of model was not holding us back.
**What:** on the tuning years only, with light tuning. "Change" means predicting the change from today instead of the level.

| Idea | Tuning error |
|---|---|
| SVR (kept) | 15.41 |
| SVR, change from today | 15.31 |
| Average of Ridge, SVR, Random Forest and MLP | 15.42 |
| Average of all five models | 15.44 |
| Extra trees | 16.14 |
| Ten MLPs averaged | 16.25 |
| Gradient boosting (best of three settings, level) | 16.30 |

**Result:** nothing gave a meaningful gain. The information we give the models matters more than the type of model.

## Step 6: crop fires

**Why:** crop burning is a known cause of Punjab's autumn smog.
**What:** about 1 million NASA NOAA-20 fire detections. We removed low-confidence detections and fixed sources such as kilns, and used only fires seen by the end of today. Every model was tuned again for each version.

| Model | No fires | One count within 300 km | Four counts | Upwind fires |
|---|---|---|---|---|
| Ridge | 16.06 | 16.00 | 15.78 | 16.11 |
| KNN | 18.10 | 18.26 | 18.61 | 18.23 |
| SVR | **15.41** | 15.44 | 15.48 | 15.48 |
| Random Forest | 15.90 | 16.08 | 16.19 | 16.06 |
| MLP | 15.94 | 15.98 | 16.08 | 16.21 |

**Result:** only Ridge gained, and it still did not beat SVR. SVR's winter error was 29.67 to 30.10 with fires against 29.98 without. We left fires out. This does not mean fires do not cause smog. Our guess is that today's PM2.5 already contains most of the smoke.

## Where the recorded results are

- Step 1: `results/first_run`
- Step 3: `results/second_run`
- Step 4, the current model: `results/model_comparison.csv` and `results/test_predictions.csv`
