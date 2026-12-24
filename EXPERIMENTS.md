# Experiment log

How the forecasts changed, step by step: what we tried, why, and whether it helped, hurt or made no difference.

## How to read the numbers

- **Error** is the mean absolute error (MAE) in µg/m³. Lower is better.
- **Tuning error** covers October 2021 to September 2024. Each year is predicted by a model trained only on earlier days. **All decisions are made on this number.**
- **Winter error** is the winter 2024-25 test for both cities (278 days). It is reported, not used to decide.
- **The winter test has been scored several times** (steps 1 to 4, twice in step 4, again in step 6, and once in step 7 for the final choice), so it is slightly optimistic. From step 7 on it is scored only for a final choice.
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
| 7 | How the day is ending, and bad days count double | **14.27** | **25.11** | **Helped a lot** |
| 8 | Peshawar's history as extra training data | 14.13 to 14.17 | not scored | Too small to be sure, not used |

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

## Step 7: how the day is ending

**Why:** the model saw only daily averages. An average hides whether the air was clearing or getting worse by night, and tomorrow starts from where tonight ends. The model was also far too low on severe days. Research on [rare, extreme PM2.5 levels](https://www.nature.com/articles/s41612-026-01437-1) suggests giving them more weight.
**What helped (SVR, tuning error):**

| Change | Tuning error | Error on severe days (above 225.4) |
|---|---|---|
| Before | 15.41 | 53.2 |
| + the last three hours of PM2.5, compared with the whole day | 14.64 | 51.6 |
| + weather from 6 pm to midnight | 14.47 | 49.4 |
| + days above 125.4 count double while learning | 14.28 | 44.8 |

**What did not help (compared with 14.64 unless stated):**

| Idea | Tuning error | Note |
|---|---|---|
| PM2.5 in the other city | 15.54 | Worse than 15.41 without it, tested first |
| PM2.5 in Amritsar | 14.73 | Only 22% of days had data |
| PM2.5 in Peshawar | 14.75 | |
| PM2.5 in Delhi | 14.67 | Only 16% of days had data |
| Tomorrow's forecast split into night, morning, afternoon and evening | 14.76 | |
| Gradient boosting | 15.67 | Compared with 14.28 |
| Gaussian process | 14.81 | Compared with 14.28 |
| Average of SVR and Ridge | 14.26 | No real gain over 14.28 |
| Peshawar as extra training days | 14.13 to 14.17 | Small gain over 14.28. Tested properly in step 8 |

We tried many variations, so differences of about 0.1 may be luck. We kept only changes that helped more than one model or clearly helped severe days.

**Final scores:**

| Model | Tuning error | Winter error |
|---|---|---|
| Baseline | 19.16 | 35.15 |
| Ridge | 14.78 | 27.08 |
| KNN | 17.95 | 35.52 |
| SVR | **14.27** | **25.11** |
| Random Forest | 15.49 | 30.98 |
| MLP | 14.66 | 27.81 |

**Result:** SVR's winter error fell by 4.9 (95% range 2.5 to 7.7).

- **Lahore:** 46.7 to 38.0. **Islamabad:** 13.5 to 12.4, which could still be luck (range -0.2 to 2.3).
- **Hazardous days in Lahore** are now 36 too low on average, instead of 56.
- **Very unhealthy days in Islamabad:** 15 of 24 caught, up from 13. The baseline still catches 16, with 8 false alarms against 6.
- We changed all later data and rebuilt the inputs: nothing earlier moved, so there is no leakage.

**A check on fresh days:** we replayed 13 September to 23 December 2026 on the corrected live sensors, using only readings up to 8 pm, as the webpage would at 10 pm. The model never learned from these days. About 1 in 10 monthly sensor files could not be downloaded, so some days rest on fewer sensors.

| City | Days | Error | Tomorrow = today |
|---|---|---|---|
| Lahore | 99 | 16.4 | 23.6 |
| Islamabad | 99 | 6.2 | 7.2 |

**The catch:** the forecast must be made late in the evening. On the tuning years, making it with readings up to 6 pm gives an error of 16.3, up to 10 pm 14.7, and up to midnight 14.3. The webpage therefore saves its forecast from 10 pm.

## Step 8: Peshawar as extra training data

**Why:** we have only about 2,700 training days. Peshawar's US monitor adds about 1,300 days from a nearby city with similar smog.
**What:** add Peshawar's days to the training data only, counting fully or half. Tuning errors are still measured only on Lahore and Islamabad. The other models keep their step 7 settings, and SVR was tuned again, which picked the same settings.

| Model | Without | Half weight | Full weight |
|---|---|---|---|
| Ridge | 14.79 | 14.85 | 14.91 |
| KNN (cannot use weights) | 17.91 | 17.70 | 17.70 |
| SVR | 14.28 | 14.17 | **14.13** |
| Random Forest | 15.52 | 15.41 | 15.32 |
| MLP | 14.77 | 15.01 | 15.11 |

This test used its own copy of the inputs, so the "Without" column differs from step 7 by up to 0.1.

**Result:** SVR gained 0.15 at best, with a 95% range of -0.09 to 0.40, so it could be luck. Ridge and MLP got worse, and severe days did not improve (45.3 against 44.8). We left Peshawar out and did not score the winter test.

## Where the recorded results are

- Step 1: `results/first_run`
- Step 3: `results/second_run`
- Step 4: `results/third_run`
- Step 7, replay on live sensors: `results/live_replay.csv`
- Step 7, the current model: `results/model_comparison.csv` and `results/test_predictions.csv`
