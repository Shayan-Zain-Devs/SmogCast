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
| 10 | An estimate of tomorrow's mixing height | 14.34 to 14.38 | not scored | No gain, not used |
| 11 | CAMS pollution forecast, optimistic check | see step 11 | not scored | Small at best, not used |
| 12 | An alarm for hazardous days | unchanged | unchanged | **Catches more bad days**, with more false alarms |
| 13 | A likely range that holds | unchanged | unchanged | **More honest**, about a quarter wider |
| 14 | Ten more cities as extra training data | 14.00 at best | not scored | Gain from Peshawar did not hold on fresh days, not used |
| 15 | About 15 smaller ideas | 14.21 at best | not scored | No clear gain |
| 16 | CAMS pollution forecast, fair test | 14.06 at best | not scored | Could be luck, not used |
| 17 | Learn from the live sensors too | not used here | not scored | Better on 2026 days, but could be luck |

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

## Step 9: Times of day and fog

**Why:** one number for the whole day does not help someone choosing when to go out or drive.
**What:** forecast PM2.5 and fog for each quarter of tomorrow. The daily model did not change. The winter test was not scored.

**PM2.5 by time of day.** Four SVRs, one for each quarter, use the same inputs as the daily model. Their values are scaled to average to the daily forecast. Error on October to February of the tuning years, against assuming the same quarter as today:

| Time | Lahore | Same as today | Islamabad | Same as today |
|---|---|---|---|---|
| Night, 12 to 6 AM | 51.1 | 76.6 | 12.4 | 18.2 |
| Morning | 56.6 | 74.7 | 17.4 | 21.8 |
| Afternoon | 51.3 | 58.8 | 20.7 | 27.6 |
| Evening | 48.8 | 64.1 | 24.4 | 29.9 |

It picked the cleanest quarter correctly on 64% of winter days in Lahore and 72% in Islamabad. We also tried using the daily value for every quarter, and applying a typical daily shape. Both were worse on average.

**A check on fresh days found a problem.** We replayed 14 September to 18 December 2026 on the live sensors, about 93 days a city. Average error over the four quarters:

| City | Four models | Same as today | Last week's pattern |
|---|---|---|---|
| Lahore | **23.8** | 32.1 | 25.7 |
| Islamabad | 14.5 | 10.4 | **9.5** |

- **What went wrong:** in Islamabad the models were 20 too high in the evening and 17 too low at night. They had learned from one US monitor, where September to December evenings are about twice as dirty as nights. The sensors around the city show a much flatter day.
- **The fix:** in Islamabad only, the daily forecast is now split using the city sensors' own pattern over the last seven days. Lahore keeps the four models.
- **Be careful:** we chose this fix on the same days it is scored on, and it beats "same as today" by only 0.9.
- About 1 in 8 sensor downloads failed, so some days rest on fewer sensors.

**Fog, first try: a weather service.** The only visibility forecast with an archive (UK Met Office, through Open-Meteo) caught 17 of 107 foggy mornings in Lahore. We did not use it.

**Fog, second try: our own model.** A logistic regression for each city and quarter learned from airport reports. Fog means visibility below 1 km. It was tested on each winter from 2021-22, learning only from earlier ones. "Warned" means it gave a chance of at least 20%. The simple rule is "fog tomorrow if there was fog at this time today".

| City and time | Foggy days | Model warned | Its false alarms | Simple rule warned | Its false alarms |
|---|---|---|---|---|---|
| Lahore, night | 164 | 140 | 53 | 110 | 53 |
| Lahore, morning | 316 | 287 | 195 | 227 | 86 |
| Lahore, afternoon | 85 | 56 | 58 | 39 | 44 |
| Lahore, evening | 83 | 55 | 59 | 30 | 25 |
| Islamabad, night | 31 | 21 | 16 | 16 | 15 |
| Islamabad, morning | 67 | 34 | 59 | 25 | 42 |
| Islamabad, afternoon | 15 | 3 | 12 | 4 | 11 |
| Islamabad, evening | 11 | 5 | 7 | 5 | 2 |

**Result:** useful for Lahore nights and mornings: "likely" came true 83% and 75% of the time. Islamabad has little fog to learn from and is much weaker. The page says "likely" only where that came true at least 6 times in 10. The reports come from the airports, so the motorway can be different.

## Step 10: tomorrow's mixing height

**Why:** mixing height, how far up the air mixes, has the strongest weather link to smog, but the model only sees today's value.
**The problem:** Open-Meteo has no archive of mixing height forecasts made 48 hours ahead, in any of the 13 model options we checked. NOAA keeps older GFS files from 2021, which are very large and miss the first training years. The Copernicus Atmosphere Data Store lists mixing height in its CAMS forecasts from 2015, but needs an account. We tried neither, because of the upper limit below.
**What:** we first measured the upper limit by giving the models tomorrow's actual mixing height. That is data leakage, so it is only a test and never a candidate. Then we tried two honest versions, both made from the 48-hour-old forecasts we already use: cloud, wind and warming by time of day, and an estimate of mixing height learned from them on earlier days. Every model was tuned again for each version.

| Model | Now | Actual height (leaks) | Forecast details | Estimated height | Both |
|---|---|---|---|---|---|
| Ridge | 14.78 | 14.55 | 14.73 | 14.71 | 14.64 |
| KNN | 17.95 | 17.74 | 17.97 | 17.78 | 18.05 |
| SVR | **14.27** | 13.99 | 14.38 | 14.37 | 14.34 |
| Random Forest | 15.50 | 15.39 | 15.55 | 15.55 | 15.62 |
| MLP | 14.66 | 14.33 | 14.68 | 14.78 | 14.88 |

**Result:** no gain. SVR got slightly worse with every honest version, and severe days did not improve (47.4 to 49.5 against 44.8). Even the actual mixing height would gain SVR only 0.29, with a 95% range of -0.09 to 0.66, and it does not help severe days. A better forecast of it is therefore unlikely to be worth the work. The model did not change and the winter test was not scored.

## Step 11: the CAMS pollution forecast

**Why:** Europe's CAMS model simulates smoke and dust moving across the region, which our inputs cannot see.
**The problem:** a fair test needs CAMS forecasts issued by the end of yesterday. The free Open-Meteo archive starts in August 2022 and does not say when each value was forecast, so tomorrow's values may come from runs made tomorrow. The [Atmosphere Data Store](https://ads.atmosphere.copernicus.eu/datasets/cams-global-atmospheric-composition-forecasts) has forecasts from 2015 with their issue times, but needs an account.
**What:** an optimistic check with the free archive, to see whether the full test is worth doing. If tomorrow's values do leak, this flatters CAMS.

| Method | Days | Without CAMS | With CAMS | Gain (95% range) | Severe days |
|---|---|---|---|---|---|
| Correct SVR's forecast with the change CAMS expects | 1,127 | 12.89 | 12.68 | 0.21 (0.01 to 0.41) | 40.6 to 39.0 |
| CAMS as an input to SVR, trained only on days that have it | 587 | 18.99 | 21.39 | -2.40 (-4.00 to -0.97) | 67.8 to 79.1 |

These errors are not comparable with 14.27, because they cover fewer days. In the first method, one of the two years was corrected with a later year, which would not be possible in real use. The second method had only about a year to learn from.

**Result:** CAMS carries a little new information: the change it expects has a correlation of 0.23 with SVR's misses in Lahore and 0.17 in Islamabad. But even this optimistic check gains about 2% at best. We did not use it. With the full archive from 2015 a model could learn more, so this does not rule CAMS out.

## Step 12: an alarm for very polluted days

**Why:** the forecast is too low on the worst days, so a rule like "warn when the forecast passes the limit" misses some of them.
**What:** give the chance that tomorrow passes a level, and warn from 25%. That is the right point if a missed day is three times as bad as a false alarm. We set it from that reasoning and did not tune it.

**Which method:** we compared two new classifiers with a simple idea: take SVR's forecast and see how often its past misses would carry it over the level. The simple idea had the lowest error in the chances (Brier score, lower is better), so no new model is needed.

| Method | Hazardous (above 225.4) | Very unhealthy or worse (above 125.4) |
|---|---|---|
| SVR with its past misses | **0.0164** | **0.0339** |
| Logistic regression | 0.0187 | 0.0385 |
| Random Forest | 0.0194 | 0.0377 |

**Are the chances honest?** Mostly. For "very unhealthy or worse", days given 25 to 50% came true 35% of the time, and days above 75% came true 96%. For "hazardous", days given 25 to 50% came true 60% of the time, but there were only 20 of them.

**Days caught, with false alarms in brackets:**

| Level and city | Data | Bad days | Forecast above the limit | Alarm from 25% | Same as today |
|---|---|---|---|---|---|
| Hazardous, Lahore | Tuning years | 113 | 98 (22) | **110** (28) | 94 (17) |
| Hazardous, Lahore | Winter 2024-25 | 55 | 49 (9) | **54** (17) | 44 (11) |
| Hazardous, Lahore | Live replay 2026 | 9 | 5 (3) | **9** (8) | 5 (4) |
| Very unhealthy or worse, Islamabad | Tuning years | 56 | 45 (11) | **50** (34) | 44 (11) |
| Very unhealthy or worse, Islamabad | Winter 2024-25 | 24 | 15 (6) | **20** (13) | 16 (8) |

**Result:** the alarm catches more bad days in every row, at the cost of more false alarms. The forecast itself did not change.

- **Islamabad's hazardous days cannot be warned of.** There were only 3 in the tuning years and the test winter, and every rule missed all of them.
- **Be careful:** the method was chosen on the tuning years, but the winter and the replay had been looked at in earlier steps.
- The webpage shows the chance for each city, using the same code (`past_misses` and `chance_above` in `smogcast.py`). Lahore is warned of hazardous days and Islamabad of very unhealthy ones. The chance is saved every night with the forecast.

## Step 13: a likely range that holds

**Why:** the page said its likely range held on 8 of 10 days. But the range was the middle 80% of the 2026 replay, checked on that same replay, so it had to hold on 8 of 10 days there.
**What:** we checked it on other days, and compared it with a range made from the past misses that the alarm uses (step 12). Those come only from days before the ones being checked.

| Share of days inside the range (aim: 80%) | From the replay | From past misses |
|---|---|---|
| Tuning years, 1,430 days | 61% | **80%** |
| Winter 2024-25, 278 days | 69% | **85%** |
| Live replay 2026, 198 days | 80%, its own days | 92% |

**Result:** the first range was too narrow. The page now uses past misses. The high end is 1.74 times the low end, against 1.38 in Islamabad and 1.54 in Lahore before.

- The forecast itself did not change.
- The new range was a little too wide in the 2026 replay. We kept it, because narrowing it to fit the replay would repeat the first mistake.

## Step 14: ten more cities as extra training data

**Why:** with half of the training days the tuning error is 14.66, and with all of them 14.27 (step 15). It was still falling, so more days might help. Step 8 found a small gain from Peshawar.
**What:** US monitors in ten cities, with the same cleaning, weather and inputs. Extra days are always earlier than the days being forecast, and errors are measured only on Lahore and Islamabad. "Change" means the model learns tomorrow's PM2.5 divided by today's.

SVR with its present settings, extra days counting fully:

| Extra cities | Level | Change |
|---|---|---|
| None | 14.27 | 14.21 |
| Peshawar | 14.09 | **14.00** |
| Delhi | 14.49 | 14.43 |
| Peshawar, Delhi, Dhaka and Kathmandu | 14.43 | 14.41 |
| All ten | 14.48 | 14.50 |

**Result:** more days help only when the city is like ours. Peshawar with "change" gains 0.27, with a 95% range of 0.02 to 0.55.

- **It is the best of 78 versions**, so part of the gain may be luck. The range does not allow for that.
- Severe days did not improve (45.3 against 44.8).
- Ridge got worse with every group of cities.
- **On fresh days it did worse.** In September to December 2026 its error was 11.63, against 11.20 for the present model (step 17). So we did not use it.

## Step 15: smaller ideas, and how far the error could fall

**What:** one change at a time to the chosen SVR.

| Idea | Tuning error | Gain (95% range) |
|---|---|---|
| Change from today | 14.21 | 0.07 (-0.04 to 0.19) |
| Seven other pairs of C and gamma | 14.28 at best | -0.01 (-0.14 to 0.13) |
| Two other values of epsilon | 14.29 at best | -0.02 (-0.22 to 0.20) |
| Wind forecasts in 8 places around the cities | 14.29 | -0.01 (-0.34 to 0.34) |
| One model per city | 14.31 | -0.04 (-0.32 to 0.26) |
| More detail on how the evening is ending | 14.31 | -0.04 (-0.34 to 0.23) |
| Dirtier days count more, by square root | 14.46 | -0.19 (-0.34 to -0.05) |
| Dirtier days count more, in proportion | 15.14 | -0.87 (-1.29 to -0.46) |
| Tomorrow's actual weather (leaks, limit only) | 13.91 | 0.36 (-0.14 to 0.83) |

**Result:** nothing gave a clear gain. Even tomorrow's actual weather would gain only about 0.4, so a better weather forecast is not the way to a much lower error.

## Step 16: a fair test of the CAMS pollution forecast

**Why:** step 11 was only an optimistic check, because its free archive does not say when each forecast was made.
**What:** the official archive does. We used the forecast made at 5 am today, which is published by about 3 pm, for every day from June 2019. "Change" is CAMS's tomorrow against its own today. "All three" adds its level and its highest value.

| Model | Now | With CAMS's change | With all three |
|---|---|---|---|
| Ridge | 14.78 | 14.45 | 15.07 |
| KNN | 17.95 | 17.81 | 17.46 |
| SVR | 14.27 | **14.06** | 14.44 |
| Random Forest | 15.50 | 15.43 | 16.46 |
| MLP | 14.66 | 14.82 | 15.17 |

**Result:** SVR gained 0.21, with a 95% range of -0.09 to 0.52, so it could be luck. Its severe days got worse (46.3 against 44.8). Ridge gained 0.34 (0.15 to 0.53) but still did not beat the present SVR. We left CAMS out and did not score the winter test.

## Step 17: learning from the live sensors

**Why:** the US monitors have stopped, so the model has learned nothing from Lahore since February 2025.
**What:** add days measured by the live sensors since 22 February 2026, on the US scale. September to December 2026 is forecast month by month, and each month's model has seen only earlier days. Weather is ERA5, and readings run to midnight, so the numbers differ from the replay in step 7.

| Learned from | Both cities | Lahore | Islamabad |
|---|---|---|---|
| Tomorrow = today | 15.52 | 23.97 | 7.07 |
| US monitors only (present model) | 11.20 | 15.77 | 6.63 |
| Sensor days count fully | 11.04 | 15.70 | 6.37 |
| Sensor days count double | 10.90 | 15.55 | 6.25 |
| Sensor days count 4 times | 10.82 | 15.63 | 6.01 |
| Step 14's version, no sensor days | 11.63 | 16.30 | 6.96 |

**Result:** every version with sensor days did a little better, but the gain could be luck: 0.16 when they count fully, with a 95% range of -0.13 to 0.49. It is worth repeating after this winter, when the sensors will have seen a whole smog season.

- The sensors are converted to the US scale with data up to 5 December 2026, which overlaps these days. Every version shares that.
- Five of Lahore's 35 sensors could not be downloaded.

## Where the recorded results are

- Step 1: `results/first_run`
- Step 3: `results/second_run`
- Step 4: `results/third_run`
- Step 7, replay on live sensors: `results/live_replay.csv`
- Step 7, the current model: `results/model_comparison.csv` and `results/test_predictions.csv`
- Step 9: `results/time_of_day.csv` and, for the live sensors, `results/time_of_day_live.csv`
- Step 10: `results/mixing_height.csv`, made by `experiments/mixing_height.py`
- Step 11: `results/cams_forecast.csv`, made by `experiments/cams_forecast.py`
- Step 12: `results/hazard_methods.csv` and `results/hazard_alarm.csv`, made by `experiments/hazard_alarm.py`
- Step 13: `results/forecast_range.csv`, made by `experiments/forecast_range.py`
- Step 14: `results/more_cities.csv`, made by `experiments/more_cities.py`
- Step 15: `results/quick_checks.csv`, made by `experiments/quick_checks.py`
- Step 17: `results/live_training.csv`, made by `experiments/live_training.py`
- Step 16: `results/cams_archive.csv`, made by `experiments/cams_download.py` and `experiments/cams_archive.py`
