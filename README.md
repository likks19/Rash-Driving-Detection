# Rash Driving Detection from Smartphone Sensor Data

Detecting aggressive driving from smartphone GPS and accelerometer data, scoring each trip for safety, and checking honestly how well the result generalises to drivers the model has never seen.

Built as a B.Tech minor project (Amity University, CSE – Data Science). Motivation: shared-mobility fleets (Yulu, Zypp) have little visibility into how riders behave, and phones already carry the sensors needed.

## What this project does

1. Loads the public **UAH-DriveSet** (smartphone GPS + accelerometer trips from 6 drivers, labelled NORMAL / DROWSY / AGGRESSIVE).
2. Resamples both sensors to a common 10 Hz clock, converts to SI units, and derives yaw rate from the yaw angle.
3. Cuts each trip into 4 s windows (2 s step) and extracts 16 features (speed, longitudinal/lateral acceleration, jerk, yaw rate, acceleration magnitude, speed x yaw rate).
4. Compares a rule baseline, Random Forest and XGBoost using **leave-one-driver-out** evaluation.
5. Aggregates window probabilities into a per-trip **safety score** (0 to 100) and checks that aggressive trips score lower than normal ones.

DROWSY trips are excluded: drowsy driving is unsafe in a different way and would blur the "rash" class. Final dataset: **10,463 windows from 28 trips, 6 drivers**, about 35 to 40% rash windows per driver.

## Results

### Window-level classification (leave-one-driver-out, mean ± std over 6 held-out drivers)

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Rule baseline (depth-2 decision tree) | 0.714 ± 0.071 | 0.627 ± 0.085 | 0.663 ± 0.057 | 0.624 ± 0.058 |
| Random Forest | 0.712 ± 0.043 | 0.678 ± 0.096 | 0.692 ± 0.063 | 0.791 ± 0.047 |
| XGBoost | 0.755 ± 0.040 | 0.632 ± 0.093 | 0.684 ± 0.053 | 0.804 ± 0.040 |

F1 differences between the three models are smaller than the spread across drivers, so they should be read as roughly tied. The ML models rank rash windows better (PR-AUC), though the baseline's PR-AUC is coarse because a depth-2 tree outputs only a few distinct probabilities.

### Trip-level safety score

Each trip's score is `100 x (1 - mean rash probability)`, using out-of-fold probabilities (every window is scored by a model that never saw that driver).

- Trip-level ROC-AUC (aggressive vs normal): **0.973** over 28 trips.
- Within motorway trips and within secondary-road trips, aggressive trips score lower than normal ones in nearly every case. One secondary-road pair is essentially tied.

![Safety score by label](reports/score_by_label.png)

Full per-trip scores: `reports/trip_scores.csv`.

### How much does the model rely on speed?

| | All features | No speed features |
|---|---|---|
| Window PR-AUC | 0.788 | 0.656 |
| Window F1 | 0.698 | 0.586 |
| Trip AUC (all) | 0.973 | 0.930 |
| Trip AUC (motorway) | 1.000 | 0.889 |
| Trip AUC (secondary) | 0.982 | 0.982 |

Speed contributes a lot at window level, and aggressive drivers are partly just faster. The model still finds clear signal from motion features alone (chance PR-AUC is about 0.37). Per-road trip AUCs rest on roughly a dozen trips each, so a single swapped pair moves them by several points.

![Feature importance](reports/feature_importance.png)

## Limitations

- **Label noise.** Each window inherits its whole trip's label, so calm stretches of an aggressive trip are labelled "rash". This caps achievable window-level accuracy.
- **Small data.** 6 drivers and 28 trips. Trip-level numbers are noisy and should not be over-interpreted.
- **Cars, not two-wheelers.** UAH-DriveSet was recorded in cars on Spanish roads, so transfer to shared e-scooters is untested.
- **Speed dependence.** See the ablation above.
- **Phone orientation not tested.** UAH provides filtered, orientation-corrected signals from a fixed mount, so robustness to phone placement (a research question in the original report) is not evaluated here.
- **No gyroscope in the dataset.** Yaw rate is computed by differentiating the yaw angle.

## Future work

- Real-time replay with smoothed, debounced alerts (detection delay and false alarms per hour)
- LSTM / Transformer comparison on raw sequences
- Own recordings and other datasets for cross-dataset and placement tests
- Pothole / speed-breaker handling for Indian roads
- Dashboard for fleet operators

## Project structure

```
src/data_loader.py   read a trip, resample to 10 Hz, SI units, parse driver/label/road from folder name
src/features.py      windowing and feature extraction, build_dataset()
notebooks/           exploration, model comparison, trip-level analysis
reports/             result tables and figures
data/raw/            dataset (not included, see below)
```

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

1. Download UAH-DriveSet (link and licence below) and unzip into `data/raw/UAH-DRIVESET-v1/`.
2. Run the notebooks in `notebooks/` from top to bottom. `features.csv` is written to `data/processed/`.

## Dataset and citation

UAH-DriveSet: Romera, E., Bergasa, L. M., Arroyo, R. "Need Data for Driver Behaviour Analysis? Presenting the Public UAH-DriveSet." IEEE ITSC, 2016.

## Dataset and citation

UAH-DriveSet: http://www.robesafe.com/personal/eduardo.romera/uah-driveset

Romera, E., Bergasa, L. M., Arroyo, R. "Need Data for Driver Behaviour Analysis? Presenting the Public UAH-DriveSet." IEEE ITSC, 2016, pp. 387-392. DOI: 10.1109/ITSC.2016.7795584

Licence: free for non-commercial use (research, teaching, personal experimentation), provided the dataset is cited. The dataset and modified versions of it may not be redistributed, so **this repository contains no dataset files**. Only code and abstract results (figures and per-trip scores) are included. This project is non-commercial.


