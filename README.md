# Engine Health Monitor: Failure Prediction from Sensor Time Series

Predicts whether diesel-engine emission-reduction equipment (DPF/SCR aftertreatment) will fail
within the next 48 hours, using hourly sensor time series. Built in Python with scikit-learn.

> **Data note:** the data is **simulated** (`src/generate_data.py`). It mimics run-to-failure
> behaviour of 30 engines (exhaust temperature, DPF pressure drop, NOx, SCR inlet temperature,
> urea flow) with a daily duty cycle, noise and a gradual degradation phase before failure.
> Results show the pipeline works; they are not claims about real equipment.

## What it does
1. **Simulates** run-to-failure sensor data for 30 engines (~26,500 hourly rows).
2. **Engineers time-series features** per engine, using only past data: rolling mean and std
   (6 h, 24 h windows) and 24 h trends for each sensor.
3. **Predicts failure within 48 h** with a Random Forest, evaluated on **unseen engines**
   (train on 21 engines, test on 9) to avoid leakage.
4. **Unsupervised baseline:** an Isolation Forest trained only on healthy-period data, scored on
   the same task.
5. **Measures warning lead time:** how many hours before failure a sustained alarm is raised.

## Results (seed 42)
| Metric | Value |
|---|---|
| Precision / Recall / F1 (failure class) | 0.895 / 0.810 / 0.851 |
| ROC-AUC (Random Forest) | 0.997 |
| ROC-AUC (Isolation Forest, no labels) | 0.980 |
| Engines warned before failure | 9 / 9 |
| Median warning lead time | 36 h |

Only about 5.6% of rows are in the failure window, so the classes are imbalanced. The model uses
`class_weight="balanced"`, and precision and recall are reported alongside AUC.

## Run it
```bash
pip install -r requirements.txt
python src/train.py
```
Outputs are saved to `outputs/`: `metrics.csv`, `feature_importance.png`, `risk_timeline.png`.

## Project structure
```
src/generate_data.py   # simulated run-to-failure sensor data
src/features.py        # causal rolling-window feature engineering
src/train.py           # training, evaluation, plots
```

## Limitations and next steps
- Simulated data is cleaner than real sensor data; real data would add missing values,
  sensor drift and operating-mode changes.
- Try a regression model for remaining useful life (RUL) and time-series models (ARIMA, LSTM).
- Compare against a MATLAB implementation of the feature pipeline.
