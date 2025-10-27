# 🌦️ Weather Data Analysis and Forecasting  
### Group Number: 16  
### Project Number: 10  

**Students:**  
- Jasmeen Kaur (MS23199)  
- Shagun Sandal (PH25004)  
- Aditi Mangesh Khambait (MS23065)  

---

## 🧠 Project Overview

This project implements a **Weather Data Analysis and Forecasting** framework using **Long Short-Term Memory (LSTM)** neural networks to predict rainfall from daily time-series data (IMD NetCDF sources).  

It features:
- Time-windowed sequence forecasting
- Monsoon-season-focused training
- Multi-step (multi-day) prediction
- Enhanced diagnostic and evaluation plots

The goal is to **analyze rainfall behavior**, **forecast short- and medium-term precipitation**, and provide **data-driven insights into monsoon variability**.

---

## ⚙️ Key Features

✅ **Multi-step forecasting** — Predict next *N* days (e.g., 7 or 30 days)  
✅ **Seasonal focus** — Restrict training to specific months (e.g., July–August)  
✅ **Advanced evaluation metrics** — MAE, RMSE, sMAPE  
✅ **Visual diagnostics:**  
- Training history  
- Example forecast  
- Rolling test predictions  
- QQ plot for residual normality  
- Confusion matrix for event prediction  
✅ **Metrics Table Export** — Saves results in `metrics_table.txt`  


---

## 📦 Dependencies

Ensure you have Python ≥ 3.8 and install the required libraries:

```bash
pip install numpy pandas matplotlib tensorflow netCDF4 scikit-learn seaborn
```

Optionally install Jupyter for interactive testing:

```bash
pip install jupyter
```

---

## 📁 Input Data Format

The model accepts a NetCDF file with daily rainfall or precipitation variable:

```
RF25_fldmean_1901_2020.nc
 ├── Dimensions: (time: 43830)
 ├── Variables:
 │   ├── time / valid_time
 │   └── RAINFALL (mm/day)
```

---

## 🚀 Usage

### Example 1: Basic 7-day Forecast
```bash
python lstm_rainfall_forecast.py \
  --nc_path "RF25_fldmean_1901_2020.nc" \
  --var_name "RAINFALL" \
  --lookback 60 \
  --horizon 7 \
  --epochs 10
```

### Example 2: 30-day Forecast (Monsoon Focus)
```bash
python lstm_rainfall_forecast.py \
  --nc_path "RF25_fldmean_1901_2020.nc" \
  --var_name "RAINFALL" \
  --lookback 60 \
  --horizon 30 \
  --months 7,8 \
  --filter_mode start \
  --epochs 30
```

---

## ⚙️ Optional Arguments

| Argument | Description | Default |
|-----------|--------------|----------|
| `--nc_path` | Path to NetCDF rainfall data | *Required* |
| `--var_name` | Variable name (e.g., RAINFALL) | *Required* |
| `--lookback` | Number of past days for input window | 60 |
| `--horizon` | Forecast window (number of days ahead) | 7 |
| `--epochs` | Training epochs | 10 |
| `--months` | Restrict dataset to given months (comma-separated) | None |
| `--filter_mode` | Month filter method: `start` or `all` | start |
| `--outdir` | Output directory for results | outputs/ |
| `--rain_threshold` | Rain intensity threshold (mm/day) for confusion metrics | 1.0 |
| `--style` | Matplotlib style (e.g., seaborn-v0_8-whitegrid) | seaborn-v0_8-whitegrid |

---

## 📊 Outputs

| File | Description |
|------|--------------|
| `training_history.png` | Loss and MAE curves |
| `example_test_forecast.png` | Visual comparison: prediction vs ground truth |
| `rolling_test_predictions.csv` | All rolling window test forecasts |
| `next{H}day_forecast.csv` | Predicted rainfall for next N days |
| `next{H}day_forecast.png` | Visualization of last 90 days + next N days forecast |
| `residual_qq.png` | QQ plot of model residuals (normality test) |
| `confusion_matrix.png` | Rain vs No-rain classification based on threshold |
| `test_metrics.json` | Machine-readable metric summary |
| `metrics_table.txt` | Nicely formatted metric table |

---

## 📈 Metrics Explained

| Metric | Meaning | Ideal |
|---------|----------|-------|
| **MAE** | Mean Absolute Error — average absolute difference between prediction and truth | ↓ Lower |
| **RMSE** | Root Mean Square Error — penalizes large deviations more heavily | ↓ Lower |
| **sMAPE** | Symmetric Mean Absolute Percentage Error — relative measure of accuracy | ↓ Lower (close to 0) |

Example printed metrics:

```
+---------+----------+
| Metric  |  Value   |
+---------+----------+
| MAE     | 1.02     |
| RMSE    | 1.61     |
| sMAPE   | 0.27     |
+---------+----------+
```

---

## 📊 Diagnostic Plots

1. **Training History** — Tracks loss and MAE across epochs  
2. **Example Forecast** — Overlay of predicted vs actual rainfall  
3. **QQ Plot** — Tests residuals for Gaussian distribution  
4. **Confusion Matrix** — Evaluates classification skill for rain/no-rain  
5. **Rolling Forecast Plot** — Shows multi-window temporal accuracy  

All plots use a consistent visual style (`--style seaborn-v0_8-whitegrid`) for readability.

---

## 🧩 Model Architecture

```
Input (lookback × features)
 ↓
LSTM(64)
 ↓
Dropout(0.2)
 ↓
Dense(32)
 ↓
Dense(horizon)
```

Lightweight, interpretable, and efficient for local CPU-based execution.

---

## 🌧️ Practical Notes

- For **monsoon-season focus**, use `--months 7,8`.  
- Increase `--epochs` to 50+ for longer forecast horizons (e.g., 30 days).  
- Adjust `--rain_threshold` to evaluate different rain intensity categories.  
- Consider normalizing rainfall using `log1p` for heavy-tailed distributions.

---

## 🧾 Citation and Acknowledgement

This project, **Weather Data Analysis and Forecasting**, was developed by:

- **Jasmeen Kaur (MS23199)**  
- **Shagun Sandal (PH25004)**  
- **Aditi Mangesh Khambait (MS23065)**  

**Group Number:** 16  
**Project Number:** 10  

**Thanks to IMD for providing the rainfall data.** 

Pai et al. (2014). Pai D.S., Latha Sridhar, Rajeevan M., Sreejith O.P., Satbhai N.S. and Mukhopadhyay B., 2014: Development of a new high spatial resolution (0.25° X 0.25°)Long period (1901-2010) daily gridded rainfall data set over India and its comparison with existing data sets over the region; MAUSAM, 65, 1(January 2014), pp1-18.



---


---
