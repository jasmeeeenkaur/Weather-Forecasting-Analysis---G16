#!/usr/bin/env python3
"""
Train an LSTM on daily rainfall (single grid-point) to predict the next N days,
with optional **monsoon-month focus**, beautified plots, **QQ plot**, and a
**confusion-matrix plot** for rain/no-rain events.

Tested with: Python 3.8–3.11, tensorflow==2.13.x/2.15.x, xarray, netCDF4,
numpy, pandas, scikit-learn, matplotlib, scipy, joblib.

Usage (example, Jul–Aug focus, 30-day horizon):
  python lstm_next_7day_rainfall_forecast.py \
    --nc_path "/home/user/Downloads/RF25_fldmean_1901_2020.nc" \
    --var_name "RAINFALL" \
    --lookback 60 \
    --horizon 30 \
    --months 7,8 \
    --filter_mode start \
    --rain_threshold 1.0 \
    --style seaborn-v0_8-whitegrid \
    --epochs 30

Outputs will be written into ./outputs/
"""

import argparse
import json
import os
from dataclasses import dataclass, asdict
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, confusion_matrix, classification_report
from joblib import dump
import matplotlib.pyplot as plt
import matplotlib as mpl
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from scipy import stats

# -------------------------
# Reproducibility helpers
# -------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


@dataclass
class Config:
    nc_path: str
    var_name: str = "RAINFALL"
    lookback: int = 60
    horizon: int = 7
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    batch_size: int = 64
    lr: float = 1e-3
    epochs: int = 100
    hidden_units: int = 64
    dense_units: int = 32
    dropout: float = 0.2
    use_time_features: bool = True  # adds sin/cos day-of-year seasonality
    log1p_transform: bool = True    # log1p to reduce skew in rainfall
    months: Optional[List[int]] = None  # e.g., [7,8]
    filter_mode: str = "start"       # "start" or "all"
    rain_threshold: float = 1.0       # mm/day for event classification
    style: Optional[str] = "seaborn-v0_8-whitegrid"  # plotting style
    outdir: str = "outputs"


# -------------------------
# Plot aesthetics
# -------------------------

def ensure_style(style: Optional[str]):
    try:
        if style:
            plt.style.use(style)
    except Exception:
        plt.style.use('default')
    mpl.rcParams.update({
        'figure.dpi': 140,
        'savefig.dpi': 160,
        'font.size': 11,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.autolayout': True,
    })


# -------------------------
# Data utilities
# -------------------------

def load_series(nc_path: str, var_name: str) -> pd.Series:
    """Read NetCDF (single-point daily rainfall) into a pandas Series with datetime index."""
    ds = xr.open_dataset(nc_path, decode_times=True, use_cftime=True)
    if var_name not in ds:
        raise KeyError(f"Variable '{var_name}' not found. Available: {list(ds.data_vars)}")

    da = ds[var_name].squeeze()

    # Ensure time dimension exists and is sorted
    if 'time' not in da.dims:
        # Some CDO-produced files use 'valid_time' or similar
        for tname in ['valid_time', 'Time', 'DATE', 'TIME']:
            if tname in da.coords:
                da = da.rename({tname: 'time'})
                break
    if 'time' not in da.dims:
        raise ValueError("No time coordinate found. Expected 'time' or 'valid_time'.")

    da = da.sortby('time')

    # Convert cftime to numpy datetime64 for pandas
    time_index = xr.coding.cftimeindex.CFTimeIndex(da['time'].values)
    time_index = pd.to_datetime(time_index.to_datetimeindex())

    values = np.asarray(da.values).reshape(-1)
    # Replace negative rainfall (if any) with zeros
    values = np.where(values < 0, 0.0, values)

    s = pd.Series(values, index=time_index, name=var_name)
    ds.close()
    return s


def make_features(series: pd.Series, use_time_features: bool) -> pd.DataFrame:
    df = pd.DataFrame({"rain": series})
    if use_time_features:
        doy = df.index.dayofyear
        # Sin/Cos encodings for seasonal cycle (365-day)
        df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def train_val_test_split_by_ratio(n: int, train_ratio: float, val_ratio: float) -> Tuple[slice, slice, slice]:
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    return slice(0, train_end), slice(train_end, val_end), slice(val_end, n)


def _window_ok(dates: pd.DatetimeIndex, start_i: int, horizon: int, months: Optional[List[int]], mode: str) -> bool:
    """Return True if the window starting at start_i (predicting next horizon steps) matches month filter.
    mode="start": only the first target day (t+1) must be in months.
    mode="all": all horizon target days must be in months.
    If months is None/empty, always True.
    """
    if not months:
        return True
    # indices of targets: start_i .. start_i + horizon - 1 (since target y is y[i:i+horizon])
    target_idx = [start_i + h for h in range(horizon)]
    if mode == 'start':
        m = dates[target_idx[0]].month
        return m in months
    else:  # 'all'
        for ti in target_idx:
            if ti >= len(dates):
                return False
            if dates[ti].month not in months:
                return False
        return True


def build_sequences(X: np.ndarray, y: np.ndarray, dates: pd.DatetimeIndex, lookback: int, horizon: int,
                    months: Optional[List[int]] = None, filter_mode: str = 'start'):
    """Construct sliding windows of length `lookback` to predict next `horizon` targets.
    Keep only windows whose targets satisfy the month filter.
    Returns: X_seq (M, lookback, n_features), y_seq (M, horizon)
    """
    n = len(X)
    xs, ys = [], []
    for i in range(lookback, n - horizon + 1):
        if _window_ok(dates, i, horizon, months, filter_mode):
            xs.append(X[i - lookback:i, :])
            ys.append(y[i:i + horizon, 0])
    if len(xs) == 0:
        return np.empty((0, lookback, X.shape[1])), np.empty((0, horizon))
    return np.array(xs), np.array(ys)


# -------------------------
# Model
# -------------------------

def make_model(input_timesteps: int, n_features: int, horizon: int, cfg: Config) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(input_timesteps, n_features)),
        layers.LSTM(cfg.hidden_units),
        layers.Dropout(cfg.dropout),
        layers.Dense(cfg.dense_units, activation='relu'),
        layers.Dense(horizon)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.lr),
                  loss='mse',
                  metrics=['mae'])
    return model


# -------------------------
# Metrics + Plots
# -------------------------

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denom != 0
    s = np.zeros_like(denom)
    s[mask] = np.abs(y_true[mask] - y_pred[mask]) / denom[mask]
    return float(np.mean(s))


def print_and_save_metrics_table(metrics: dict, outdir: str):
    # Pretty text table for quick run-to-run comparisons
    keys = ["MAE", "RMSE", "sMAPE"]
    widths = {k: max(len(k), 8) for k in keys}
    fmt = lambda v: "None" if v is None else f"{v:.4f}"
    lines = []
    border = "+---------+----------+"
    lines.append(border)
    lines.append("| {:<7} | {:<8} |".format("Metric", "Value"))
    lines.append(border)
    for k in keys:
        lines.append("| {:<7} | {:<8} |".format(k, fmt(metrics.get(k))))
    lines.append(border)
    table = "".join(lines)
    print(table)
    with open(os.path.join(outdir, 'metrics_table.txt'), 'w') as f:
        f.write(table + "")


def plot_training(history, outdir):
    plt.figure()
    plt.plot(history.history['loss'], label='Train MSE')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Val MSE')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History')
    plt.legend(frameon=False)
    plt.savefig(os.path.join(outdir, 'training_history.png'))
    plt.close()


def plot_example_forecast(dates, true_series, pred_series, start_idx, horizon, outpath):
    """Plot a single example forecast window safely across pandas/matplotlib versions."""
    # Convert to numpy to avoid pandas/mpl multidimensional indexing quirks
    import numpy as _np
    import pandas as _pd
    t_idx = dates[start_idx:start_idx + horizon]
    if isinstance(t_idx, (_pd.DatetimeIndex, _pd.Index)):
        t = _np.array(t_idx.to_numpy())
    else:
        t = _np.array(t_idx)

    y_true_slice = _np.asarray(true_series[start_idx:start_idx + horizon])
    y_pred_slice = _np.asarray(pred_series[start_idx:start_idx + horizon])

    plt.figure()
    plt.plot(t, y_true_slice, marker='o', label='Truth')
    plt.plot(t, y_pred_slice, marker='x', label='Prediction')
    plt.xlabel('Date')
    plt.ylabel('Rainfall')
    plt.title('Example Forecast (Test)')
    plt.legend(frameon=False)
    plt.savefig(outpath)
    plt.close()


def plot_residual_qq(y_true_lin: np.ndarray, y_pred_lin: np.ndarray, outpath: str):
    resid = (y_true_lin.flatten() - y_pred_lin.flatten())
    plt.figure()
    stats.probplot(resid, dist="norm", plot=plt)
    plt.title('Residual QQ Plot')
    plt.savefig(outpath)
    plt.close()


def plot_confusion(y_true_lin: np.ndarray, y_pred_lin: np.ndarray, threshold: float, outpath: str):
    # Event = rain >= threshold
    y_true_evt = (y_true_lin.flatten() >= threshold).astype(int)
    y_pred_evt = (y_pred_lin.flatten() >= threshold).astype(int)
    cm = confusion_matrix(y_true_evt, y_pred_evt, labels=[0,1])
    # Plot heatmap-like confusion matrix
    plt.figure()
    im = plt.imshow(cm, interpolation='nearest', aspect='auto')
    plt.title(f'Confusion Matrix (threshold = {threshold} mm)')
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['No Rain', 'Rain'])
    plt.yticks(tick_marks, ['No Rain', 'Rain'])
    # Annotate
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'), ha="center", va="center")
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


# -------------------------
# Main pipeline
# -------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nc_path', type=str, required=True)
    parser.add_argument('--var_name', type=str, default='RAINFALL')
    parser.add_argument('--lookback', type=int, default=60)
    parser.add_argument('--horizon', type=int, default=7)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden_units', type=int, default=64)
    parser.add_argument('--dense_units', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--no_time_features', action='store_true', help='Disable seasonal time features')
    parser.add_argument('--no_log1p', action='store_true', help='Disable log1p transform')
    parser.add_argument('--months', type=str, default='', help='Comma-separated months for target windows, e.g. "7,8"')
    parser.add_argument('--filter_mode', type=str, default='start', choices=['start','all'], help='start: t+1 month in set; all: all horizon days in set')
    parser.add_argument('--rain_threshold', type=float, default=1.0, help='mm/day threshold for event classification in confusion matrix')
    parser.add_argument('--style', type=str, default='seaborn-v0_8-whitegrid', help='matplotlib style name')
    parser.add_argument('--outdir', type=str, default='outputs')
    args = parser.parse_args()

    months = [int(m.strip()) for m in args.months.split(',') if m.strip()] if args.months else None

    cfg = Config(
        nc_path=args.nc_path,
        var_name=args.var_name,
        lookback=args.lookback,
        horizon=args.horizon,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        hidden_units=args.hidden_units,
        dense_units=args.dense_units,
        dropout=args.dropout,
        use_time_features=not args.no_time_features,
        log1p_transform=not args.no_log1p,
        months=months,
        filter_mode=args.filter_mode,
        rain_threshold=args.rain_threshold,
        style=args.style,
        outdir=args.outdir,
    )

    os.makedirs(cfg.outdir, exist_ok=True)
    with open(os.path.join(cfg.outdir, 'config.json'), 'w') as f:
        json.dump(asdict(cfg), f, indent=2)

    ensure_style(cfg.style)

    print("Loading series...")
    series = load_series(cfg.nc_path, cfg.var_name)
    print(series.head())
    print(series.tail())

    # Optional transform for skew
    if cfg.log1p_transform:
        series_transformed = np.log1p(series)
    else:
        series_transformed = series.copy()

    # Features
    df = make_features(series_transformed, cfg.use_time_features)

    # Target is the (transformed) rain itself
    target = df[['rain']].copy()

    # Time-aware split
    n = len(df)
    train_sl, val_sl, test_sl = train_val_test_split_by_ratio(n, cfg.train_ratio, cfg.val_ratio)

    X_train = df.iloc[train_sl].values
    X_val = df.iloc[val_sl].values
    X_test = df.iloc[test_sl].values

    y_train = target.iloc[train_sl].values
    y_val = target.iloc[val_sl].values
    y_test = target.iloc[test_sl].values

    dates_train = df.index[train_sl]
    dates_val = df.index[val_sl]
    dates_test = df.index[test_sl]

    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train)

    X_train_sc = x_scaler.transform(X_train)
    X_val_sc = x_scaler.transform(X_val)
    X_test_sc = x_scaler.transform(X_test)

    y_train_sc = y_scaler.transform(y_train)
    y_val_sc = y_scaler.transform(y_val)
    y_test_sc = y_scaler.transform(y_test)

    # Build sliding windows for each split with month filtering
    Xtr_seq, Ytr_seq = build_sequences(X_train_sc, y_train_sc, dates_train, cfg.lookback, cfg.horizon,
                                       months=cfg.months, filter_mode=cfg.filter_mode)

    # For val and test, preserve continuity by stacking a tail from prior split
    X_val_stack = np.vstack([X_train_sc[-cfg.lookback:], X_val_sc])
    y_val_stack = np.vstack([y_train_sc[-cfg.lookback:], y_val_sc])
    dates_val_stack = dates_train[-cfg.lookback:].append(dates_val)

    Xva_seq, Yva_seq = build_sequences(X_val_stack, y_val_stack, dates_val_stack, cfg.lookback, cfg.horizon,
                                       months=cfg.months, filter_mode=cfg.filter_mode)

    X_test_stack = np.vstack([X_train_sc[-cfg.lookback:], X_val_sc, X_test_sc])
    y_test_stack = np.vstack([y_train_sc[-cfg.lookback:], y_val_sc, y_test_sc])
    dates_test_stack = dates_train[-cfg.lookback:].append(dates_val).append(dates_test)

    Xte_seq, Yte_seq = build_sequences(X_test_stack, y_test_stack, dates_test_stack, cfg.lookback, cfg.horizon,
                                       months=cfg.months, filter_mode=cfg.filter_mode)

    n_features = Xtr_seq.shape[-1] if Xtr_seq.size else X_train_sc.shape[-1]

    print(f"Train windows: {Xtr_seq.shape}, Val windows: {Xva_seq.shape}, Test windows: {Xte_seq.shape}")
    if Xtr_seq.size == 0:
        raise RuntimeError("No training windows after applying month filter. Try relaxing --months or --filter_mode, or smaller lookback/horizon.")

    # Model
    model = make_model(cfg.lookback, n_features, cfg.horizon, cfg)
    model.summary()

    cbs = [
        callbacks.EarlyStopping(patience=12, restore_best_weights=True, monitor='val_loss'),
        callbacks.ReduceLROnPlateau(patience=6, factor=0.5, min_lr=1e-5)
    ]

    history = model.fit(
        Xtr_seq, Ytr_seq,
        validation_data=(Xva_seq, Yva_seq) if Xva_seq.size else None,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        verbose=2,
        callbacks=cbs
    )

    # Save model & scalers
    model_path = os.path.join(cfg.outdir, 'lstm_nextN_model.keras')
    model.save(model_path)
    dump(x_scaler, os.path.join(cfg.outdir, 'x_scaler.joblib'))
    dump(y_scaler, os.path.join(cfg.outdir, 'y_scaler.joblib'))

    # Plots
    plot_training(history, cfg.outdir)

    # Evaluate on test (only if we have filtered test windows)
    if Xte_seq.size:
        Yte_pred_sc = model.predict(Xte_seq)
        Yte_pred = y_scaler.inverse_transform(Yte_pred_sc)
        Yte_true = y_scaler.inverse_transform(Yte_seq)
        if cfg.log1p_transform:
            Yte_pred_lin = np.expm1(Yte_pred)
            Yte_true_lin = np.expm1(Yte_true)
        else:
            Yte_pred_lin = Yte_pred
            Yte_true_lin = Yte_true

        mae = mean_absolute_error(Yte_true_lin.flatten(), Yte_pred_lin.flatten())
        _rmse = rmse(Yte_true_lin.flatten(), Yte_pred_lin.flatten())
        _smape = smape(Yte_true_lin.flatten(), Yte_pred_lin.flatten())
        metrics = {"MAE": mae, "RMSE": _rmse, "sMAPE": _smape}
    else:
        Yte_true_lin = np.array([])
        Yte_pred_lin = np.array([])
        metrics = {"MAE": None, "RMSE": None, "sMAPE": None}

    with open(os.path.join(cfg.outdir, 'test_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print("Test metrics:", metrics)
    print_and_save_metrics_table(metrics, cfg.outdir)

    # Diagnostic plots on test
    if Yte_true_lin.size and Yte_pred_lin.size:
        plot_residual_qq(Yte_true_lin, Yte_pred_lin, os.path.join(cfg.outdir, 'residual_qq.png'))
        plot_confusion(Yte_true_lin, Yte_pred_lin, cfg.rain_threshold, os.path.join(cfg.outdir, 'confusion_matrix.png'))

    # Plot an example forecast window from filtered test set
    try:
        if Xte_seq.size:
            mid_w = Xte_seq.shape[0] // 2
            Yte_pred_sc = model.predict(Xte_seq[mid_w:mid_w+1])
            Yte_pred = y_scaler.inverse_transform(Yte_pred_sc)
            Yte_true = y_scaler.inverse_transform(Yte_seq[mid_w:mid_w+1])
            if cfg.log1p_transform:
                ex_pred = np.expm1(Yte_pred[0])
                ex_true = np.expm1(Yte_true[0])
            else:
                ex_pred = Yte_pred[0]
                ex_true = Yte_true[0]

            start_date = dates_test_stack[cfg.lookback + mid_w]
            full_pos = series.index.get_loc(start_date)
            true_tmp = np.zeros(len(series))
            pred_tmp = np.zeros(len(series))
            true_tmp[full_pos:full_pos + cfg.horizon] = ex_true
            pred_tmp[full_pos:full_pos + cfg.horizon] = ex_pred
            example_plot_path = os.path.join(cfg.outdir, 'example_test_forecast.png')
            plot_example_forecast(series.index, true_tmp, pred_tmp, full_pos, cfg.horizon, example_plot_path)
    except Exception as e:
        print(f"Skipping example forecast plot due to: {e}")

    # -----------------
    # Rolling predictions over val+test tail (filtered to requested months)
    # -----------------
    tail_len = len(X_val) + len(X_test)
    tail_feats = make_features(series_transformed, cfg.use_time_features).values[-(tail_len + cfg.lookback):]
    tail_X_sc = x_scaler.transform(tail_feats)

    tail_dates = df.index[-(tail_len + cfg.lookback):]
    tail_y_sc = np.vstack([y_train_sc[-cfg.lookback:], y_val_sc, y_test_sc])[-(tail_len + cfg.lookback):]
    tail_Xseq, tail_Yseq = build_sequences(tail_X_sc, tail_y_sc, tail_dates, cfg.lookback, cfg.horizon,
                                           months=cfg.months, filter_mode=cfg.filter_mode)
    tail_pred = model.predict(tail_Xseq) if tail_Xseq.size else np.empty((0, cfg.horizon))
    tail_pred_inv = y_scaler.inverse_transform(tail_pred) if tail_pred.size else tail_pred
    if cfg.log1p_transform and tail_pred_inv.size:
        tail_pred_inv = np.expm1(tail_pred_inv)

    start_dates = []
    preds = []
    for w in range(tail_pred_inv.shape[0]):
        t1_date = tail_dates[cfg.lookback + w]
        if t1_date not in series.index:
            continue
        full_pos = series.index.get_loc(t1_date)
        if full_pos + cfg.horizon <= len(series):
            start_dates.append(t1_date)
            preds.append(tail_pred_inv[w].tolist())

    outcsv = os.path.join(cfg.outdir, 'rolling_test_predictions.csv')
    cols = {f"t+{h}": [row[h-1] for row in preds] for h in range(1, cfg.horizon+1)}
    df_pred = pd.DataFrame({"window_start": start_dates, **cols})
    df_pred.to_csv(outcsv, index=False)

    # -----------------
    # Final N-day forecast after the last observed day (N = horizon)
    # -----------------
    print(f"Generating final {cfg.horizon}-day forecast after last date...")
    full_feats = make_features(series_transformed, cfg.use_time_features)
    full_X_sc = x_scaler.transform(full_feats.values)
    last_window = full_X_sc[-cfg.lookback:, :]
    last_window = np.expand_dims(last_window, axis=0)

    nextN_sc = model.predict(last_window)[0]
    nextN = y_scaler.inverse_transform(nextN_sc.reshape(1, -1))[0]
    if cfg.log1p_transform:
        nextN = np.expm1(nextN)

    last_date = series.index[-1]
    next_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=cfg.horizon, freq='D')
    forecast_df = pd.DataFrame({"date": next_dates, "forecast_rain": nextN})
    forecast_csv = os.path.join(cfg.outdir, f'next{cfg.horizon}day_forecast.csv')
    forecast_png = os.path.join(cfg.outdir, f'next{cfg.horizon}day_forecast.png')
    forecast_df.to_csv(forecast_csv, index=False)

    # History + forecast plot (NumPy arrays for safety)
    hist_x = np.array(series.index[-90:].to_numpy())
    hist_y = np.asarray(series.values[-90:])
    fut_x = np.array(next_dates.to_numpy())
    fut_y = np.asarray(nextN)

    plt.figure()
    plt.plot(hist_x, hist_y, label='History (last 90d)')
    plt.plot(fut_x, fut_y, marker='o', label=f'Forecast (next {cfg.horizon}d)')
    plt.xlabel('Date')
    plt.ylabel('Rainfall (mm)')
    title_suffix = ' (trained on filtered months)' if cfg.months else ''
    plt.title(f'Next {cfg.horizon}-day Rainfall Forecast' + title_suffix)
    plt.legend(frameon=False)
    plt.savefig(forecast_png)
    plt.close()

    print(f"Saved: {model_path}")
    print(f"Saved scalers to {cfg.outdir}")
    print(f"Saved training plot, diagnostics (QQ, confusion), example forecast, rolling predictions, and {cfg.horizon}-day forecast in {cfg.outdir}")


if __name__ == '__main__':
    main()

