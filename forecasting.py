"""Функции для обучения, оценки и визуализации моделей прогнозирования из hw2.ipynb."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing


HORIZONS_CONFIG = {
    "daily": {"horizons": [1, 7, 31, 61], "seasonal_period": 7},
    "weekly": {"horizons": [1, 4, 8], "seasonal_period": 1},
    "monthly": {"horizons": [1, 2], "seasonal_period": 1},
}


def split_train_test(series, horizon: int) -> tuple[pd.Series, pd.Series]:
    return series.iloc[:-horizon].copy(), series.iloc[-horizon:].copy()


def compute_mase(y_true, y_pred, y_train, seasonal_period: int = 1) -> float:
    train_vals = np.asarray(y_train, dtype=float)
    scale = np.mean(np.abs(train_vals[seasonal_period:] - train_vals[:-seasonal_period]))
    mae = np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)))
    return float(mae / scale) if scale > 0 else np.nan


def compute_metrics(y_true, y_pred, y_train, seasonal_period: int = 1) -> dict[str, float]:
    yt = y_true.to_numpy(dtype=float)
    yp = y_pred.to_numpy(dtype=float)
    return {
        "MAE": float(np.mean(np.abs(yt - yp))),
        "RMSE": float(np.sqrt(np.mean((yt - yp) ** 2))),
        "MASE": compute_mase(yt, yp, y_train, seasonal_period=seasonal_period),
    }


def evaluate_horizons(train, test, forecasts: dict[str, pd.Series], horizons: list[int], seasonal_period: int = 1) -> pd.DataFrame:
    rows = []
    for h in horizons:
        y_true_h = test.iloc[:h]
        for model_name, pred in forecasts.items():
            y_pred_h = pred.iloc[:h]
            metrics = compute_metrics(
                y_true_h,
                y_pred_h,
                train,
                seasonal_period=seasonal_period,
            )
            rows.append({
                "Horizon": h,
                "Model": model_name,
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "MASE": metrics["MASE"],
            })
    return pd.DataFrame(rows)


def plot_train_test_splits(series_dict: dict[str, pd.Series], horizons_cfg: dict[str, dict]) -> None:
    """Отображает разбиение Train / Test для всех трёх уровней агрегации."""
    fig, axes = plt.subplots(3, 1, figsize=(15, 11))
    titles = {
        "daily": "Daily Sales: Train / Test split",
        "weekly": "Weekly Sales: Train / Test split",
        "monthly": "Monthly Sales: Train / Test split",
    }
    for ax, freq in zip(axes, ["daily", "weekly", "monthly"]):
        s = series_dict[freq]
        max_h = max(horizons_cfg[freq]["horizons"])
        train, test = split_train_test(s, max_h)
        ax.plot(train.index, train.values, label=f"Train ({len(train)})")
        ax.plot(test.index, test.values, label=f"Test ({len(test)})", color="orange")
        ax.axvline(test.index[0], color="red", linestyle="--")
        ax.set_title(titles[freq])
        ax.set_ylabel("Quantity")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_forecasts(train, test, forecasts: dict[str, pd.Series], title: str, tail_len: int | None = None) -> None:
    train_view = train.iloc[-tail_len:] if tail_len is not None else train
    colors = {
        "SARIMA / ARIMA": "tab:red",
        "Exponential Smoothing": "tab:blue",
        "CatBoost": "tab:green",
    }

    plt.figure(figsize=(15, 5))
    plt.plot(train_view.index, train_view.values, label="Train", color="gray", alpha=0.8)
    plt.plot(test.index, test.values, label="Actual (Test)", color="black", linewidth=2)

    for model_name, pred in forecasts.items():
        plt.plot(
            pred.index,
            pred.values,
            label=model_name,
            color=colors.get(model_name),
            linestyle="--" if "CatBoost" in model_name else "-",
            marker="o" if len(test) <= 10 else None,
            linewidth=1.8,
        )

    plt.axvline(test.index[0], color="red", linestyle=":", alpha=0.7)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Quantity")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_horizon_metrics(metrics_df: pd.DataFrame, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for model_name, grp in metrics_df.groupby("Model"):
        grp = grp.sort_values("Horizon")
        axes[0].plot(grp["Horizon"], grp["MASE"], marker="o", label=model_name)
        axes[1].plot(grp["Horizon"], grp["MAE"], marker="o", label=model_name)

    axes[0].axhline(1.0, color="gray", linestyle="--", alpha=0.7, label="Naive baseline (MASE=1)")
    axes[0].set_title(f"{title} — MASE по горизонтам")
    axes[0].set_xlabel("Горизонт (шаги)")
    axes[0].set_ylabel("MASE")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title(f"{title} — MAE по горизонтам")
    axes[1].set_xlabel("Горизонт (шаги)")
    axes[1].set_ylabel("MAE (шт.)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.show()


def fit_best_arima(train, candidate_orders: list[tuple[int, int, int]],
    candidate_seasonal_orders: list[tuple[int, int, int, int]] | None = None):
    """Подбирает ARIMA/SARIMA модель на train по минимальному AIC."""
    seasonal_list = candidate_seasonal_orders or [(0, 0, 0, 0)]
    best_aic = np.inf
    best_res = None
    best_spec = None

    for order in candidate_orders:
        for s_order in seasonal_list:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = ARIMA(train, order=order, seasonal_order=s_order).fit()
                if res.aic < best_aic:
                    best_aic = res.aic
                    best_res = res
                    best_spec = (order, s_order)
            except Exception:
                continue

    if best_res is None:
        raise RuntimeError("Не удалось обучить ни одну спецификацию ARIMA.")
    return best_res, best_spec, best_aic


def forecast_arima(model_res, test_index: pd.DatetimeIndex) -> pd.Series:
    raw_pred = model_res.forecast(steps=len(test_index))
    return pd.Series(np.clip(raw_pred.to_numpy(dtype=float), 0.0, None), index=test_index)


def fit_and_forecast_es(train, test_index, trend = None, damped_trend = False, seasonal = None, seasonal_periods = None):
    model = ExponentialSmoothing(
        train,
        trend=trend,
        damped_trend=damped_trend,
        seasonal=seasonal,
        seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    )
    res = model.fit(optimized=True)
    raw_pred = res.forecast(len(test_index))
    pred = pd.Series(np.clip(raw_pred.to_numpy(dtype=float), 0.0, None), index=test_index)
    return res, pred


def make_features(y: pd.Series, freq: str) -> pd.DataFrame:
    """Формирует лаговые, скользящие и календарные признаки в зависимости от частоты ряда."""
    df_feat = pd.DataFrame({"y": y})

    if freq == "daily":
        lags = [1, 2, 3, 7, 14, 21, 28]
        windows = [7, 14, 28]
        df_feat["dayofweek"] = df_feat.index.dayofweek
        df_feat["is_weekend"] = (df_feat.index.dayofweek >= 5).astype(int)
        df_feat["month"] = df_feat.index.month
    elif freq == "weekly":
        lags = [1, 2, 3, 4]
        windows = [2, 4]
        df_feat["month"] = df_feat.index.month
        df_feat["weekofyear"] = df_feat.index.isocalendar().week.astype(int)
    elif freq == "monthly":
        lags = [1, 2]
        windows = [2]
        df_feat["month"] = df_feat.index.month
    else:
        raise ValueError(f"Неизвестная частота: {freq}")

    for lag in lags:
        df_feat[f"lag_{lag}"] = df_feat["y"].shift(lag)

    for w in windows:
        df_feat[f"rolling_mean_{w}"] = df_feat["y"].shift(1).rolling(w).mean()
        df_feat[f"rolling_std_{w}"] = df_feat["y"].shift(1).rolling(w).std()

    return df_feat


def fit_catboost(train, freq: str, iterations: int = 350, depth: int = 4, learning_rate: float = 0.03, loss_function: str = "MAE"):
    feats = make_features(train, freq).dropna()
    X_train = feats.drop(columns="y")
    y_train = feats["y"]

    model = CatBoostRegressor(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        l2_leaf_reg=5,
        loss_function=loss_function,
        verbose=False,
        random_seed=42,
        allow_writing_files=False,
    )
    model.fit(X_train, y_train)
    return model, X_train.columns.tolist()


def recursive_forecast_catboost(model: CatBoostRegressor, train: pd.Series, test_index: pd.DatetimeIndex, freq: str) -> pd.Series:
    history = train.copy()
    predictions = []

    for date in test_index:
        extended = pd.concat([history, pd.Series([np.nan], index=[date])])
        feats = make_features(extended, freq)
        X_next = feats.iloc[[-1]].drop(columns="y")

        pred = max(0.0, float(model.predict(X_next)[0]))
        predictions.append(pred)
        history.loc[date] = pred

    return pd.Series(predictions, index=test_index)


def run_models_for_frequency(series, freq: str, horizons: list[int], seasonal_period: int,
    arima_orders: list[tuple[int, int, int]], arima_seasonal_orders: list[tuple[int, int, int, int]] | None,
    es_kwargs: dict, cb_kwargs: dict | None = None) -> dict:
    
    max_h = max(horizons)
    train, test = split_train_test(series, max_h)

    arima_res, arima_spec, arima_aic = fit_best_arima(
        train,
        candidate_orders=arima_orders,
        candidate_seasonal_orders=arima_seasonal_orders,
    )
    pred_arima = forecast_arima(arima_res, test.index)

    es_res, pred_es = fit_and_forecast_es(train, test.index, **es_kwargs)

    cb_params = cb_kwargs or {}
    cb_model, cb_features = fit_catboost(train, freq=freq, **cb_params)
    pred_cb = recursive_forecast_catboost(cb_model, train, test.index, freq=freq)

    forecasts = {
        "SARIMA / ARIMA": pred_arima,
        "Exponential Smoothing": pred_es,
        "CatBoost": pred_cb,
    }
    metrics_df = evaluate_horizons(
        train,
        test,
        forecasts,
        horizons=horizons,
        seasonal_period=seasonal_period,
    )
    metrics_df["Frequency"] = freq

    return {
        "train": train,
        "test": test,
        "forecasts": forecasts,
        "metrics": metrics_df,
        "arima_res": arima_res,
        "arima_spec": arima_spec,
        "arima_aic": arima_aic,
        "es_res": es_res,
        "cb_model": cb_model,
        "cb_features": cb_features,
    }
