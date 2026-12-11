"""Shared functions for the MA981 dissertation VaR project.

This module contains the common data, modelling, neural-network, FHS and
backtesting functions used by the three dissertation notebooks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from arch import arch_model
from scipy.special import xlog1py, xlogy
from scipy.stats import chi2
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks, layers

MIN_SCALE = 1e-6


def find_project_root(start: Optional[Path] = None) -> Path:
    """Locate the project root from the root or notebooks directory."""
    start = (start or Path.cwd()).resolve()
    candidates = [start, *start.parents]

    downloads_dir = Path.home() / "Downloads"
    if downloads_dir.exists():
        candidates.extend(
            p for p in downloads_dir.glob("VaR_Dissertation_CODE_ADVISOR_DIAGNOSTICS*")
            if p.is_dir()
        )

    for candidate in candidates:
        if (
            (candidate / "notebooks").is_dir()
            and (candidate / "scripts").is_dir()
        ):
            return candidate

    raise FileNotFoundError(
        "Project root not found. Open Jupyter from the dissertation "
        "project folder or its notebooks directory."
    )


# Download adjusted prices and convert them to daily percentage log returns.
def load_returns(
    assets: Dict[str, str],
    start_date: str,
    end_date: str,
    minimum_required: int,
) -> Dict[str, pd.Series]:
    """Download adjusted closing prices and compute daily log returns in percent."""
    output: Dict[str, pd.Series] = {}

    for name, ticker in assets.items():
        frame = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
        )

        if frame.empty:
            raise ValueError(f"No data were downloaded for {name} ({ticker}).")

        close = frame["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        close = close.astype(float).dropna()
        returns = 100.0 * np.log(close / close.shift(1))
        returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
        returns.name = name

        if len(returns) < minimum_required:
            raise ValueError(
                f"{name} has {len(returns)} returns; at least "
                f"{minimum_required} are required."
            )

        output[name] = returns

        print(
            f"{name:8s}: {len(returns):4d} observations "
            f"({returns.index.min().date()} to {returns.index.max().date()})"
        )

    return output


# Keep the time order intact: train first, then validation, calibration, and final test.
def temporal_split(
    series: pd.Series,
    neural_validation_window: int,
    calibration_window: int,
    test_window: int,
    lookback: int,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Create disjoint chronological training, validation, calibration and test sets."""
    n_obs = len(series)
    train_end = (
        n_obs
        - neural_validation_window
        - calibration_window
        - test_window
    )
    validation_end = train_end + neural_validation_window
    calibration_end = validation_end + calibration_window

    if train_end <= lookback:
        raise ValueError("Training sample is too short for the selected windows.")

    train = series.iloc[:train_end].copy()
    neural_validation = series.iloc[train_end:validation_end].copy()
    calibration = series.iloc[validation_end:calibration_end].copy()
    test = series.iloc[calibration_end:].copy()

    assert len(neural_validation) == neural_validation_window
    assert len(calibration) == calibration_window
    assert len(test) == test_window
    assert train.index.max() < neural_validation.index.min()
    assert neural_validation.index.max() < calibration.index.min()
    assert calibration.index.max() < test.index.min()

    return train, neural_validation, calibration, test


# Estimate the benchmark only on the training block to avoid look-ahead bias.
def fit_garch_on_train(train_returns: pd.Series):
    """Fit the Student-t GARCH(1,1) benchmark on training data only."""
    fitted = arch_model(
        train_returns,
        mean="Constant",
        vol="GARCH",
        p=1,
        q=1,
        dist="t",
        rescale=False,
    ).fit(disp="off")

    required = ["mu", "omega", "alpha[1]", "beta[1]"]
    missing = [name for name in required if name not in fitted.params.index]
    if missing:
        raise RuntimeError(f"Missing GARCH parameters: {missing}")

    return fitted


# Recursively construct one-step-ahead conditional scales using information available at each date.
def causal_garch_scale(
    full_returns: pd.Series,
    train_end_position: int,
    fitted_model,
) -> Tuple[pd.Series, float]:
    """Generate a causal one-step-ahead GARCH scale."""
    returns = full_returns.astype(float).values
    params = fitted_model.params

    mu = float(params["mu"])
    omega = float(params["omega"])
    alpha = float(params["alpha[1]"])
    beta = float(params["beta[1]"])

    if omega <= 0 or alpha < 0 or beta < 0:
        raise RuntimeError("Invalid GARCH parameter estimates.")

    variance = np.empty(len(returns), dtype=float)

    initial_variance = float(
        np.var(returns[:train_end_position], ddof=1)
    )

    unconditional = (
        omega / (1.0 - alpha - beta)
        if alpha + beta < 0.999
        else initial_variance
    )

    variance[0] = max(unconditional, MIN_SCALE**2)

    for t in range(1, len(returns)):
        previous_error = returns[t - 1] - mu
        variance[t] = (
            omega
            + alpha * previous_error**2
            + beta * variance[t - 1]
        )
        variance[t] = max(variance[t], MIN_SCALE**2)

    scale = pd.Series(
        np.sqrt(variance),
        index=full_returns.index,
        name="garch_scale",
    )

    return scale, mu


# Build lagged windows for the recurrent network; the target follows the input window.
def make_sequences(features, target, dates, lookback):
    """Convert ordered observations into fixed-length recurrent sequences."""
    X, y, output_dates = [], [], []

    for t in range(lookback, len(features)):
        X.append(features[t - lookback:t])
        y.append(target[t])
        output_dates.append(dates[t])

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        pd.Index(output_dates),
    )


# Define the compact LSTM architecture used for standalone and hybrid forecasts.
def build_lstm(input_shape):
    """Build the conditional-scale LSTM used by the plain and hybrid models."""
    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.LSTM(32),
            layers.Dense(16, activation="relu"),
            layers.Dense(1, activation="softplus"),
        ]
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )

    return model


# Scale features on the training block only, then create chronological neural splits.
def prepare_neural_data(
    full_returns: pd.Series,
    train_end_position: int,
    neural_validation_end_position: int,
    calibration_end_position: int,
    lookback: int,
    garch_scale: Optional[pd.Series] = None,
):
    """Prepare leakage-free train, validation, calibration and test sequences."""
    returns = full_returns.astype(float)

    feature_frames = [returns.rename("return").to_frame()]

    if garch_scale is not None:
        feature_frames.append(
            garch_scale.rename("garch_scale").to_frame()
        )

    features = pd.concat(feature_frames, axis=1)
    target = returns.abs().rename("absolute_return")

    scaler = StandardScaler()
    scaler.fit(features.iloc[:train_end_position])

    scaled_features = scaler.transform(features)

    X, y, dates = make_sequences(
        scaled_features,
        target.values,
        features.index,
        lookback,
    )

    positions = np.arange(lookback, len(features))

    train_mask = positions < train_end_position

    validation_mask = (
        (positions >= train_end_position)
        & (positions < neural_validation_end_position)
    )

    calibration_mask = (
        (positions >= neural_validation_end_position)
        & (positions < calibration_end_position)
    )

    test_mask = positions >= calibration_end_position

    return {
        "X_train": X[train_mask],
        "y_train": y[train_mask],
        "dates_train": dates[train_mask],
        "X_neural_validation": X[validation_mask],
        "y_neural_validation": y[validation_mask],
        "dates_neural_validation": dates[validation_mask],
        "X_calibration": X[calibration_mask],
        "y_calibration": y[calibration_mask],
        "dates_calibration": dates[calibration_mask],
        "X_test": X[test_mask],
        "y_test": y[test_mask],
        "dates_test": dates[test_mask],
        "scaler": scaler,
    }


# Train with chronological validation; shuffling is disabled because observations are time ordered.
def fit_neural_scale_model(
    data,
    model_label: str,
    seed: int,
    epochs: int,
    batch_size: int,
    patience: int,
):
    """Train a neural conditional-scale model using chronological validation."""
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    model = build_lstm(data["X_train"].shape[1:])

    early_stopping = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        mode="min",
        restore_best_weights=True,
        verbose=0,
    )

    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=max(3, patience // 2),
        min_lr=1e-5,
        verbose=0,
    )

    history = model.fit(
        data["X_train"],
        data["y_train"],
        validation_data=(
            data["X_neural_validation"],
            data["y_neural_validation"],
        ),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=[early_stopping, reduce_lr],
        verbose=0,
    )

    calibration_scale = np.maximum(
        model.predict(data["X_calibration"], verbose=0).reshape(-1),
        MIN_SCALE,
    )

    test_scale = np.maximum(
        model.predict(data["X_test"], verbose=0).reshape(-1),
        MIN_SCALE,
    )

    calibration_scale = pd.Series(
        calibration_scale,
        index=data["dates_calibration"],
        name=f"{model_label}_calibration_scale",
    )

    test_scale = pd.Series(
        test_scale,
        index=data["dates_test"],
        name=f"{model_label}_test_scale",
    )

    return model, history, calibration_scale, test_scale


# Standardise calibration returns and apply empirical tail quantiles to the test-period scale path.
def calibrate_fhs_var(
    calibration_returns: pd.Series,
    calibration_scale: pd.Series,
    test_scale: pd.Series,
    confidence_levels: Iterable[float],
    location: float = 0.0,
):
    """Calibrate FHS tail quantiles and forecast test-period VaR."""
    calibration = pd.concat(
        [
            calibration_returns.rename("return"),
            calibration_scale.rename("scale"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    if len(calibration) < 100:
        raise ValueError("Too few calibration observations for tail calibration.")

    standardized = (
        (calibration["return"] - location)
        / calibration["scale"].clip(lower=MIN_SCALE)
    )

    forecasts, quantiles = {}, {}

    for confidence in confidence_levels:
        alpha = 1.0 - confidence
        q_alpha = float(
            np.quantile(standardized, alpha, method="linear")
        )
        quantiles[confidence] = q_alpha
        forecasts[confidence] = location + test_scale * q_alpha

    return forecasts, quantiles, standardized


# Test whether observed exception frequency matches the nominal VaR level.
def kupiec_test(breaches, alpha):
    """Kupiec unconditional coverage test."""
    breach_array = np.asarray(breaches, dtype=int)
    n_obs = breach_array.size
    exceptions = int(breach_array.sum())

    if n_obs == 0:
        raise ValueError("The breach sequence is empty.")

    empirical_rate = exceptions / n_obs

    log_l_null = (
        xlogy(exceptions, alpha)
        + xlog1py(n_obs - exceptions, -alpha)
    )

    log_l_alt = (
        xlogy(exceptions, empirical_rate)
        + xlog1py(n_obs - exceptions, -empirical_rate)
    )

    lr_uc = max(0.0, -2.0 * (log_l_null - log_l_alt))

    return lr_uc, chi2.sf(lr_uc, df=1)


def christoffersen_independence_test(breaches):
    """Christoffersen independence test for VaR exceptions."""
    breach_array = np.asarray(breaches, dtype=int)

    if breach_array.size < 2:
        raise ValueError("At least two observations are required.")

    previous = breach_array[:-1]
    current = breach_array[1:]

    n00 = int(np.sum((previous == 0) & (current == 0)))
    n01 = int(np.sum((previous == 0) & (current == 1)))
    n10 = int(np.sum((previous == 1) & (current == 0)))
    n11 = int(np.sum((previous == 1) & (current == 1)))

    total = n00 + n01 + n10 + n11
    pi = (n01 + n11) / total

    denom0 = n00 + n01
    denom1 = n10 + n11

    pi01 = n01 / denom0 if denom0 > 0 else 0.0
    pi11 = n11 / denom1 if denom1 > 0 else 0.0

    log_l_independent = (
        xlogy(n01 + n11, pi)
        + xlog1py(n00 + n10, -pi)
    )

    log_l_markov = (
        xlogy(n01, pi01)
        + xlog1py(n00, -pi01)
        + xlogy(n11, pi11)
        + xlog1py(n10, -pi11)
    )

    lr_ind = max(
        0.0,
        -2.0 * (log_l_independent - log_l_markov),
    )

    transitions = {
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
    }

    return lr_ind, chi2.sf(lr_ind, df=1), transitions


def quantile_loss(realised, var_forecast, alpha):
    """Pinball loss for the lower-tail quantile forecast."""
    realised = np.asarray(realised, dtype=float)
    forecast = np.asarray(var_forecast, dtype=float)

    error = realised - forecast

    return float(
        np.mean(
            np.maximum(
                alpha * error,
                (alpha - 1.0) * error,
            )
        )
    )


def summarise_backtest(realised, var_forecast, alpha):
    """Calculate coverage, independence, conditional coverage and loss metrics.

    Pandas Series are required so that realised returns and VaR forecasts are
    aligned by date rather than silently by array position.
    """
    if not isinstance(realised, pd.Series):
        raise TypeError(
            "summarise_backtest requires realised to be a pandas Series "
            "so that alignment happens on dates."
        )

    if not isinstance(var_forecast, pd.Series):
        raise TypeError(
            "summarise_backtest requires var_forecast to be a pandas Series "
            "so that alignment happens on dates."
        )

    aligned = pd.concat(
        [
            realised.rename("realised"),
            var_forecast.rename("var"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    if aligned.empty:
        raise ValueError("No overlapping observations after date alignment.")

    breaches = (aligned["realised"] < aligned["var"]).astype(int)

    n_obs = len(aligned)
    exceptions = int(breaches.sum())

    lr_uc, p_uc = kupiec_test(breaches, alpha)
    lr_ind, p_ind, transitions = christoffersen_independence_test(
        breaches
    )

    lr_cc = lr_uc + lr_ind

    return {
        "n_obs": n_obs,
        "exceptions": exceptions,
        "expected": n_obs * alpha,
        "exception_rate_%": 100.0 * exceptions / n_obs,
        "coverage_error_pp": 100.0 * (exceptions / n_obs - alpha),
        "violation_ratio": (exceptions / n_obs) / alpha,
        "kupiec_LR": lr_uc,
        "kupiec_p": p_uc,
        "christoffersen_LR": lr_ind,
        "christoffersen_p": p_ind,
        "conditional_coverage_LR": lr_cc,
        "conditional_coverage_p": chi2.sf(lr_cc, df=2),
        "quantile_loss": quantile_loss(
            aligned["realised"].values,
            aligned["var"].values,
            alpha,
        ),
        **transitions,
    }
