# -*- coding: utf-8 -*-

"""
bias_correction_spi_workflow.py

Example scientific workflow for statistical post-processing of seasonal
precipitation forecasts. The script:
1. fits monthly gamma distributions to precipitation samples,
2. converts precipitation to SPI values,
3. maps forecast SPI values to the closest observed SPI values for
   observation-informed bias correction.

This script is adapted and cleaned from a master's research workflow on
seasonal groundwater and drought forecasting.

Author: Hesham Mahmoud
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
import scipy.stats as stats


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "April", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]


@dataclass
class GammaParameters:
    alpha: float
    loc: float
    beta: float
    prob_zero: float
    d_stat: float
    p_value: float


# ---------------------------------------------------------------------
# Statistical utilities
# ---------------------------------------------------------------------

def calc_prob_zero(samples: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Calculate probability of zero values and return sorted non-NaN samples.
    """
    cleaned = np.asarray(samples, dtype=float)
    cleaned = cleaned[~np.isnan(cleaned)]
    cleaned.sort()

    if cleaned.size == 0:
        return 0.0, cleaned

    prob_zero = float(np.sum(cleaned == 0.0)) / cleaned.size
    return prob_zero, cleaned


def calibrate_gamma(samples: np.ndarray, use_mle_fit: bool = True) -> GammaParameters:
    """
    Fit a 2-parameter gamma distribution (loc fixed at 0) to positive samples.

    Parameters
    ----------
    samples : np.ndarray
        Input precipitation or hydrologic samples.
    use_mle_fit : bool
        If True, refine initial parameter estimates using scipy gamma fitting.

    Returns
    -------
    GammaParameters
        Fitted gamma parameters and K-S goodness-of-fit statistics.
    """
    prob_zero, sorted_samples = calc_prob_zero(samples)
    positive = sorted_samples[sorted_samples > 0]

    if positive.size < 2:
        return GammaParameters(
            alpha=0.0,
            loc=0.0,
            beta=0.0,
            prob_zero=prob_zero,
            d_stat=1.0,
            p_value=0.0,
        )

    # Initial estimates following common SPI gamma-fitting approach
    s_u = np.log(positive.mean()) - np.log(positive).mean()
    alpha = (1.0 / (4.0 * s_u)) * (1.0 + np.sqrt(1.0 + (4.0 * s_u) / 3.0))
    loc = 0.0
    beta = positive.mean() / alpha

    if use_mle_fit:
        try:
            fit_alpha, fit_loc, fit_beta = stats.gamma.fit(
                positive, floc=0, a=alpha, scale=beta
            )
            alpha = fit_alpha
            loc = fit_loc
            beta = fit_beta
        except Exception:
            # Keep initial estimates if scipy fitting fails
            pass

    d_stat, p_value = stats.kstest(positive, "gamma", args=[alpha, loc, beta])

    return GammaParameters(
        alpha=alpha,
        loc=loc,
        beta=beta,
        prob_zero=prob_zero,
        d_stat=d_stat,
        p_value=p_value,
    )


def precipitation_to_spi(values: np.ndarray, params: GammaParameters) -> np.ndarray:
    """
    Transform precipitation values to SPI using fitted gamma parameters.
    """
    values = np.asarray(values, dtype=float)

    if params.alpha == 0.0 or params.beta == 0.0:
        return np.full_like(values, np.nan, dtype=float)

    gamma_dist = stats.gamma(params.alpha, loc=params.loc, scale=params.beta)
    cdf = params.prob_zero + (1.0 - params.prob_zero) * gamma_dist.cdf(values)

    # Avoid infinities in inverse normal transformation
    cdf = np.clip(cdf, 1e-10, 1 - 1e-10)

    return stats.norm.ppf(cdf)


def nearest_observed_spi_index(value: float, observed_spi: pd.Series) -> int:
    """
    Find index of observed SPI value nearest to the forecast SPI value.
    """
    diffs = np.abs(observed_spi.values - value)
    return int(np.argmin(diffs))


# ---------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------

def load_gamma_parameter_table(csv_path: Path) -> pd.DataFrame:
    """
    Load monthly gamma parameter table.
    Expected columns include alpha, loc, beta, q/prob_zero, dStat, pValue.
    """
    return pd.read_csv(csv_path, index_col=0)


def build_monthly_observation_lookup(df_obs: pd.DataFrame, value_column: str) -> Dict[int, pd.DataFrame]:
    """
    Split an observational SPI dataframe into month-specific subsets.

    Parameters
    ----------
    df_obs : pd.DataFrame
        Observation dataframe with a datetime-like index or date column.
    value_column : str
        Name of the SPI column used for nearest-neighbor matching.

    Returns
    -------
    dict
        Dictionary keyed by month number (1-12).
    """
    if "date" in df_obs.columns:
        df_obs = df_obs.copy()
        df_obs["date"] = pd.to_datetime(df_obs["date"])
        df_obs["month"] = df_obs["date"].dt.month
    elif isinstance(df_obs.index, pd.DatetimeIndex):
        df_obs = df_obs.copy()
        df_obs["month"] = df_obs.index.month
    else:
        raise ValueError("Observation dataframe must have a 'date' column or DatetimeIndex.")

    return {
        month: df_obs[df_obs["month"] == month].copy()
        for month in range(1, 13)
    }


# ---------------------------------------------------------------------
# Forecast processing workflow
# ---------------------------------------------------------------------

def extract_month_from_timestamp(text: str) -> int:
    """
    Extract month from a date string assumed to contain YYYY-MM or YYYY-MM-DD.
    """
    return int(str(text)[5:7])


def compute_spi_for_forecast_table(
    df_forecast: pd.DataFrame,
    gamma_params_monthly: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert forecast precipitation table to SPI table using monthly gamma parameters.

    Assumes:
    - first column contains date-like strings,
    - remaining columns contain forecast ensemble values.
    """
    df_spi = df_forecast.copy()

    for i in range(len(df_forecast)):
        forecast_date = str(df_forecast.iloc[i, 0])
        month = extract_month_from_timestamp(forecast_date)

        params = GammaParameters(
            alpha=float(gamma_params_monthly.iloc[month - 1, 0]),
            loc=float(gamma_params_monthly.iloc[month - 1, 1]),
            beta=float(gamma_params_monthly.iloc[month - 1, 2]),
            prob_zero=float(gamma_params_monthly.iloc[month - 1, 3]),
            d_stat=float(gamma_params_monthly.iloc[month - 1, 4]),
            p_value=float(gamma_params_monthly.iloc[month - 1, 5]),
        )

        values = df_forecast.iloc[i, 1:].astype(float).to_numpy()
        df_spi.iloc[i, 1:] = precipitation_to_spi(values, params)

    return df_spi


def bias_correct_spi_table(
    df_spi: pd.DataFrame,
    monthly_obs_lookup: Dict[int, pd.DataFrame],
    obs_spi_column: str,
    obs_date_column: str,
) -> pd.DataFrame:
    """
    Bias-correct SPI values by nearest-neighbor mapping to observed SPI values.

    For each forecast SPI value, find the nearest observed SPI value within the
    matching calendar month and replace with the corresponding observed date.
    """
    corrected = df_spi.copy()

    for i in range(len(df_spi)):
        forecast_date = str(df_spi.iloc[i, 0])
        month = extract_month_from_timestamp(forecast_date)
        month_obs = monthly_obs_lookup[month]

        obs_spi = month_obs[obs_spi_column]
        obs_dates = month_obs[obs_date_column].reset_index(drop=True)

        for j in range(1, df_spi.shape[1]):
            idx = nearest_observed_spi_index(float(df_spi.iloc[i, j]), obs_spi)
            corrected.iloc[i, j] = obs_dates.iloc[idx]

    return corrected


# ---------------------------------------------------------------------
# Example main workflow
# ---------------------------------------------------------------------

def main() -> None:
    """
    Example usage.
    Update file paths and column names before running on project data.
    """
    base_dir = Path("path/to/project")

    gamma_param_file = base_dir / "parh_A.csv"
    forecast_file = base_dir / "forecast_monthly.csv"
    observed_spi_file = base_dir / "obs_spi_reference.csv"

    gamma_params = load_gamma_parameter_table(gamma_param_file)

    df_forecast = pd.read_csv(forecast_file)
    df_spi = compute_spi_for_forecast_table(df_forecast, gamma_params)

    df_obs = pd.read_csv(observed_spi_file)
    df_obs["date"] = pd.to_datetime(df_obs["date"])

    monthly_obs_lookup = build_monthly_observation_lookup(
        df_obs=df_obs,
        value_column="spi_value",
    )

    corrected = bias_correct_spi_table(
        df_spi=df_spi,
        monthly_obs_lookup=monthly_obs_lookup,
        obs_spi_column="spi_value",
        obs_date_column="date",
    )

    out_dir = base_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_spi.to_csv(out_dir / "forecast_spi.csv", index=False)
    corrected.to_csv(out_dir / "forecast_bias_corrected_dates.csv", index=False)

    print("SPI transformation and bias correction complete.")


if __name__ == "__main__":
    main()