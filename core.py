"""
core.py — Shared functions for earthquake-finance contagion analysis.

ETAS likelihood, fitting, GARCH event probability extraction,
data I/O, and plotting utilities.

Author: Gray Karleski (computational assistance by Claude)
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
import json
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

for d in [DATA_DIR, RESULTS_DIR, FIGURES_DIR]:
    d.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Financial crash episodes
# ---------------------------------------------------------------------------
CRASH_EPISODES = {
    "black_monday_1987": {
        "label": "Black Monday 1987",
        "search_start": "1987-10-01",
        "search_end": "1987-11-30",
        "calibration_days": 252,
        "calibration_gap": 5,
        "aftershock_trading_days": 90,
    },
    "dotcom_2000": {
        "label": "Dot-com 2000",
        "search_start": "2000-03-01",
        "search_end": "2000-05-31",
        "calibration_days": 252,
        "calibration_gap": 5,
        "aftershock_trading_days": 90,
    },
    "gfc_2008": {
        "label": "2008 GFC",
        "search_start": "2008-09-01",
        "search_end": "2008-11-30",
        "calibration_days": 252,
        "calibration_gap": 5,
        "aftershock_trading_days": 90,
    },
    "covid_2020": {
        "label": "COVID 2020",
        "search_start": "2020-02-15",
        "search_end": "2020-04-30",
        "calibration_days": 252,
        "calibration_gap": 5,
        "aftershock_trading_days": 90,
    },
    "rate_shock_2022": {
        "label": "2022 Rate Shock",
        "search_start": "2022-05-01",
        "search_end": "2022-07-31",
        "calibration_days": 252,
        "calibration_gap": 5,
        "aftershock_trading_days": 90,
    },
}

# ---------------------------------------------------------------------------
# Earthquake mainshock events
# ---------------------------------------------------------------------------
EARTHQUAKE_EVENTS = {
    "landers_1992": {
        "label": "Landers 1992",
        "date": "1992-06-28",
        "lat": 34.200,
        "lon": -116.437,
        "magnitude": 7.3,
        "radius_km": 100,
        "days_after": 90,
        "min_magnitude": 2.0,
    },
    "northridge_1994": {
        "label": "Northridge 1994",
        "date": "1994-01-17",
        "lat": 34.213,
        "lon": -118.537,
        "magnitude": 6.7,
        "radius_km": 100,
        "days_after": 90,
        "min_magnitude": 2.0,
    },
    "hector_mine_1999": {
        "label": "Hector Mine 1999",
        "date": "1999-10-16",
        "lat": 34.594,
        "lon": -116.271,
        "magnitude": 7.1,
        "radius_km": 100,
        "days_after": 90,
        "min_magnitude": 2.0,
    },
    "ridgecrest_2019": {
        "label": "Ridgecrest 2019",
        "date": "2019-07-06",
        "lat": 35.770,
        "lon": -117.599,
        "magnitude": 7.1,
        "radius_km": 100,
        "days_after": 90,
        "min_magnitude": 2.0,
    },
    "tohoku_2011": {
        "label": "Tohoku 2011",
        "date": "2011-03-11",
        "lat": 38.297,
        "lon": 142.373,
        "magnitude": 9.1,
        "radius_km": 300,
        "days_after": 90,
        "min_magnitude": 4.0,
    },
}

# Minimum event count threshold — episodes with fewer events are dropped
MIN_EVENT_COUNT = 10

# ---------------------------------------------------------------------------
# ETAS Model
# ---------------------------------------------------------------------------

def etas_intensity(t, event_times, event_mags, params, m0=0.0):
    """
    Compute ETAS conditional intensity at time t.

    Parameters
    ----------
    t : float
        Time at which to evaluate intensity.
    event_times : array
        Times of past events (only those with t_i < t are used).
    event_mags : array
        Magnitudes of past events.
    params : dict
        Keys: 'mu', 'K', 'alpha', 'c', 'p'
    m0 : float
        Reference magnitude (minimum magnitude).

    Returns
    -------
    float
        Conditional intensity λ(t).
    """
    mu = params['mu']
    K = params['K']
    alpha = params['alpha']
    c = params['c']
    p = params['p']

    mask = event_times < t
    if not np.any(mask):
        return mu

    dt = t - event_times[mask]
    dm = event_mags[mask] - m0

    triggered = K * np.sum(np.exp(alpha * dm) / (dt + c) ** p)
    return mu + triggered


def etas_log_likelihood(params_vec, event_times, event_mags, T, m0=0.0):
    """
    Negative log-likelihood for temporal ETAS model (vectorized).

    Parameters
    ----------
    params_vec : array
        [mu, K, alpha, c, p] — all must be positive.
    event_times : array
        Event times (days since mainshock), sorted.
    event_mags : array
        Event magnitudes.
    T : float
        End of observation window.
    m0 : float
        Reference (minimum) magnitude.

    Returns
    -------
    float
        Negative log-likelihood (for minimization).
    """
    mu, K, alpha, c, p = params_vec

    if mu <= 0 or K <= 0 or alpha < 0 or c <= 0 or p <= 0:
        return 1e20

    n_events = len(event_times)
    if n_events == 0:
        return mu * T

    # Precompute magnitude terms
    dm = event_mags - m0
    exp_alpha_dm = K * np.exp(alpha * dm)

    # Term 1: sum of log(lambda) at each event — vectorized inner sums
    log_lambda_sum = 0.0
    for i in range(n_events):
        lam = mu
        if i > 0:
            dt = event_times[i] - event_times[:i]
            lam += np.sum(exp_alpha_dm[:i] / (dt + c) ** p)
        if lam <= 0:
            return 1e20
        log_lambda_sum += np.log(lam)

    # Term 2: integral of lambda over [0, T] — fully vectorized
    s_max = T - event_times  # array
    if abs(p - 1.0) < 1e-10:
        integrals = exp_alpha_dm * np.log((s_max + c) / c)
    else:
        integrals = exp_alpha_dm * (
            (s_max + c) ** (1 - p) - c ** (1 - p)
        ) / (1 - p)

    integral = mu * T + np.sum(integrals)

    nll = -(log_lambda_sum - integral)
    return nll if np.isfinite(nll) else 1e20


def fit_etas(event_times, event_mags, T, m0=0.0, n_restarts=10):
    """
    Fit temporal ETAS model via MLE with multiple restarts.

    Returns
    -------
    dict
        Fitted parameters and diagnostics.
    """
    bounds = [
        (1e-6, 10.0),    # mu
        (1e-6, 50.0),    # K
        (0.0, 5.0),      # alpha
        (1e-4, 10.0),    # c
        (0.5, 3.0),      # p
    ]

    best_result = None
    best_nll = np.inf

    rng = np.random.RandomState(42)

    for restart in range(n_restarts):
        if restart == 0:
            # Sensible initial guess
            rate = len(event_times) / T
            x0 = [rate * 0.1, rate * 0.5, 0.5, 0.1, 1.1]
        else:
            x0 = [
                rng.uniform(*bounds[0]),
                rng.uniform(*bounds[1]),
                rng.uniform(*bounds[2]),
                rng.uniform(*bounds[3]),
                rng.uniform(*bounds[4]),
            ]

        try:
            result = minimize(
                etas_log_likelihood,
                x0,
                args=(event_times, event_mags, T, m0),
                method='L-BFGS-B',
                bounds=bounds,
                options={'maxiter': 5000, 'ftol': 1e-12},
            )
            if result.fun < best_nll:
                best_nll = result.fun
                best_result = result
        except Exception:
            continue

    if best_result is None:
        return None

    mu, K, alpha, c, p = best_result.x

    # Compute branching ratio (approximate for empirical magnitude distribution)
    dm = event_mags - m0
    mean_productivity = np.mean(np.exp(alpha * dm))
    n_branching = K * mean_productivity  # approximate

    n_params = 5
    n_events = len(event_times)
    aic = 2 * best_nll + 2 * n_params

    return {
        'mu': float(mu),
        'K': float(K),
        'alpha': float(alpha),
        'c': float(c),
        'p': float(p),
        'branching_ratio': float(n_branching),
        'log_likelihood': float(-best_nll),
        'AIC': float(aic),
        'n_events': n_events,
        'T': float(T),
        'converged': bool(best_result.success),
        'optimizer_message': str(best_result.message),
    }


def etas_event_probability_daily(event_times, event_mags, params, m0,
                                  day_start, day_end):
    """
    Compute P(≥1 event on a day) under fitted ETAS model.

    P(≥1 event) = 1 - exp(-∫_{day_start}^{day_end} λ(t) dt)
    """
    mu = params['mu']
    K = params['K']
    alpha = params['alpha']
    c = params['c']
    p = params['p']

    # Background contribution
    integral = mu * (day_end - day_start)

    # Triggered contribution from events before day_start
    mask = event_times < day_start
    if np.any(mask):
        past_times = event_times[mask]
        past_mags = event_mags[mask]
        dm = past_mags - m0

        for j in range(len(past_times)):
            prod_j = K * np.exp(alpha * dm[j])
            s0 = day_start - past_times[j]
            s1 = day_end - past_times[j]

            if abs(p - 1.0) < 1e-10:
                integral += prod_j * np.log((s1 + c) / (s0 + c))
            else:
                integral += prod_j * (
                    (s1 + c) ** (1 - p) - (s0 + c) ** (1 - p)
                ) / (1 - p)

    prob = 1.0 - np.exp(-integral)
    return np.clip(prob, 1e-15, 1 - 1e-15)


# ---------------------------------------------------------------------------
# GARCH event probability
# ---------------------------------------------------------------------------

def garch_event_probabilities(returns, threshold, fit_end_idx):
    """
    Fit GARCH(1,1) on returns[:fit_end_idx] and compute daily event
    probabilities for the full series.

    Parameters
    ----------
    returns : array
        Full daily return series.
    threshold : float
        Event threshold (negative, e.g., -0.02).
    fit_end_idx : int
        Index up to which to fit the model.

    Returns
    -------
    probs : array
        Daily P(r_t < threshold) for each day, same length as returns.
    params : dict
        Fitted GARCH parameters.
    """
    from arch import arch_model

    # Fit on training window (returns as percentage for arch package stability)
    train = returns[:fit_end_idx] * 100
    am = arch_model(train, vol='Garch', p=1, q=1, mean='Constant', dist='Normal')

    try:
        res = am.fit(disp='off', show_warning=False)
    except Exception:
        # Fallback: use simpler model
        am = arch_model(train, vol='Garch', p=1, q=1, mean='Zero', dist='Normal')
        res = am.fit(disp='off', show_warning=False)

    # Forecast conditional volatility for the full series
    # Re-fit on full series using fitted params as starting values
    full_returns = returns * 100
    am_full = arch_model(full_returns, vol='Garch', p=1, q=1,
                          mean='Constant', dist='Normal')
    try:
        res_full = am_full.fit(disp='off', show_warning=False,
                                starting_values=res.params.values)
    except Exception:
        res_full = am_full.fit(disp='off', show_warning=False)

    cond_vol = res_full.conditional_volatility / 100  # back to decimal
    mu_est = res_full.params.get('mu', 0.0) / 100

    # P(r_t < threshold) = Phi((threshold - mu) / sigma_t)
    probs = norm.cdf((threshold - mu_est) / cond_vol)
    probs = np.clip(probs, 1e-15, 1 - 1e-15)

    garch_params = {
        'omega': float(res.params.get('omega', 0)),
        'alpha_1': float(res.params.get('alpha[1]', 0)),
        'beta_1': float(res.params.get('beta[1]', 0)),
        'mu': float(res.params.get('mu', 0)) / 100,
    }

    return probs, garch_params


# ---------------------------------------------------------------------------
# Forecast evaluation — common metric for both models
# ---------------------------------------------------------------------------

def binary_log_likelihood(predicted_probs, actual_events):
    """
    Log-likelihood of binary event sequence under predicted probabilities.

    This is the preregistered primary comparison metric.

    Parameters
    ----------
    predicted_probs : array of float
        P(event on day t) for each day.
    actual_events : array of int (0 or 1)
        Whether an event actually occurred on day t.

    Returns
    -------
    float
        Log-likelihood (higher = better).
    """
    p = np.clip(predicted_probs, 1e-15, 1 - 1e-15)
    y = actual_events.astype(float)
    ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(ll)


# ---------------------------------------------------------------------------
# I/O utilities
# ---------------------------------------------------------------------------

def save_json(data, filepath):
    """Save dict/list to JSON with nice formatting."""
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  Saved: {filepath}")


def load_json(filepath):
    """Load JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Plotting style
# ---------------------------------------------------------------------------

def setup_plot_style():
    """Configure matplotlib for publication-quality dark-themed plots."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl

    plt.style.use('default')
    mpl.rcParams.update({
        'figure.facecolor': '#0a0e1a',
        'axes.facecolor': '#0a0e1a',
        'text.color': '#e0e0e0',
        'axes.labelcolor': '#e0e0e0',
        'xtick.color': '#b0b0b0',
        'ytick.color': '#b0b0b0',
        'axes.edgecolor': '#404040',
        'grid.color': '#252525',
        'grid.alpha': 0.5,
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'figure.dpi': 150,
        'savefig.dpi': 150,
        'savefig.bbox': 'tight',
        'savefig.facecolor': '#0a0e1a',
    })

    # Color palette: gold/amber for financial, blue for seismic
    return {
        'financial': '#d4a03c',
        'seismic': '#4a90d9',
        'financial_light': '#f0c860',
        'seismic_light': '#7ab8f5',
        'accent': '#e05050',
        'grid': '#252525',
    }
