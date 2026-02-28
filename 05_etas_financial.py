"""
05_etas_financial.py — Fit ETAS model to financial crash aftershock sequences.

Identical procedure to 04_etas_earthquake.py, applied to financial event catalogs.
Uses calendar days as the time axis (consistent with earthquake sequences).

Outputs:
    results/financial_etas_params.json
    results/financial_etas_validation.json

Runtime: ~2 min
"""

import pandas as pd
import numpy as np
from core import (DATA_DIR, RESULTS_DIR, CRASH_EPISODES,
                  fit_etas, etas_event_probability_daily,
                  binary_log_likelihood, save_json, load_json)


def fit_financial_sequence(episode_key, episode_info):
    """Fit ETAS to one financial crash aftershock sequence."""
    label = episode_info['label']
    print(f"\n--- {label} ---")

    path = DATA_DIR / f"financial_events_{episode_key}.csv"
    if not path.exists():
        print(f"  Skipped (no event catalog — likely dropped for low event count)")
        return None, None

    df = pd.read_csv(path)
    daily_path = DATA_DIR / f"financial_daily_{episode_key}.csv"
    daily = pd.read_csv(daily_path, index_col='Date', parse_dates=True)

    times = df['calendar_days'].values.astype(float)
    mags = df['magnitude'].values

    # T = max calendar days in aftershock window
    # Use the calendar day span of the daily data
    T = float((daily.index[-1] - daily.index[0]).days) + 1.0
    m0 = mags.min()  # Use minimum observed magnitude as reference

    print(f"  Events: {len(times)}, T = {T:.0f} calendar days, m0 = {m0:.4f}")

    # Full fit
    result = fit_etas(times, mags, T, m0=m0, n_restarts=15)

    if result is None:
        print(f"  ETAS fit FAILED for {label}")
        return None, None

    print(f"  μ = {result['mu']:.4f}, K = {result['K']:.4f}, "
          f"α = {result['alpha']:.3f}")
    print(f"  c = {result['c']:.4f}, p = {result['p']:.3f}")
    print(f"  Branching ratio = {result['branching_ratio']:.3f}")
    print(f"  Log-likelihood = {result['log_likelihood']:.1f}, "
          f"AIC = {result['AIC']:.1f}")
    print(f"  Converged: {result['converged']}")

    result['event_key'] = episode_key
    result['label'] = label
    result['m0'] = float(m0)

    # --- Rolling-window validation ---
    # Split: first ~67% for training, rest for holdout
    # For financial data, we need to map to trading days for the daily series
    print(f"  Running rolling-window validation...")

    n_trading = len(daily)
    train_trading_end = int(n_trading * 2 / 3)  # ~60 out of 90 trading days

    # Calendar day corresponding to end of training period
    train_cal_end = float((daily.index[train_trading_end] - daily.index[0]).days)

    train_mask = times < train_cal_end
    train_times = times[train_mask]
    train_mags = mags[train_mask]

    if len(train_times) < 3:
        print(f"  Insufficient training events ({len(train_times)}), "
              f"skipping validation")
        return result, None

    train_result = fit_etas(train_times, train_mags, train_cal_end,
                            m0=m0, n_restarts=10)

    if train_result is None:
        print(f"  Training fit failed, skipping validation")
        return result, None

    # Evaluate on held-out trading days
    holdout_daily = daily.iloc[train_trading_end:]
    holdout_events_actual = holdout_daily['event'].values

    params_dict = {
        'mu': train_result['mu'],
        'K': train_result['K'],
        'alpha': train_result['alpha'],
        'c': train_result['c'],
        'p': train_result['p'],
    }

    predicted_probs = np.zeros(len(holdout_daily))
    for i, (date, row) in enumerate(holdout_daily.iterrows()):
        cal_day = float((date - daily.index[0]).days)

        # All events before this calendar day
        known_mask = times < cal_day
        known_times = times[known_mask]
        known_mags = mags[known_mask]

        predicted_probs[i] = etas_event_probability_daily(
            known_times, known_mags, params_dict, m0,
            day_start=cal_day, day_end=cal_day + 1.0
        )

    holdout_ll = binary_log_likelihood(predicted_probs, holdout_events_actual)

    validation = {
        'event_key': episode_key,
        'label': label,
        'train_events': int(len(train_times)),
        'holdout_trading_days': int(len(holdout_daily)),
        'holdout_events': int(holdout_events_actual.sum()),
        'holdout_log_likelihood': float(holdout_ll),
        'mean_predicted_prob': float(predicted_probs.mean()),
        'actual_event_rate': float(holdout_events_actual.mean()),
    }

    print(f"  Holdout LL = {holdout_ll:.2f} "
          f"(events: {holdout_events_actual.sum()}/"
          f"{len(holdout_daily)} trading days)")

    return result, validation


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 5: FIT ETAS TO FINANCIAL CRASH SEQUENCES")
    print("=" * 60)

    summary = load_json(RESULTS_DIR / "event_extraction_summary.json")

    all_params = {}
    all_validation = {}

    for key in summary['financial']:
        info = CRASH_EPISODES[key]
        params, validation = fit_financial_sequence(key, info)

        if params is not None:
            all_params[key] = params
        if validation is not None:
            all_validation[key] = validation

    save_json(all_params, RESULTS_DIR / "financial_etas_params.json")
    save_json(all_validation, RESULTS_DIR / "financial_etas_validation.json")

    print("\n" + "=" * 60)
    print("FINANCIAL ETAS FITTING COMPLETE")
    print(f"  Episodes fitted: {len(all_params)}")
    print(f"  Validations completed: {len(all_validation)}")
    print("=" * 60)
