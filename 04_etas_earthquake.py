"""
04_etas_earthquake.py — Fit ETAS model to 5 earthquake aftershock sequences.

For each sequence:
  1. Fit temporal ETAS via MLE
  2. Record parameters: μ, K, α, c, p, branching ratio
  3. Compute goodness-of-fit metrics (log-likelihood, AIC)

Also performs rolling-window validation (Step 4 from the plan):
  - Fit on first 60 days, forecast event rate for days 61-90
  - Compute held-out log-likelihood (performance ceiling)

Outputs:
    results/earthquake_etas_params.json
    results/earthquake_etas_validation.json

Runtime: ~2 min
"""

import pandas as pd
import numpy as np
from core import (DATA_DIR, RESULTS_DIR, EARTHQUAKE_EVENTS,
                  fit_etas, etas_event_probability_daily,
                  binary_log_likelihood, save_json, load_json)

def fit_earthquake_sequence(event_key, event_info):
    """Fit ETAS to one earthquake aftershock sequence."""
    label = event_info['label']
    print(f"\n--- {label} ---")

    path = DATA_DIR / f"earthquake_events_{event_key}.csv"
    df = pd.read_csv(path)

    times = df['days_since_mainshock'].values
    mags = df['magnitude'].values
    T = event_info['days_after']  # 90 days
    m0 = event_info['min_magnitude']

    print(f"  Raw events: {len(times)}, T = {T} days, m0 = {m0}")

    # Subsample large catalogs for tractable ETAS fitting
    # ETAS likelihood is O(n²); cap at ~1500 events by raising min magnitude
    MAX_EVENTS = 500
    if len(times) > MAX_EVENTS:
        mag_sorted = np.sort(mags)
        new_m0 = mag_sorted[-MAX_EVENTS]
        mask = mags >= new_m0
        times = times[mask]
        mags = mags[mask]
        m0 = float(new_m0)
        print(f"  Subsampled: {len(times)} events with m >= {m0:.1f}")

    # Full fit
    result = fit_etas(times, mags, T, m0=m0, n_restarts=5)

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

    result['event_key'] = event_key
    result['label'] = label
    result['m0'] = m0

    # --- Rolling-window validation ---
    print(f"  Running rolling-window validation...")
    train_end = 60.0  # fit on first 60 days

    train_mask = times < train_end
    train_times = times[train_mask]
    train_mags = mags[train_mask]

    if len(train_times) < 5:
        print(f"  Insufficient training events ({len(train_times)}), "
              f"skipping validation")
        return result, None

    train_result = fit_etas(train_times, train_mags, train_end,
                            m0=m0, n_restarts=5)

    if train_result is None:
        print(f"  Training fit failed, skipping validation")
        return result, None

    # Evaluate on held-out period (days 60-90)
    # Create daily binary event sequence for held-out days
    holdout_days = np.arange(60, 90)
    actual_events = np.zeros(len(holdout_days), dtype=int)
    for day_idx, day in enumerate(holdout_days):
        # Check if any event occurred between day and day+1
        mask = (times >= day) & (times < day + 1)
        actual_events[day_idx] = 1 if np.any(mask) else 0

    # Predict event probabilities using training fit
    # Use all events up to each day as known history
    predicted_probs = np.zeros(len(holdout_days))
    params_dict = {
        'mu': train_result['mu'],
        'K': train_result['K'],
        'alpha': train_result['alpha'],
        'c': train_result['c'],
        'p': train_result['p'],
    }

    for day_idx, day in enumerate(holdout_days):
        # All events before this day are known
        known_mask = times < day
        known_times = times[known_mask]
        known_mags = mags[known_mask]

        predicted_probs[day_idx] = etas_event_probability_daily(
            known_times, known_mags, params_dict, m0,
            day_start=float(day), day_end=float(day + 1)
        )

    holdout_ll = binary_log_likelihood(predicted_probs, actual_events)

    validation = {
        'event_key': event_key,
        'label': label,
        'train_events': int(len(train_times)),
        'holdout_events': int(actual_events.sum()),
        'holdout_days': int(len(holdout_days)),
        'holdout_log_likelihood': float(holdout_ll),
        'mean_predicted_prob': float(predicted_probs.mean()),
        'actual_event_rate': float(actual_events.mean()),
    }

    print(f"  Holdout LL = {holdout_ll:.2f} "
          f"(events: {actual_events.sum()}/{len(holdout_days)} days)")

    return result, validation


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 4: FIT ETAS TO EARTHQUAKE SEQUENCES")
    print("=" * 60)

    summary = load_json(RESULTS_DIR / "event_extraction_summary.json")

    all_params = {}
    all_validation = {}

    for key in summary['earthquake']:
        info = EARTHQUAKE_EVENTS[key]
        params, validation = fit_earthquake_sequence(key, info)

        if params is not None:
            all_params[key] = params
        if validation is not None:
            all_validation[key] = validation

    save_json(all_params, RESULTS_DIR / "earthquake_etas_params.json")
    save_json(all_validation, RESULTS_DIR / "earthquake_etas_validation.json")

    print("\n" + "=" * 60)
    print("EARTHQUAKE ETAS FITTING COMPLETE")
    print(f"  Sequences fitted: {len(all_params)}")
    print(f"  Validations completed: {len(all_validation)}")
    print("=" * 60)
