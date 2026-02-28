"""
06_garch_financial.py — Fit GARCH(1,1) to financial crash sequences.

For each crash episode:
  1. Fit GARCH(1,1) on the daily return series
  2. Extract conditional volatility σ_t
  3. Compute daily event probability P(r_t < threshold)
  4. Rolling-window validation: fit on first 2/3, evaluate on last 1/3

Outputs:
    results/financial_garch_params.json
    results/financial_garch_validation.json

Runtime: ~30s
"""

import pandas as pd
import numpy as np
from core import (DATA_DIR, RESULTS_DIR, CRASH_EPISODES,
                  garch_event_probabilities, binary_log_likelihood,
                  save_json, load_json)


def fit_garch_episode(episode_key, episode_info):
    """Fit GARCH(1,1) to one financial crash episode."""
    label = episode_info['label']
    print(f"\n--- {label} ---")

    daily_path = DATA_DIR / f"financial_daily_{episode_key}.csv"
    if not daily_path.exists():
        print(f"  Skipped (no daily data — likely dropped)")
        return None, None

    daily = pd.read_csv(daily_path, index_col='Date', parse_dates=True)
    returns = daily['log_return'].values
    events = daily['event'].values

    # Load threshold from extraction summary
    summary = load_json(RESULTS_DIR / "event_extraction_summary.json")
    threshold = summary['financial'][episode_key]['threshold']

    n_total = len(returns)
    train_end = int(n_total * 2 / 3)

    print(f"  {n_total} trading days, training on first {train_end}")
    print(f"  Event threshold: {threshold:.5f} ({threshold*100:.3f}%)")

    # Fit GARCH and get event probabilities
    try:
        probs, garch_params = garch_event_probabilities(
            returns, threshold, train_end
        )
    except Exception as e:
        print(f"  GARCH fit FAILED: {e}")
        return None, None

    print(f"  ω = {garch_params['omega']:.6f}, "
          f"α₁ = {garch_params['alpha_1']:.4f}, "
          f"β₁ = {garch_params['beta_1']:.4f}")
    print(f"  Persistence (α₁+β₁) = "
          f"{garch_params['alpha_1'] + garch_params['beta_1']:.4f}")

    params_result = {
        'event_key': episode_key,
        'label': label,
        **garch_params,
        'persistence': float(garch_params['alpha_1'] + garch_params['beta_1']),
        'n_trading_days': n_total,
        'threshold': float(threshold),
    }

    # --- Rolling-window validation ---
    holdout_probs = probs[train_end:]
    holdout_events = events[train_end:]

    holdout_ll = binary_log_likelihood(holdout_probs, holdout_events)

    validation = {
        'event_key': episode_key,
        'label': label,
        'train_trading_days': train_end,
        'holdout_trading_days': int(n_total - train_end),
        'holdout_events': int(holdout_events.sum()),
        'holdout_log_likelihood': float(holdout_ll),
        'mean_predicted_prob': float(holdout_probs.mean()),
        'actual_event_rate': float(holdout_events.mean()),
    }

    print(f"  Holdout LL = {holdout_ll:.2f} "
          f"(events: {holdout_events.sum()}/{n_total - train_end} days)")

    return params_result, validation


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 6: FIT GARCH(1,1) TO FINANCIAL CRASH SEQUENCES")
    print("=" * 60)

    summary = load_json(RESULTS_DIR / "event_extraction_summary.json")

    all_params = {}
    all_validation = {}

    for key in summary['financial']:
        info = CRASH_EPISODES[key]
        params, validation = fit_garch_episode(key, info)

        if params is not None:
            all_params[key] = params
        if validation is not None:
            all_validation[key] = validation

    save_json(all_params, RESULTS_DIR / "financial_garch_params.json")
    save_json(all_validation, RESULTS_DIR / "financial_garch_validation.json")

    print("\n" + "=" * 60)
    print("GARCH FITTING COMPLETE")
    print(f"  Episodes fitted: {len(all_params)}")
    print(f"  Validations completed: {len(all_validation)}")
    print("=" * 60)
