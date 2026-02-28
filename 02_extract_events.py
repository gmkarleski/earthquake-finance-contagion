"""
02_extract_events.py — Threshold detection and event catalog construction.

For each financial crash episode:
  1. Identify the mainshock (largest single-day drop in the search window)
  2. Compute the event threshold (-2σ from pre-crash calibration window)
  3. Extract all aftershock events in the 90-day post-mainshock window
  4. Record event times and magnitudes as a point process catalog

For each earthquake sequence:
  Load the USGS catalog from 01_fetch_data.py and format as a point process.

Outputs:
    data/financial_events_{episode_key}.csv
    data/earthquake_events_{event_key}.csv
    results/event_extraction_summary.json

Runtime: ~5s
"""

import pandas as pd
import numpy as np
from core import (DATA_DIR, RESULTS_DIR, CRASH_EPISODES, EARTHQUAKE_EVENTS,
                  MIN_EVENT_COUNT, save_json)

# ---------------------------------------------------------------------------
# Financial event extraction
# ---------------------------------------------------------------------------

def extract_financial_events(episode_key, episode_info, sp500):
    """
    Extract financial aftershock events for one crash episode.

    Returns dict with event catalog and metadata, or None if insufficient events.
    """
    label = episode_info['label']
    print(f"\n--- {label} ---")

    # 1. Find mainshock: largest single-day drop in search window
    mask = (
        (sp500.index >= episode_info['search_start']) &
        (sp500.index <= episode_info['search_end'])
    )
    window = sp500.loc[mask]

    mainshock_idx = window['log_return'].idxmin()
    mainshock_return = window.loc[mainshock_idx, 'log_return']
    print(f"  Mainshock: {mainshock_idx.date()}, return = {mainshock_return:.4f} "
          f"({mainshock_return*100:.2f}%)")

    # 2. Compute threshold from pre-crash calibration window
    # Find the position of mainshock in the full index
    mainshock_pos = sp500.index.get_loc(mainshock_idx)
    cal_end = mainshock_pos - episode_info['calibration_gap']
    cal_start = cal_end - episode_info['calibration_days']

    if cal_start < 0:
        print(f"  WARNING: Insufficient calibration data, using available range")
        cal_start = 0

    calibration_returns = sp500.iloc[cal_start:cal_end]['log_return']
    sigma = calibration_returns.std()
    threshold = -2 * sigma
    print(f"  Calibration σ = {sigma:.5f}, threshold = {threshold:.5f} "
          f"({threshold*100:.3f}%)")

    # 3. Extract aftershock events
    aftershock_start = mainshock_pos + 1  # day after mainshock
    aftershock_end = aftershock_start + episode_info['aftershock_trading_days']
    aftershock_end = min(aftershock_end, len(sp500))

    aftershock_window = sp500.iloc[aftershock_start:aftershock_end].copy()

    # Events: days where return < threshold
    events = aftershock_window[aftershock_window['log_return'] < threshold].copy()

    # Compute trading days since mainshock for event rows
    # Build a mapping: date -> trading day number (1-indexed)
    trading_day_map = {date: i + 1 for i, date in enumerate(aftershock_window.index)}
    events['trading_days_since_mainshock'] = [
        trading_day_map[d] for d in events.index
    ]

    # Calendar days since mainshock
    events['calendar_days_since_mainshock'] = (
        (events.index - mainshock_idx).days
    ).astype(float)

    events['magnitude'] = events['log_return'].abs()  # |r_t| as magnitude

    n_events = len(events)
    print(f"  Aftershock events: {n_events} (out of "
          f"{len(aftershock_window)} trading days)")

    # Check minimum event count
    if n_events < MIN_EVENT_COUNT:
        print(f"  *** DROPPED: Only {n_events} events, below minimum of "
              f"{MIN_EVENT_COUNT}. ***")
        return None

    # Save catalog
    catalog = pd.DataFrame({
        'date': events.index,
        'log_return': events['log_return'].values,
        'magnitude': events['magnitude'].values,
        'calendar_days': events['calendar_days_since_mainshock'].values,
        'trading_days': events['trading_days_since_mainshock'],
    })

    outpath = DATA_DIR / f"financial_events_{episode_key}.csv"
    catalog.to_csv(outpath, index=False)
    print(f"  Saved to {outpath}")

    # Also save the full daily series for GARCH fitting
    full_window = aftershock_window[['log_return']].copy()
    full_window['event'] = (full_window['log_return'] < threshold).astype(int)
    full_window['trading_day'] = range(1, len(full_window) + 1)
    full_outpath = DATA_DIR / f"financial_daily_{episode_key}.csv"
    full_window.to_csv(full_outpath)
    print(f"  Full daily series saved to {full_outpath}")

    return {
        'label': label,
        'mainshock_date': str(mainshock_idx.date()),
        'mainshock_return': float(mainshock_return),
        'calibration_sigma': float(sigma),
        'threshold': float(threshold),
        'n_events': n_events,
        'n_trading_days': len(aftershock_window),
        'event_rate': float(n_events / len(aftershock_window)),
    }


# ---------------------------------------------------------------------------
# Earthquake event formatting
# ---------------------------------------------------------------------------

def format_earthquake_events(event_key, event_info):
    """
    Load raw USGS catalog and format as standardized event catalog.
    """
    label = event_info['label']
    print(f"\n--- {label} ---")

    raw_path = DATA_DIR / f"earthquake_{event_key}.csv"
    if not raw_path.exists():
        print(f"  ERROR: Raw data not found at {raw_path}")
        return None

    df = pd.read_csv(raw_path)

    catalog = pd.DataFrame({
        'time': df['time'],
        'days_since_mainshock': df['days_since_mainshock'],
        'magnitude': df['mag'],
        'latitude': df['latitude'],
        'longitude': df['longitude'],
        'depth': df['depth'],
    })

    outpath = DATA_DIR / f"earthquake_events_{event_key}.csv"
    catalog.to_csv(outpath, index=False)

    n_events = len(catalog)
    print(f"  {n_events} aftershocks formatted")
    print(f"  Magnitude range: {catalog['magnitude'].min():.1f} – "
          f"{catalog['magnitude'].max():.1f}")

    if n_events < MIN_EVENT_COUNT:
        print(f"  *** WARNING: Only {n_events} events. ***")

    return {
        'label': label,
        'n_events': n_events,
        'min_magnitude': float(catalog['magnitude'].min()),
        'max_magnitude': float(catalog['magnitude'].max()),
        'mainshock_magnitude': event_info['magnitude'],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 2: EVENT EXTRACTION")
    print("=" * 60)

    # Load S&P 500 data
    sp500_path = DATA_DIR / "sp500_daily.csv"
    sp500 = pd.read_csv(sp500_path, index_col='Date', parse_dates=True)

    summary = {'financial': {}, 'earthquake': {}}

    # --- Financial events ---
    print("\n### FINANCIAL EVENT EXTRACTION ###")
    dropped_episodes = []

    for key, info in CRASH_EPISODES.items():
        result = extract_financial_events(key, info, sp500)
        if result is not None:
            summary['financial'][key] = result
        else:
            dropped_episodes.append(key)

    if dropped_episodes:
        print(f"\n  Dropped episodes (< {MIN_EVENT_COUNT} events): "
              f"{dropped_episodes}")

    # --- Earthquake events ---
    print("\n### EARTHQUAKE EVENT FORMATTING ###")

    for key, info in EARTHQUAKE_EVENTS.items():
        result = format_earthquake_events(key, info)
        if result is not None:
            summary['earthquake'][key] = result

    # Save summary
    save_json(summary, RESULTS_DIR / "event_extraction_summary.json")

    print("\n" + "=" * 60)
    print("EVENT EXTRACTION COMPLETE")
    print(f"  Financial episodes retained: "
          f"{len(summary['financial'])} / {len(CRASH_EPISODES)}")
    print(f"  Earthquake sequences: {len(summary['earthquake'])}")
    print("=" * 60)
