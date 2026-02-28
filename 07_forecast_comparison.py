"""
07_forecast_comparison.py — Rolling-window forecast horse race: ETAS vs GARCH.

Preregistered primary metric: log-likelihood of the held-out binary event
sequence under each model's predicted daily probabilities.

Both models are evaluated on the identical binary event/no-event sequence
over the same held-out window (last ~1/3 of each crash episode).

Outputs:
    results/forecast_comparison.json
    figures/forecast_comparison.png

Runtime: ~10s (uses pre-computed validation results)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from core import (RESULTS_DIR, FIGURES_DIR, setup_plot_style,
                  save_json, load_json)


def build_comparison_table():
    """
    Assemble the forecast comparison from ETAS and GARCH validation results.
    """
    etas_val = load_json(RESULTS_DIR / "financial_etas_validation.json")
    garch_val = load_json(RESULTS_DIR / "financial_garch_validation.json")
    eq_val = load_json(RESULTS_DIR / "earthquake_etas_validation.json")

    comparison = {}

    # Financial episodes — head-to-head
    all_keys = set(etas_val.keys()) & set(garch_val.keys())

    for key in sorted(all_keys):
        e = etas_val[key]
        g = garch_val[key]

        etas_ll = e['holdout_log_likelihood']
        garch_ll = g['holdout_log_likelihood']

        # Higher log-likelihood = better
        if etas_ll > garch_ll:
            winner = 'ETAS'
            margin = etas_ll - garch_ll
        elif garch_ll > etas_ll:
            winner = 'GARCH'
            margin = garch_ll - etas_ll
        else:
            winner = 'Tie'
            margin = 0.0

        comparison[key] = {
            'label': e['label'],
            'etas_holdout_ll': float(etas_ll),
            'garch_holdout_ll': float(garch_ll),
            'winner': winner,
            'll_margin': float(margin),
            'holdout_events': e['holdout_events'],
            'holdout_days': e.get('holdout_trading_days',
                                  g['holdout_trading_days']),
            'etas_mean_prob': float(e['mean_predicted_prob']),
            'garch_mean_prob': float(g['mean_predicted_prob']),
            'actual_event_rate': float(e['actual_event_rate']),
        }

    # Add earthquake ETAS performance ceiling
    eq_ceiling = {}
    for key, val in eq_val.items():
        eq_ceiling[key] = {
            'label': val['label'],
            'etas_holdout_ll': float(val['holdout_log_likelihood']),
            'holdout_events': val['holdout_events'],
            'holdout_days': val['holdout_days'],
        }

    return comparison, eq_ceiling


def plot_comparison(comparison, eq_ceiling, colors):
    """Bar chart comparing ETAS vs GARCH held-out log-likelihood."""
    labels = [comparison[k]['label'] for k in sorted(comparison.keys())]
    etas_lls = [comparison[k]['etas_holdout_ll']
                for k in sorted(comparison.keys())]
    garch_lls = [comparison[k]['garch_holdout_ll']
                 for k in sorted(comparison.keys())]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width/2, etas_lls, width, label='ETAS',
                   color=colors['seismic'], alpha=0.85)
    bars2 = ax.bar(x + width/2, garch_lls, width, label='GARCH',
                   color=colors['financial'], alpha=0.85)

    ax.set_xlabel('Crash Episode')
    ax.set_ylabel('Held-out Log-Likelihood (higher = better)')
    ax.set_title('Forecast Comparison: ETAS vs GARCH(1,1)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right', fontsize=9)
    ax.legend()
    ax.axhline(y=0, color='#606060', linewidth=0.5, linestyle='--')

    # Annotate winners
    for i, key in enumerate(sorted(comparison.keys())):
        winner = comparison[key]['winner']
        margin = comparison[key]['ll_margin']
        y_pos = max(etas_lls[i], garch_lls[i]) + 0.5
        ax.annotate(f'{winner}\n(Δ={margin:.1f})', xy=(i, y_pos),
                    ha='center', fontsize=7, color='#a0a0a0')

    plt.tight_layout()
    outpath = FIGURES_DIR / "forecast_comparison.png"
    fig.savefig(outpath, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


def print_summary_table(comparison, eq_ceiling):
    """Print formatted comparison table."""
    print("\n" + "=" * 80)
    print("FORECAST COMPARISON: ETAS vs GARCH (Primary Metric: Log-Likelihood)")
    print("=" * 80)
    print(f"{'Episode':<22} {'ETAS LL':>10} {'GARCH LL':>10} "
          f"{'Winner':>8} {'Margin':>8} {'Events':>7}")
    print("-" * 80)

    etas_wins = 0
    garch_wins = 0

    for key in sorted(comparison.keys()):
        c = comparison[key]
        print(f"{c['label']:<22} {c['etas_holdout_ll']:>10.2f} "
              f"{c['garch_holdout_ll']:>10.2f} "
              f"{c['winner']:>8} {c['ll_margin']:>8.2f} "
              f"{c['holdout_events']:>3}/{c['holdout_days']}")

        if c['winner'] == 'ETAS':
            etas_wins += 1
        elif c['winner'] == 'GARCH':
            garch_wins += 1

    print("-" * 80)
    print(f"ETAS wins: {etas_wins}, GARCH wins: {garch_wins}")

    if eq_ceiling:
        print("\n--- Earthquake ETAS Performance Ceiling ---")
        for key in sorted(eq_ceiling.keys()):
            c = eq_ceiling[key]
            print(f"  {c['label']:<22} LL = {c['etas_holdout_ll']:>10.2f} "
                  f"({c['holdout_events']}/{c['holdout_days']} days)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 7: FORECAST COMPARISON (ETAS vs GARCH)")
    print("=" * 60)

    colors = setup_plot_style()
    comparison, eq_ceiling = build_comparison_table()

    save_json(comparison, RESULTS_DIR / "forecast_comparison.json")
    save_json(eq_ceiling, RESULTS_DIR / "earthquake_performance_ceiling.json")

    plot_comparison(comparison, eq_ceiling, colors)
    print_summary_table(comparison, eq_ceiling)

    print("\n" + "=" * 60)
    print("FORECAST COMPARISON COMPLETE")
    print("=" * 60)
