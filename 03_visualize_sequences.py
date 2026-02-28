"""
03_visualize_sequences.py — Side-by-side earthquake/financial clustering plots.

For each sequence (financial and seismic), produce:
  1. Event rate over time (events per day, binned)
  2. Cumulative event count vs. time
  3. Magnitude-frequency distribution (log scale)

Outputs:
    figures/event_rate_comparison.png
    figures/cumulative_comparison.png
    figures/magnitude_distribution.png
    figures/individual_sequences/  (one per sequence)

Runtime: ~10s
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from core import (DATA_DIR, FIGURES_DIR, RESULTS_DIR, CRASH_EPISODES,
                  EARTHQUAKE_EVENTS, setup_plot_style, load_json)

def load_financial_events():
    """Load all financial event catalogs that passed the minimum count."""
    summary = load_json(RESULTS_DIR / "event_extraction_summary.json")
    events = {}
    for key in summary['financial']:
        path = DATA_DIR / f"financial_events_{key}.csv"
        df = pd.read_csv(path)
        events[key] = {
            'times': df['calendar_days'].values,
            'magnitudes': df['magnitude'].values,
            'label': summary['financial'][key]['label'],
        }
    return events


def load_earthquake_events():
    """Load all earthquake event catalogs."""
    summary = load_json(RESULTS_DIR / "event_extraction_summary.json")
    events = {}
    for key in summary['earthquake']:
        path = DATA_DIR / f"earthquake_events_{key}.csv"
        df = pd.read_csv(path)
        events[key] = {
            'times': df['days_since_mainshock'].values,
            'magnitudes': df['magnitude'].values,
            'label': summary['earthquake'][key]['label'],
        }
    return events


def plot_event_rate_comparison(fin_events, eq_events, colors):
    """Event rate over time — financial and seismic side by side."""
    n_fin = len(fin_events)
    n_eq = len(eq_events)
    n_cols = max(n_fin, n_eq)

    fig, axes = plt.subplots(2, n_cols, figsize=(4 * n_cols, 6),
                             squeeze=False)

    bin_width = 5  # days per bin

    # Earthquake sequences (top row)
    for i, (key, ev) in enumerate(eq_events.items()):
        ax = axes[0, i]
        bins = np.arange(0, 91, bin_width)
        ax.hist(ev['times'], bins=bins, color=colors['seismic'],
                alpha=0.8, edgecolor='none')
        ax.set_title(ev['label'], fontsize=10)
        ax.set_xlim(0, 90)
        if i == 0:
            ax.set_ylabel('Events per 5-day bin', fontsize=9)

    # Financial sequences (bottom row)
    for i, (key, ev) in enumerate(fin_events.items()):
        ax = axes[1, i]
        bins = np.arange(0, 91, bin_width)
        ax.hist(ev['times'], bins=bins, color=colors['financial'],
                alpha=0.8, edgecolor='none')
        ax.set_title(ev['label'], fontsize=10)
        ax.set_xlabel('Days since mainshock', fontsize=9)
        ax.set_xlim(0, 90)
        if i == 0:
            ax.set_ylabel('Events per 5-day bin', fontsize=9)

    # Hide unused axes
    for row in range(2):
        n_used = n_eq if row == 0 else n_fin
        for i in range(n_used, n_cols):
            axes[row, i].set_visible(False)

    fig.suptitle('Aftershock Event Rate Over Time', fontsize=14, y=1.02)
    axes[0, 0].annotate('Earthquakes', xy=(0, 0.5),
                         xycoords=('figure fraction', 'axes fraction'),
                         fontsize=11, color=colors['seismic'],
                         ha='left', va='center',
                         xytext=(-60, 0), textcoords='offset points')

    plt.tight_layout()
    outpath = FIGURES_DIR / "event_rate_comparison.png"
    fig.savefig(outpath, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


def plot_cumulative_comparison(fin_events, eq_events, colors):
    """Cumulative event count — all sequences on one plot per domain."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Earthquakes
    for key, ev in eq_events.items():
        times_sorted = np.sort(ev['times'])
        cumulative = np.arange(1, len(times_sorted) + 1)
        ax1.plot(times_sorted, cumulative, label=ev['label'],
                 linewidth=1.5, alpha=0.9)

    ax1.set_xlabel('Days since mainshock')
    ax1.set_ylabel('Cumulative event count')
    ax1.set_title('Earthquake Aftershocks', color=colors['seismic'])
    ax1.legend(fontsize=8)
    ax1.set_xlim(0, 90)

    # Financial
    for key, ev in fin_events.items():
        times_sorted = np.sort(ev['times'])
        cumulative = np.arange(1, len(times_sorted) + 1)
        ax2.plot(times_sorted, cumulative, label=ev['label'],
                 linewidth=1.5, alpha=0.9)

    ax2.set_xlabel('Days since mainshock')
    ax2.set_ylabel('Cumulative event count')
    ax2.set_title('Financial Aftershocks', color=colors['financial'])
    ax2.legend(fontsize=8)
    ax2.set_xlim(0, 90)

    plt.tight_layout()
    outpath = FIGURES_DIR / "cumulative_comparison.png"
    fig.savefig(outpath, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


def plot_magnitude_distributions(fin_events, eq_events, colors):
    """Magnitude-frequency distribution (log scale)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Earthquakes — Gutenberg-Richter style
    for key, ev in eq_events.items():
        mags = np.sort(ev['magnitudes'])
        # Complementary cumulative distribution
        exceedance = np.arange(len(mags), 0, -1)
        ax1.semilogy(mags, exceedance, 'o', label=ev['label'],
                     markersize=3, alpha=0.7)

    ax1.set_xlabel('Magnitude')
    ax1.set_ylabel('N(≥ M)')
    ax1.set_title('Earthquake Magnitude Distribution', color=colors['seismic'])
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Financial — similar treatment with |return| as magnitude
    for key, ev in fin_events.items():
        mags = np.sort(ev['magnitudes'])
        exceedance = np.arange(len(mags), 0, -1)
        ax2.semilogy(mags * 100, exceedance, 'o', label=ev['label'],
                     markersize=3, alpha=0.7)

    ax2.set_xlabel('|Return| (%)')
    ax2.set_ylabel('N(≥ |r|)')
    ax2.set_title('Financial Drop Magnitude Distribution',
                  color=colors['financial'])
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    outpath = FIGURES_DIR / "magnitude_distribution.png"
    fig.savefig(outpath, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 3: VISUALIZATION")
    print("=" * 60)

    colors = setup_plot_style()
    fin_events = load_financial_events()
    eq_events = load_earthquake_events()

    print(f"\n  Financial episodes: {list(fin_events.keys())}")
    print(f"  Earthquake sequences: {list(eq_events.keys())}")

    plot_event_rate_comparison(fin_events, eq_events, colors)
    plot_cumulative_comparison(fin_events, eq_events, colors)
    plot_magnitude_distributions(fin_events, eq_events, colors)

    print("\n" + "=" * 60)
    print("VISUALIZATION COMPLETE")
    print("=" * 60)
