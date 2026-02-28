"""
09_generate_plots.py — Generate all publication figures.

Consolidates and regenerates all figures needed for the write-up,
including some additional summary figures not produced by earlier scripts.

Outputs:
    figures/omori_decay_comparison.png  — Omori decay curves, both domains
    figures/summary_table.png           — Visual summary table
    (also re-runs visualizations from 03, 07, 08 if needed)

Runtime: ~10s
"""

import numpy as np
import matplotlib.pyplot as plt
from core import (RESULTS_DIR, FIGURES_DIR, DATA_DIR, CRASH_EPISODES,
                  EARTHQUAKE_EVENTS, setup_plot_style, load_json)
import pandas as pd


def plot_omori_decay_curves(colors):
    """
    Plot empirical event rate decay for each sequence, overlaid with
    fitted Omori law curves. Side-by-side: earthquakes vs financial.
    """
    eq_params = load_json(RESULTS_DIR / "earthquake_etas_params.json")
    fin_params = load_json(RESULTS_DIR / "financial_etas_params.json")
    eq_summary = load_json(RESULTS_DIR / "event_extraction_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # --- Earthquakes ---
    for key in sorted(eq_params.keys()):
        path = DATA_DIR / f"earthquake_events_{key}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        times = df['days_since_mainshock'].values

        # Empirical rate: events per day in bins
        bins = np.arange(0.5, 91, 1)
        counts, edges = np.histogram(times, bins=bins)
        bin_centers = (edges[:-1] + edges[1:]) / 2

        # Smooth with moving average (3-day window)
        kernel = np.ones(3) / 3
        smoothed = np.convolve(counts, kernel, mode='same')

        ax1.plot(bin_centers, smoothed, alpha=0.6, linewidth=1.2,
                 label=eq_params[key]['label'])

        # Fitted Omori decay: rate ∝ 1/(t+c)^p
        p = eq_params[key]['p']
        c = eq_params[key]['c']
        t_fit = np.linspace(0.5, 90, 200)
        # Normalize to match observed peak rate
        peak_rate = smoothed[smoothed > 0].max() if np.any(smoothed > 0) else 1
        omori = peak_rate * ((0.5 + c) ** p) / (t_fit + c) ** p
        ax1.plot(t_fit, omori, '--', alpha=0.3, linewidth=0.8)

    ax1.set_xlabel('Days since mainshock')
    ax1.set_ylabel('Events per day (smoothed)')
    ax1.set_title('Earthquake Aftershock Decay', color=colors['seismic'])
    ax1.legend(fontsize=8)
    ax1.set_xlim(0, 90)
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)

    # --- Financial ---
    for key in sorted(fin_params.keys()):
        daily_path = DATA_DIR / f"financial_daily_{key}.csv"
        if not daily_path.exists():
            continue
        daily = pd.read_csv(daily_path, index_col='Date', parse_dates=True)

        # Compute calendar days from start
        cal_days = (daily.index - daily.index[0]).days.values.astype(float)
        events = daily['event'].values

        # Empirical rate in 5-day bins
        bins = np.arange(0, cal_days.max() + 5, 5)
        event_days = cal_days[events == 1]

        if len(event_days) == 0:
            continue

        counts, edges = np.histogram(event_days, bins=bins)
        bin_centers = (edges[:-1] + edges[1:]) / 2
        rate = counts / 5.0  # events per day

        ax2.plot(bin_centers, rate, 'o-', alpha=0.6, linewidth=1.2,
                 markersize=3, label=fin_params[key]['label'])

    ax2.set_xlabel('Calendar days since mainshock')
    ax2.set_ylabel('Events per day')
    ax2.set_title('Financial Aftershock Decay', color=colors['financial'])
    ax2.legend(fontsize=8)
    ax2.set_xlim(0, 130)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    outpath = FIGURES_DIR / "omori_decay_comparison.png"
    fig.savefig(outpath, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


def plot_summary_dashboard(colors):
    """
    Single-figure dashboard summarizing key results:
    - Forecast comparison bars
    - Parameter p comparison
    - Branching ratio comparison
    """
    comparison = load_json(RESULTS_DIR / "forecast_comparison.json")
    eq_params = load_json(RESULTS_DIR / "earthquake_etas_params.json")
    fin_params = load_json(RESULTS_DIR / "financial_etas_params.json")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: Forecast horse race
    ax = axes[0]
    keys = sorted(comparison.keys())
    labels = [comparison[k]['label'] for k in keys]
    etas_lls = [comparison[k]['etas_holdout_ll'] for k in keys]
    garch_lls = [comparison[k]['garch_holdout_ll'] for k in keys]

    x = np.arange(len(labels))
    width = 0.35
    ax.barh(x - width/2, etas_lls, width, label='ETAS',
            color=colors['seismic'], alpha=0.85)
    ax.barh(x + width/2, garch_lls, width, label='GARCH',
            color=colors['financial'], alpha=0.85)
    ax.set_yticks(x)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel('Held-out LL')
    ax.set_title('Forecast Comparison', fontsize=10)
    ax.legend(fontsize=8)

    # Panel 2: Omori p values
    ax = axes[1]
    eq_p = [eq_params[k]['p'] for k in sorted(eq_params.keys())]
    fin_p = [fin_params[k]['p'] for k in sorted(fin_params.keys())]
    eq_lbl = [eq_params[k]['label'] for k in sorted(eq_params.keys())]
    fin_lbl = [fin_params[k]['label'] for k in sorted(fin_params.keys())]

    all_p = eq_p + fin_p
    all_lbl = eq_lbl + fin_lbl
    all_colors = ([colors['seismic']] * len(eq_p) +
                  [colors['financial']] * len(fin_p))

    y = np.arange(len(all_p))
    ax.barh(y, all_p, color=all_colors, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(all_lbl, fontsize=7)
    ax.set_xlabel('Omori p')
    ax.set_title('Decay Exponent', fontsize=10)
    ax.axvline(1.0, color='#606060', linewidth=0.8, linestyle='--', alpha=0.5)

    # Panel 3: Branching ratios
    ax = axes[2]
    eq_n = [eq_params[k]['branching_ratio'] for k in sorted(eq_params.keys())]
    fin_n = [fin_params[k]['branching_ratio'] for k in sorted(fin_params.keys())]

    all_n = eq_n + fin_n
    ax.barh(y, all_n, color=all_colors, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(all_lbl, fontsize=7)
    ax.set_xlabel('Branching ratio n')
    ax.set_title('Self-Excitation', fontsize=10)
    ax.axvline(1.0, color=colors['accent'], linewidth=0.8, linestyle='--',
               alpha=0.5, label='n=1 (critical)')

    plt.tight_layout()
    outpath = FIGURES_DIR / "summary_dashboard.png"
    fig.savefig(outpath, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 9: GENERATE PUBLICATION FIGURES")
    print("=" * 60)

    colors = setup_plot_style()

    print("\nGenerating Omori decay comparison...")
    plot_omori_decay_curves(colors)

    print("\nGenerating summary dashboard...")
    plot_summary_dashboard(colors)

    # Verify all expected figures exist
    expected = [
        "event_rate_comparison.png",
        "cumulative_comparison.png",
        "magnitude_distribution.png",
        "forecast_comparison.png",
        "parameter_comparison_p.png",
        "parameter_comparison_branching.png",
        "parameter_scatter.png",
        "omori_decay_comparison.png",
        "summary_dashboard.png",
    ]

    print("\n--- Figure inventory ---")
    for f in expected:
        path = FIGURES_DIR / f
        status = "✓" if path.exists() else "✗ MISSING"
        print(f"  {status}  {f}")

    print("\n" + "=" * 60)
    print("FIGURE GENERATION COMPLETE")
    print("=" * 60)
