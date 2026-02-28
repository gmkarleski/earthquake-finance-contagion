"""
08_parameter_comparison.py — Cross-domain ETAS parameter analysis.

Compares fitted ETAS parameters between earthquake and financial sequences:
  - Omori decay exponent p
  - Branching ratio n
  - Magnitude-scaling exponent α
  - Background rate μ (normalized)

Identifies where financial parameters fall within/outside earthquake ranges.

Outputs:
    results/parameter_comparison.json
    figures/parameter_comparison_p.png
    figures/parameter_comparison_branching.png
    figures/parameter_scatter.png

Runtime: ~5s
"""

import numpy as np
import matplotlib.pyplot as plt
from core import (RESULTS_DIR, FIGURES_DIR, setup_plot_style,
                  save_json, load_json)


def extract_parameter_arrays():
    """Load ETAS params for both domains and organize for comparison."""
    eq_params = load_json(RESULTS_DIR / "earthquake_etas_params.json")
    fin_params = load_json(RESULTS_DIR / "financial_etas_params.json")

    def extract(params_dict, param_name):
        return {k: v[param_name] for k, v in params_dict.items()
                if v is not None and param_name in v}

    result = {
        'earthquake': {
            'p': extract(eq_params, 'p'),
            'branching_ratio': extract(eq_params, 'branching_ratio'),
            'alpha': extract(eq_params, 'alpha'),
            'mu': extract(eq_params, 'mu'),
            'K': extract(eq_params, 'K'),
            'c': extract(eq_params, 'c'),
            'labels': {k: v['label'] for k, v in eq_params.items()},
        },
        'financial': {
            'p': extract(fin_params, 'p'),
            'branching_ratio': extract(fin_params, 'branching_ratio'),
            'alpha': extract(fin_params, 'alpha'),
            'mu': extract(fin_params, 'mu'),
            'K': extract(fin_params, 'K'),
            'c': extract(fin_params, 'c'),
            'labels': {k: v['label'] for k, v in fin_params.items()},
        },
    }

    return result


def plot_parameter_comparison(param_data, param_name, ylabel, title,
                               filename, colors):
    """
    Side-by-side dot plot of a single parameter across both domains.
    """
    eq_vals = param_data['earthquake'][param_name]
    fin_vals = param_data['financial'][param_name]
    eq_labels = param_data['earthquake']['labels']
    fin_labels = param_data['financial']['labels']

    fig, ax = plt.subplots(figsize=(10, 5))

    # Earthquake points
    eq_keys = sorted(eq_vals.keys())
    eq_y = [eq_vals[k] for k in eq_keys]
    eq_x = np.arange(len(eq_keys))
    ax.scatter(eq_x, eq_y, s=80, color=colors['seismic'],
               zorder=3, label='Earthquake', marker='o')
    for i, k in enumerate(eq_keys):
        ax.annotate(eq_labels[k], (eq_x[i], eq_y[i]),
                    textcoords="offset points", xytext=(0, 10),
                    fontsize=7, ha='center', color=colors['seismic_light'])

    # Earthquake range band
    if len(eq_y) >= 2:
        eq_min, eq_max = min(eq_y), max(eq_y)
        eq_mean = np.mean(eq_y)
        ax.axhspan(eq_min, eq_max, alpha=0.15, color=colors['seismic'],
                   label=f'Earthquake range')
        ax.axhline(eq_mean, color=colors['seismic'], linewidth=0.8,
                   linestyle='--', alpha=0.5)

    # Financial points
    fin_keys = sorted(fin_vals.keys())
    fin_y = [fin_vals[k] for k in fin_keys]
    fin_x = np.arange(len(eq_keys), len(eq_keys) + len(fin_keys))
    ax.scatter(fin_x, fin_y, s=80, color=colors['financial'],
               zorder=3, label='Financial', marker='s')
    for i, k in enumerate(fin_keys):
        ax.annotate(fin_labels[k], (fin_x[i], fin_y[i]),
                    textcoords="offset points", xytext=(0, 10),
                    fontsize=7, ha='center', color=colors['financial_light'])

    # Separator
    sep_x = len(eq_keys) - 0.5
    ax.axvline(sep_x, color='#404040', linewidth=1, linestyle=':')

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.set_xticks([])
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    outpath = FIGURES_DIR / filename
    fig.savefig(outpath, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


def plot_parameter_scatter(param_data, colors):
    """
    Scatter plot: p vs branching_ratio, colored by domain.
    This is the key figure showing structural similarity/divergence.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    eq_labels = param_data['earthquake']['labels']
    fin_labels = param_data['financial']['labels']

    # Earthquake
    for k in param_data['earthquake']['p']:
        if k in param_data['earthquake']['branching_ratio']:
            p = param_data['earthquake']['p'][k]
            n = param_data['earthquake']['branching_ratio'][k]
            ax.scatter(p, n, s=100, color=colors['seismic'],
                       marker='o', zorder=3, edgecolors='white',
                       linewidths=0.5)
            ax.annotate(eq_labels[k], (p, n),
                        textcoords="offset points", xytext=(8, 5),
                        fontsize=8, color=colors['seismic_light'])

    # Financial
    for k in param_data['financial']['p']:
        if k in param_data['financial']['branching_ratio']:
            p = param_data['financial']['p'][k]
            n = param_data['financial']['branching_ratio'][k]
            ax.scatter(p, n, s=100, color=colors['financial'],
                       marker='s', zorder=3, edgecolors='white',
                       linewidths=0.5)
            ax.annotate(fin_labels[k], (p, n),
                        textcoords="offset points", xytext=(8, 5),
                        fontsize=8, color=colors['financial_light'])

    ax.set_xlabel('Omori decay exponent p')
    ax.set_ylabel('Branching ratio n')
    ax.set_title('Structural Fingerprint: Earthquakes vs Financial Crashes')
    ax.grid(True, alpha=0.3)

    # Reference lines
    ax.axhline(1.0, color=colors['accent'], linewidth=0.8, linestyle='--',
               alpha=0.5, label='n=1 (critical)')

    # Add legend manually
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['seismic'],
               markersize=10, label='Earthquake'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=colors['financial'],
               markersize=10, label='Financial'),
        Line2D([0], [0], color=colors['accent'], linewidth=0.8, linestyle='--',
               label='n = 1 (critical)'),
    ]
    ax.legend(handles=legend_elements, fontsize=9)

    plt.tight_layout()
    outpath = FIGURES_DIR / "parameter_scatter.png"
    fig.savefig(outpath, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


def compute_anomalies(param_data):
    """
    Identify financial episodes where ETAS parameters fall outside
    the earthquake range.
    """
    anomalies = {}

    for param_name in ['p', 'branching_ratio', 'alpha', 'c']:
        eq_vals = list(param_data['earthquake'][param_name].values())
        if len(eq_vals) < 2:
            continue

        eq_min = min(eq_vals)
        eq_max = max(eq_vals)
        eq_mean = np.mean(eq_vals)
        eq_std = np.std(eq_vals)

        for k, v in param_data['financial'][param_name].items():
            label = param_data['financial']['labels'][k]

            if v < eq_min or v > eq_max:
                direction = 'above' if v > eq_max else 'below'
                deviation_sigma = abs(v - eq_mean) / eq_std if eq_std > 0 else 0

                if k not in anomalies:
                    anomalies[k] = {'label': label, 'deviations': []}

                anomalies[k]['deviations'].append({
                    'parameter': param_name,
                    'financial_value': float(v),
                    'earthquake_range': [float(eq_min), float(eq_max)],
                    'earthquake_mean': float(eq_mean),
                    'direction': direction,
                    'deviation_sigma': float(deviation_sigma),
                })

    return anomalies


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 8: CROSS-DOMAIN PARAMETER COMPARISON")
    print("=" * 60)

    colors = setup_plot_style()
    param_data = extract_parameter_arrays()

    # Parameter comparison plots
    plot_parameter_comparison(
        param_data, 'p', 'Omori decay exponent p',
        'Temporal Decay Structure', 'parameter_comparison_p.png', colors
    )

    plot_parameter_comparison(
        param_data, 'branching_ratio', 'Branching ratio n',
        'Cascade Self-Excitation', 'parameter_comparison_branching.png', colors
    )

    # Key scatter plot
    plot_parameter_scatter(param_data, colors)

    # Anomaly detection
    anomalies = compute_anomalies(param_data)

    # Summary
    result = {
        'earthquake_params': {
            k: {p: param_data['earthquake'][p].get(k)
                for p in ['p', 'branching_ratio', 'alpha', 'mu', 'K', 'c']}
            for k in param_data['earthquake']['labels']
        },
        'financial_params': {
            k: {p: param_data['financial'][p].get(k)
                for p in ['p', 'branching_ratio', 'alpha', 'mu', 'K', 'c']}
            for k in param_data['financial']['labels']
        },
        'anomalies': anomalies,
    }

    save_json(result, RESULTS_DIR / "parameter_comparison.json")

    # Print anomalies
    if anomalies:
        print("\n--- ANOMALIES (financial outside earthquake range) ---")
        for k, info in anomalies.items():
            print(f"\n  {info['label']}:")
            for d in info['deviations']:
                print(f"    {d['parameter']}: {d['financial_value']:.3f} "
                      f"({d['direction']} earthquake range "
                      f"[{d['earthquake_range'][0]:.3f}, "
                      f"{d['earthquake_range'][1]:.3f}])")
    else:
        print("\n  No anomalies detected — all financial parameters "
              "fall within earthquake ranges.")

    print("\n" + "=" * 60)
    print("PARAMETER COMPARISON COMPLETE")
    print("=" * 60)
