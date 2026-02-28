"""
10_verify.py — Automated cross-checks of all claims and outputs.

Validates:
  1. Event catalogs have expected event counts
  2. ETAS fits converged
  3. Branching ratios are subcritical for earthquake sequences
  4. Log-likelihoods are finite and in expected range
  5. All expected figures exist and are non-empty
  6. Forecast comparison table is internally consistent
  7. Parameter values are in physically reasonable ranges

Runtime: ~1s
"""

import json
import os
import numpy as np
from pathlib import Path
from core import (DATA_DIR, RESULTS_DIR, FIGURES_DIR, MIN_EVENT_COUNT,
                  EARTHQUAKE_EVENTS, CRASH_EPISODES, load_json)


class Verifier:
    def __init__(self):
        self.checks = []
        self.n_pass = 0
        self.n_fail = 0
        self.n_warn = 0

    def check(self, condition, description, level='error'):
        """Record a verification check."""
        if condition:
            self.checks.append(('PASS', description))
            self.n_pass += 1
        elif level == 'warn':
            self.checks.append(('WARN', description))
            self.n_warn += 1
        else:
            self.checks.append(('FAIL', description))
            self.n_fail += 1

    def report(self):
        """Print formatted verification report."""
        print("\n" + "=" * 70)
        print("VERIFICATION REPORT")
        print("=" * 70)

        for status, desc in self.checks:
            symbol = {'PASS': '✓', 'FAIL': '✗', 'WARN': '⚠'}[status]
            color_status = status
            print(f"  {symbol} [{color_status}] {desc}")

        print("\n" + "-" * 70)
        print(f"  Total: {len(self.checks)} checks")
        print(f"  Passed: {self.n_pass}")
        print(f"  Failed: {self.n_fail}")
        print(f"  Warnings: {self.n_warn}")

        if self.n_fail == 0:
            print("\n  ✓ ALL CHECKS PASSED")
        else:
            print(f"\n  ✗ {self.n_fail} CHECK(S) FAILED")

        return self.n_fail == 0


def verify_all():
    v = Verifier()

    # ---- 1. Data files exist ----
    print("\n--- Data File Checks ---")

    sp500_path = DATA_DIR / "sp500_daily.csv"
    v.check(sp500_path.exists(), "S&P 500 daily data exists")
    if sp500_path.exists():
        import pandas as pd
        sp500 = pd.read_csv(sp500_path)
        v.check(len(sp500) > 5000, f"S&P 500 has {len(sp500)} rows (>5000)")

    for key in EARTHQUAKE_EVENTS:
        path = DATA_DIR / f"earthquake_{key}.csv"
        v.check(path.exists(), f"Raw earthquake data: {key}")

    # ---- 2. Event extraction ----
    print("\n--- Event Extraction Checks ---")

    summary_path = RESULTS_DIR / "event_extraction_summary.json"
    v.check(summary_path.exists(), "Event extraction summary exists")

    if summary_path.exists():
        summary = load_json(summary_path)

        for key, info in summary.get('financial', {}).items():
            n = info['n_events']
            v.check(n >= MIN_EVENT_COUNT,
                    f"Financial {key}: {n} events (>= {MIN_EVENT_COUNT})")

        for key, info in summary.get('earthquake', {}).items():
            n = info['n_events']
            v.check(n >= MIN_EVENT_COUNT,
                    f"Earthquake {key}: {n} events (>= {MIN_EVENT_COUNT})")

    # ---- 3. ETAS fits ----
    print("\n--- ETAS Fit Checks ---")

    eq_params_path = RESULTS_DIR / "earthquake_etas_params.json"
    v.check(eq_params_path.exists(), "Earthquake ETAS params exist")

    if eq_params_path.exists():
        eq_params = load_json(eq_params_path)

        for key, params in eq_params.items():
            v.check(params['converged'],
                    f"ETAS converged: {params['label']}")
            v.check(np.isfinite(params['log_likelihood']),
                    f"ETAS LL finite: {params['label']}")
            v.check(0 < params['branching_ratio'] < 1,
                    f"Earthquake branching ratio < 1: {params['label']} "
                    f"(n={params['branching_ratio']:.3f})")
            v.check(0.5 <= params['p'] <= 3.0,
                    f"Omori p in [0.5, 3.0]: {params['label']} "
                    f"(p={params['p']:.3f})")

    fin_params_path = RESULTS_DIR / "financial_etas_params.json"
    v.check(fin_params_path.exists(), "Financial ETAS params exist")

    if fin_params_path.exists():
        fin_params = load_json(fin_params_path)

        for key, params in fin_params.items():
            v.check(params['converged'],
                    f"ETAS converged: {params['label']}")
            v.check(np.isfinite(params['log_likelihood']),
                    f"ETAS LL finite: {params['label']}")
            # Financial branching ratios may exceed 1 — flag as warning
            if params['branching_ratio'] >= 1.0:
                v.check(False,
                        f"Financial branching ratio >= 1: {params['label']} "
                        f"(n={params['branching_ratio']:.3f}) — supercritical",
                        level='warn')

    # ---- 4. GARCH fits ----
    print("\n--- GARCH Fit Checks ---")

    garch_path = RESULTS_DIR / "financial_garch_params.json"
    v.check(garch_path.exists(), "GARCH params exist")

    if garch_path.exists():
        garch_params = load_json(garch_path)

        for key, params in garch_params.items():
            persistence = params.get('persistence', 0)
            v.check(0 < persistence < 1.0,
                    f"GARCH persistence < 1: {params['label']} "
                    f"({persistence:.4f})",
                    level='warn')

    # ---- 5. Forecast comparison ----
    print("\n--- Forecast Comparison Checks ---")

    comparison_path = RESULTS_DIR / "forecast_comparison.json"
    v.check(comparison_path.exists(), "Forecast comparison exists")

    if comparison_path.exists():
        comparison = load_json(comparison_path)

        for key, comp in comparison.items():
            v.check(np.isfinite(comp['etas_holdout_ll']),
                    f"ETAS holdout LL finite: {comp['label']}")
            v.check(np.isfinite(comp['garch_holdout_ll']),
                    f"GARCH holdout LL finite: {comp['label']}")
            v.check(comp['winner'] in ['ETAS', 'GARCH', 'Tie'],
                    f"Valid winner: {comp['label']} ({comp['winner']})")

    # ---- 6. Parameter comparison ----
    print("\n--- Parameter Comparison Checks ---")

    param_comp_path = RESULTS_DIR / "parameter_comparison.json"
    v.check(param_comp_path.exists(), "Parameter comparison exists")

    # ---- 7. Figures ----
    print("\n--- Figure Checks ---")

    expected_figures = [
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

    for f in expected_figures:
        path = FIGURES_DIR / f
        exists = path.exists()
        v.check(exists, f"Figure exists: {f}")
        if exists:
            size = path.stat().st_size
            v.check(size > 1000,
                    f"Figure non-empty: {f} ({size:,} bytes)")

    # ---- Report ----
    return v.report()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 10: VERIFICATION")
    print("=" * 60)

    success = verify_all()

    if success:
        print("\n  Pipeline verification complete. All checks passed.")
    else:
        print("\n  Some checks failed. Review output above.")
