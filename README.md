# Earthquake Aftershock Models Applied to Financial Market Sell-Offs

**Author:** Gray Karleski (computational assistance by Claude)

Reproducibility code for "Do earthquake aftershock models predict financial crash clustering? ETAS vs GARCH across three crash episodes and five earthquake sequences."

## Overview

This code tests whether the ETAS (Epidemic-Type Aftershock Sequence) model — the standard seismological model for aftershock clustering — describes the temporal clustering of financial market sell-offs better than GARCH(1,1), the standard financial volatility model. We treat significant daily S&P 500 drops as point-process events analogous to earthquake aftershocks, fit identical ETAS models to both earthquake and financial sequences, and compare forecasting performance and structural parameters across domains.

The preregistered primary metric is the log-likelihood of a held-out binary event sequence under each model's predicted daily probabilities. Both models are evaluated on the same binary event/no-event sequence for apples-to-apples comparison.

## Requirements

```
pip install numpy scipy pandas matplotlib yfinance arch requests
```

## Scripts (run in order)

| Script | Description | Runtime | Output |
|---|---|---|---|
| `01_fetch_data.py` | Download S&P 500 daily data + USGS earthquake catalogs | ~30s | `data/` CSVs |
| `02_extract_events.py` | Threshold detection, event catalog construction, episode filtering | ~5s | `data/` event CSVs, `results/event_extraction_summary.json` |
| `03_visualize_sequences.py` | Side-by-side earthquake/financial clustering plots | ~10s | `figures/` PNGs |
| `04_etas_earthquake.py` | Fit ETAS to 5 earthquake aftershock sequences + validation | ~3 min | `results/earthquake_etas_params.json` |
| `05_etas_financial.py` | Fit ETAS to financial crash sequences + validation | ~30s | `results/financial_etas_params.json` |
| `06_garch_financial.py` | Fit GARCH(1,1) to financial crash sequences + validation | ~30s | `results/financial_garch_params.json` |
| `07_forecast_comparison.py` | Head-to-head ETAS vs GARCH forecast comparison | ~5s | `results/forecast_comparison.json` |
| `08_parameter_comparison.py` | Cross-domain ETAS parameter analysis | ~5s | `results/parameter_comparison.json` |
| `09_generate_plots.py` | All publication figures | ~10s | `figures/` PNGs |
| `10_verify.py` | 77 automated cross-checks of all claims | ~1s | console |

## Quick start

```bash
# Full pipeline
python 01_fetch_data.py
python 02_extract_events.py
python 03_visualize_sequences.py
python 04_etas_earthquake.py
python 05_etas_financial.py
python 06_garch_financial.py
python 07_forecast_comparison.py
python 08_parameter_comparison.py
python 09_generate_plots.py
python 10_verify.py
```

## Key Results

1. **GARCH beats ETAS 2-1** on held-out log-likelihood across the three retained crash episodes (Black Monday, 2008 GFC, COVID). ETAS wins only for COVID 2020, and by a narrow margin (ΔLL = 0.22).

2. **ETAS fails to detect triggering structure in financial data.** With 12–15 events per crash episode, the optimizer finds zero branching (K ≈ 0, n ≈ 0) for all financial sequences. The model collapses to a constant-rate Poisson process — there aren't enough discrete events for point-process triggering to be identifiable.

3. **Earthquake ETAS fits are clean and consistent.** All five earthquake sequences show classic Omori decay with p ∈ [1.24, 1.52], subcritical branching ratios n ∈ [0.07, 0.17], and strong convergence. The model works as expected on its native data.

4. **The structural comparison reveals the analogy's limits.** Financial crash sequences produce ETAS parameters that are categorically outside the earthquake range on every dimension — decay exponent, branching ratio, productivity, and time offset. The analogy between aftershock and sell-off clustering is qualitatively suggestive but quantitatively unsupported at the daily-threshold level.

5. **Two of five crash episodes were dropped** for having fewer than 10 threshold-crossing events (Dot-com: 0 events; 2022 Rate Shock: 6 events). This was prespecified in the analysis plan as a hard rule.

6. **The failure mode is informative.** ETAS needs dense event sequences to fit triggering parameters. Earthquake aftershock sequences have hundreds to thousands of events; financial crash aftershock sequences at the -2σ threshold have 10–15. This event-density mismatch is the structural reason the seismological model fails — not because the clustering pattern doesn't exist, but because discretizing daily returns into binary events discards the continuous volatility information that GARCH retains.

## File Structure

```
core.py                    — Shared functions (ETAS likelihood, GARCH, data I/O, plotting)
01_fetch_data.py           — Download S&P 500 + USGS earthquake data
02_extract_events.py       — Threshold detection, event catalog construction
03_visualize_sequences.py  — Side-by-side earthquake/financial clustering plots
04_etas_earthquake.py      — Fit ETAS to 5 earthquake sequences
05_etas_financial.py       — Fit ETAS to 3 financial crash sequences
06_garch_financial.py      — Fit GARCH(1,1) to 3 financial crash sequences
07_forecast_comparison.py  — Rolling-window forecast horse race
08_parameter_comparison.py — Cross-domain parameter analysis
09_generate_plots.py       — All publication figures
10_verify.py               — 77 automated cross-checks of all claims
requirements.txt
LICENSE                    — MIT
```

## Mathematical Definitions

**ETAS conditional intensity:**

$$\lambda(t) = \mu + \sum_{i: t_i < t} K \cdot e^{\alpha(m_i - m_0)} / (t - t_i + c)^p$$

**Omori law (special case):** aftershock rate $\sim 1/(t+c)^p$, with $p \approx 1$.

**GARCH(1,1):**

$$\sigma^2_t = \omega + \alpha_1 \varepsilon^2_{t-1} + \beta_1 \sigma^2_{t-1}$$

**Binary log-likelihood (preregistered primary metric):**

$$\text{LL} = \sum_t \left[ Y_t \log p_t + (1 - Y_t) \log(1 - p_t) \right]$$

where $p_t$ is the model-predicted probability of an event on day $t$, and $Y_t \in \{0, 1\}$ is the actual event indicator.

## License

MIT
