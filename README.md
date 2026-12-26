# Merton (1974) Structural Credit Model

A modular, tested Python package and Jupyter walkthrough implementing the **Merton (1974)** structural credit risk model to infer unobserved firm asset value (`V`), asset volatility (`σ_V`), distance-to-default (`DD`), and implied probability of default (`PD`).

- **Interactive web page:** https://jays92.github.io/merton-credit-model/
- **Walkthrough notebook:** [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb)

## Architecture

```text
merton-credit-model/
├── pyproject.toml
├── README.md
├── src/
│   └── merton/
│       ├── __init__.py
│       ├── math_core.py     # Pure Black-Scholes-Merton equations (no I/O, no loops)
│       ├── solver.py        # Log-space scipy.optimize.root solver + MertonResult dataclass
│       └── data.py          # KMV default point, 252-day log-vol, yfinance adapter
├── tests/
│   └── test_merton.py       # 21 pytest checks (identities, round-trip, invariance, guards)
└── notebooks/
    └── walkthrough.ipynb    # Live public-company comparison & sensitivity charts
```

## Core Equations

1. **Equity as a call option on firm assets `V`:**
   `E = V · N(d1) − D · e^(−rT) · N(d2)`
2. **Itô's lemma volatility link:**
   `σ_E · E = N(d1) · σ_V · V`
3. **Distance-to-default & implied PD:**
   `DD = [ ln(V / D) + (μ − ½σ_V²)T ] / (σ_V · √T)`, `PD = N(−DD)`

The solver operates in log-space (`x = [log(V), log(σ_V)]`) so trial asset values and volatilities stay strictly positive, with unit-invariant relative residuals.

## Modeling Conventions

- **Default point (`D`):** KMV convention (`Short-Term Debt + 0.5 × Long-Term Debt`).
- **Equity volatility (`σ_E`):** Annualized sample standard deviation (`ddof=1`) of daily log returns over ~252 trading days (`auto_adjust=True`).
- **Currency check:** `fetch_firm_inputs` verifies `marketCap` currency matches balance-sheet reporting currency before solving.
- **Drift (`μ`):** Defaults to `r` (risk-neutral PD); pass explicit `mu` for physical-measure PD estimates.

## Quick Start

```powershell
python -m pip install -e ".[dev,notebook]"
python -m pytest -v
```

Then open `notebooks/walkthrough.ipynb` to run the live comparison (`MSFT`, `AAPL`, `F`) and sensitivity visualizations.

## Limitations

- Single default barrier evaluated only at maturity `T` (interim covenant/coupon defaults are not modeled).
- Continuous lognormal asset dynamics exclude jump risk and fat tails.
- Consolidated balance-sheet debt collapses complex capital structures (including captive finance subsidiaries such as Ford Motor Credit) into a single default point.
- Historical volatility is backward-looking compared with option-implied volatility.
- Independent educational project using public market data only; not ratings or investment advice.
