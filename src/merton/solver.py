"""Numerical solver for unobserved asset value (V) and asset volatility (sigma_V).

Milestone 3 (Option A): Uses scipy.optimize.root to solve the 2-equation
Merton (1974) system by calling pure functions from merton.math_core.
"""

from dataclasses import dataclass
import math

from scipy.optimize import root

from merton.math_core import (
    distance_to_default,
    equity_value,
    equity_volatility_times_value,
    probability_of_default,
)


@dataclass(frozen=True)
class MertonResult:
    """Structured, immutable output returned by solve_merton."""

    asset_value: float
    asset_volatility: float
    distance_to_default: float
    probability_of_default: float
    leverage: float  # D / V
    converged: bool
    iterations: int
    max_relative_residual: float


def solve_merton(
    E: float,
    sigma_E: float,
    D: float,
    r: float,
    T: float,
    mu: float | None = None,
) -> MertonResult:
    """Solve for unobserved (V, sigma_V) and compute DD and implied PD.

    Parameters
    ----------
    E : float
        Observable equity market value (> 0).
    sigma_E : float
        Observable annualized equity volatility (> 0, decimal).
    D : float
        Debt face value / default point (> 0).
    r : float
        Continuously compounded risk-free rate (decimal).
    T : float
        Time horizon in years (> 0).
    mu : float | None, optional
        Expected asset drift for DD calculation. Defaults to r (risk-neutral).
    """
    if E <= 0 or sigma_E <= 0 or D <= 0 or T <= 0:
        raise ValueError("E, sigma_E, D, and T must be strictly positive (> 0).")

    drift = r if mu is None else mu

    # Smart initial guess from accounting identity & de-levered vol approximation
    V0 = E + D * math.exp(-r * T)
    sigma_V0 = sigma_E * (E / V0)
    x0 = [math.log(V0), math.log(sigma_V0)]

    def residuals(x: list[float]) -> list[float]:
        # Solving in log-space keeps V > 0 and sigma_V > 0 on every trial step
        V = math.exp(x[0])
        sigma_V = math.exp(x[1])

        f1 = (equity_value(V, D, r, sigma_V, T) - E) / E
        f2 = (
            equity_volatility_times_value(V, D, r, sigma_V, T) - sigma_E * E
        ) / (sigma_E * E)
        return [f1, f2]

    sol = root(residuals, x0=x0, method="hybr")

    if not sol.success:
        raise RuntimeError(f"Merton solver failed to converge: {sol.message}")

    V = float(math.exp(sol.x[0]))
    sigma_V = float(math.exp(sol.x[1]))

    dd = float(distance_to_default(V, D, drift, sigma_V, T))
    pd = float(probability_of_default(dd))
    max_res = float(max(abs(val) for val in sol.fun))

    return MertonResult(
        asset_value=V,
        asset_volatility=sigma_V,
        distance_to_default=dd,
        probability_of_default=pd,
        leverage=D / V,
        converged=bool(sol.success),
        iterations=int(sol.nfev),
        max_relative_residual=max_res,
    )
