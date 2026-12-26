"""Pure Black-Scholes-Merton mathematical functions.

Milestone 2: Implement each function below with clear input validation.
No network calls, no file I/O, and no solver loops belong in this module.
"""
import math
from scipy.stats import norm  # Hint: norm.cdf(x) and norm.pdf(x)

def _validate_inputs(V: float, D: float, sigma_V: float, T: float) -> None:
    if V <= 0 or D <= 0 or sigma_V <= 0 or T <= 0:
        raise ValueError("V, D, sigma_V, and T must be strictly positive (> 0).")

def compute_d1(V: float, D: float, r: float, sigma_V: float, T: float) -> float:
    """Return Black-Scholes-Merton d1.

    Parameters
    ----------
    V : float
        Firm asset value (> 0).
    D : float
        Debt face value / default point (> 0).
    r : float
        Continuously compounded risk-free rate (decimal, e.g. 0.05 for 5%).
    sigma_V : float
        Annualized asset volatility (decimal, > 0).
    T : float
        Time horizon / debt maturity in years (> 0).
    """
   
    _validate_inputs(V, D, sigma_V, T)
    d1 = (math.log(V / D) + (r + 0.5 * sigma_V**2) * T)/(sigma_V * math.sqrt(T))
    return d1


def compute_d2(d1: float, sigma_V: float, T: float) -> float:
    """Return Black-Scholes-Merton d2 given d1."""
    if sigma_V <= 0 or T <= 0:
        raise ValueError("sigma_V and T must be strictly positive (> 0).")
    return d1 - sigma_V * math.sqrt(T)


def equity_value(V: float, D: float, r: float, sigma_V: float, T: float) -> float:
    """Return theoretical equity value E as a call option on firm assets V."""
    d1 = compute_d1(V, D, r, sigma_V, T)
    d2 = compute_d2(d1, sigma_V, T)
    return V * norm.cdf(d1) - D * math.exp(-r * T) * norm.cdf(d2)


def equity_volatility_times_value(
    V: float, D: float, r: float, sigma_V: float, T: float
) -> float:
    """Return the RHS of Ito's lemma relation: N(d1) * sigma_V * V."""
    d1 = compute_d1(V, D, r, sigma_V, T)
    return norm.cdf(d1) * sigma_V * V

def distance_to_default(
    V: float, D: float, mu: float, sigma_V: float, T: float
) -> float:
    """Return Merton distance-to-default (DD) using drift rate mu."""
    _validate_inputs(V, D, sigma_V, T)
    dd = (math.log(V / D) + (mu - 0.5 * sigma_V**2) * T) / (sigma_V * math.sqrt(T))
    return dd


def probability_of_default(dd: float) -> float:
    """Return model-implied probability of default PD = N(-DD)."""
    return norm.cdf(-dd)
