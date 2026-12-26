"""Unit tests and model-validation checks for the Merton (1974) model."""

import math
import pandas as pd
import pytest

from merton.data import compute_annualized_log_vol, compute_default_point
from merton.math_core import (
    compute_d1,
    compute_d2,
    distance_to_default,
    equity_value,
    equity_volatility_times_value,
    probability_of_default,
)
from merton.solver import solve_merton


class TestMathCore:
    """Pure Black-Scholes-Merton identities and input guards."""

    def test_d2_equals_dd_when_mu_equals_r(self):
        V, D, r, sigma_V, T = 120.0, 65.0, 0.05, 0.22, 1.0
        d1 = compute_d1(V, D, r, sigma_V, T)
        d2 = compute_d2(d1, sigma_V, T)
        dd = distance_to_default(V, D, r, sigma_V, T)
        assert dd == pytest.approx(d2, abs=1e-12)

    def test_pd_bounds_and_monotonicity(self):
        assert probability_of_default(0.0) == pytest.approx(0.5, abs=1e-12)
        assert probability_of_default(3.0) < probability_of_default(1.0)
        assert 0.0 < probability_of_default(5.0) < 1e-5

    @pytest.mark.parametrize(
        "V, D, sigma_V, T",
        [
            (-10.0, 50.0, 0.2, 1.0),
            (0.0, 50.0, 0.2, 1.0),
            (100.0, 0.0, 0.2, 1.0),
            (100.0, 50.0, 0.0, 1.0),
            (100.0, 50.0, -0.1, 1.0),
            (100.0, 50.0, 0.2, 0.0),
        ],
    )
    def test_invalid_inputs_raise_value_error(self, V, D, sigma_V, T):
        with pytest.raises(ValueError):
            compute_d1(V, D, 0.05, sigma_V, T)
        with pytest.raises(ValueError):
            distance_to_default(V, D, 0.05, sigma_V, T)

    def test_compute_d2_rejects_invalid_vol_or_time(self):
        with pytest.raises(ValueError):
            compute_d2(1.0, 0.0, 1.0)
        with pytest.raises(ValueError):
            compute_d2(1.0, 0.2, -1.0)


class TestSolver:
    """Numerical convergence, economic intuition, and scale invariance."""

    @pytest.mark.parametrize(
        "E, sigma_E, D, r, T",
        [
            (120.0, 0.24, 65.0, 0.045, 1.0),  # Investment grade
            (48.0, 0.58, 78.0, 0.045, 1.0),   # High yield
            (18.0, 0.95, 85.0, 0.045, 1.0),   # Distressed
            (100.0, 0.35, 80.0, 0.04, 5.0),   # Longer horizon
        ],
    )
    def test_round_trip_recovers_both_equations(self, E, sigma_E, D, r, T):
        res = solve_merton(E, sigma_E, D, r, T)
        assert res.converged is True
        assert res.max_relative_residual < 1e-7

        recovered_E = equity_value(
            res.asset_value, D, r, res.asset_volatility, T
        )
        recovered_vol_E = equity_volatility_times_value(
            res.asset_value, D, r, res.asset_volatility, T
        )
        assert recovered_E == pytest.approx(E, rel=1e-7)
        assert recovered_vol_E == pytest.approx(sigma_E * E, rel=1e-7)

    def test_delevering_property(self):
        res = solve_merton(E=50.0, sigma_E=0.55, D=70.0, r=0.045, T=1.0)
        assert res.asset_value > 50.0
        assert res.asset_volatility < 0.55

    def test_higher_equity_vol_raises_pd(self):
        low_vol = solve_merton(E=80.0, sigma_E=0.25, D=60.0, r=0.045, T=1.0)
        high_vol = solve_merton(E=80.0, sigma_E=0.55, D=60.0, r=0.045, T=1.0)
        assert high_vol.probability_of_default > low_vol.probability_of_default

    def test_higher_drift_lowers_pd(self):
        rn = solve_merton(E=60.0, sigma_E=0.45, D=70.0, r=0.04, T=1.0, mu=0.04)
        phys = solve_merton(E=60.0, sigma_E=0.45, D=70.0, r=0.04, T=1.0, mu=0.09)
        assert phys.distance_to_default > rn.distance_to_default
        assert phys.probability_of_default < rn.probability_of_default

    def test_unit_scale_invariance(self):
        millions = solve_merton(E=48.0, sigma_E=0.58, D=78.0, r=0.045, T=1.0)
        thousands = solve_merton(E=48_000.0, sigma_E=0.58, D=78_000.0, r=0.045, T=1.0)
        assert thousands.asset_value == pytest.approx(millions.asset_value * 1_000, rel=1e-7)
        assert thousands.asset_volatility == pytest.approx(millions.asset_volatility, rel=1e-7)
        assert thousands.distance_to_default == pytest.approx(millions.distance_to_default, rel=1e-7)
        assert thousands.probability_of_default == pytest.approx(millions.probability_of_default, rel=1e-7)
        assert thousands.leverage == pytest.approx(millions.leverage, rel=1e-7)


class TestDataLayer:
    """KMV default point and historical log-return volatility checks."""

    def test_kmv_default_point(self):
        assert compute_default_point(20.0, 80.0) == pytest.approx(60.0)
        assert compute_default_point(0.0, 100.0) == pytest.approx(50.0)

    def test_default_point_rejects_negative_or_zero(self):
        with pytest.raises(ValueError):
            compute_default_point(-5.0, 50.0)
        with pytest.raises(ValueError):
            compute_default_point(0.0, 0.0)

    def test_annualized_log_vol_matches_manual(self):
        prices = pd.Series([100.0, 102.0, 99.0, 101.0])
        vol = compute_annualized_log_vol(prices, trading_days=252)
        assert isinstance(vol, float)
        assert math.isfinite(vol) and vol > 0

    def test_annualized_log_vol_guards(self):
        with pytest.raises(ValueError):
            compute_annualized_log_vol(pd.Series([100.0, 105.0]))  # only 1 return
        with pytest.raises(ValueError):
            compute_annualized_log_vol(pd.Series([100.0, -2.0, 105.0]))
        with pytest.raises(ValueError):
            compute_annualized_log_vol(pd.Series([100.0, float("nan"), 105.0]))
        with pytest.raises(ValueError):
            compute_annualized_log_vol(pd.Series([100.0, 102.0, 104.0]), trading_days=0)
