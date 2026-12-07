import pytest

from logikit.econ import af, ap, fa, fp, npw, pa, payback_period, pf
from logikit.traffic import Greenshields


def test_factor_identities():
    i, n = 0.08, 10
    assert fp(i, n) * pf(i, n) == pytest.approx(1)
    assert fa(i, n) * af(i, n) == pytest.approx(1)
    assert pa(i, n) * ap(i, n) == pytest.approx(1)
    assert pa(i, n) == pytest.approx(fa(i, n) * pf(i, n))
    assert ap(i, n) == pytest.approx(af(i, n) + i)


def test_textbook_factor_values():
    # standard interest table values at 10%, N = 5
    assert fp(0.10, 5) == pytest.approx(1.6105, abs=1e-4)
    assert pa(0.10, 5) == pytest.approx(3.7908, abs=1e-4)
    assert ap(0.10, 5) == pytest.approx(0.26380, abs=1e-5)


def test_zero_interest_limits():
    assert fa(0, 7) == 7 and pa(0, 7) == 7


def test_perpetuity_limit():
    assert pa(0.05, 2000) == pytest.approx(1 / 0.05)


def test_npw_sign_flips_at_irr():
    flows = [-1000, 400, 400, 400]
    assert npw(0.05, flows) > 0
    assert npw(0.15, flows) < 0


def test_payback_interpolates_and_handles_never():
    assert payback_period([-1000, 400, 400, 400]) == pytest.approx(2.5)
    assert payback_period([-1000, 100, 100]) is None


def test_greenshields_capacity_point():
    g = Greenshields(u_f=100, k_j=120)
    assert g.capacity == pytest.approx(3000)
    assert g.flow(60) == pytest.approx(g.capacity)
    assert g.speed(60) == pytest.approx(50)


def test_greenshields_two_regimes_carry_same_flow():
    g = Greenshields(u_f=100, k_j=120)
    k1, k2 = g.densities_for_flow(2000)
    assert k1 < 60 < k2
    assert g.flow(k1) == pytest.approx(2000) and g.flow(k2) == pytest.approx(2000)


def test_greenshields_fit_recovers_parameters():
    true = Greenshields(u_f=90, k_j=150)
    ks = [10, 40, 70, 100, 130]
    fitted = Greenshields.fit([true.speed(k) for k in ks], ks)
    assert (fitted.u_f, fitted.k_j) == pytest.approx((90, 150))
