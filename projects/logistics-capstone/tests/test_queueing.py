"""Oracles are the worked examples from the 2101-337 queueing lecture (L04)."""

import pytest

from logikit.queueing import md1, min_servers, mm1, mmn, mmn_p0, poisson_pmf


def test_poisson_pedestrians_in_15_seconds():
    # 450 ped/h, t = 15 s -> lambda*t = 1.875
    lam = 450 / 3600
    probs = [poisson_pmf(n, lam, 15) for n in range(4)]
    assert probs == pytest.approx([0.153, 0.288, 0.270, 0.169], abs=1e-3)


def test_poisson_probabilities_sum_to_one():
    assert sum(poisson_pmf(n, 2.0) for n in range(50)) == pytest.approx(1.0)


def test_toll_booth_md1_vs_mm1():
    # 180 veh/h arriving, 15 s average service -> lambda = 3, mu = 4 veh/min
    d = md1(3, 4)
    assert (d.rho, d.Q, d.w, d.t) == pytest.approx((0.75, 1.125, 0.375, 0.625))
    m = mm1(3, 4)
    assert (m.Q, m.w, m.t) == pytest.approx((2.25, 0.75, 1.0))
    assert m.Q == pytest.approx(2 * d.Q)  # random service doubles the queue


def test_ev_charging_station_four_chargers():
    # 6 EV/h, 30 min charge -> mu = 2/h per charger, rho = 3
    assert mmn_p0(6, 2, 4) == pytest.approx(0.0377, abs=1e-4)
    m = mmn(6, 2, 4)
    assert m.Q == pytest.approx(1.53, abs=0.01)
    assert m.t * 60 == pytest.approx(45.3, abs=0.1)
    assert m.w * 60 == pytest.approx(15.3, abs=0.1)


def test_mmn_with_one_server_matches_mm1():
    a, b = mmn(3, 4, 1), mm1(3, 4)
    assert (a.Q, a.w, a.t) == pytest.approx((b.Q, b.w, b.t))


@pytest.mark.parametrize("fn, args", [(md1, (4, 4)), (mm1, (5, 4)), (mmn, (6, 2, 3))])
def test_unstable_systems_raise(fn, args):
    with pytest.raises(ValueError, match="unstable"):
        fn(*args)


def test_min_servers_meets_wait_target():
    n = min_servers(6, 2, max_wait=0.1)  # wait <= 6 min
    assert mmn(6, 2, n).w <= 0.1
    assert n == 4 or mmn(6, 2, n - 1).w > 0.1
