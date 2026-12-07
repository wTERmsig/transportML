"""Engineering economics: interest factors, NPW and payback.

Conventions: i is the rate per period and N the number of periods in the same unit; uniform
series payments A fall at the END of periods 1..N; cash out is negative, cash in positive.
"""

from __future__ import annotations

from collections.abc import Sequence


def fp(i: float, n: int) -> float:
    """(F/P, i, N): future value of 1 today."""
    return (1 + i) ** n


def pf(i: float, n: int) -> float:
    """(P/F, i, N): present value of 1 received at period N."""
    return (1 + i) ** -n


def fa(i: float, n: int) -> float:
    """(F/A, i, N)"""
    return n if i == 0 else ((1 + i) ** n - 1) / i


def af(i: float, n: int) -> float:
    """(A/F, i, N): sinking fund."""
    return 1 / fa(i, n)


def pa(i: float, n: int) -> float:
    """(P/A, i, N)"""
    return n if i == 0 else ((1 + i) ** n - 1) / (i * (1 + i) ** n)


def ap(i: float, n: int) -> float:
    """(A/P, i, N): capital recovery."""
    return 1 / pa(i, n)


def npw(rate: float, cash_flows: Sequence[float]) -> float:
    """Net present worth; cash_flows[0] is at time 0 (usually the negative investment)."""
    return sum(cf * pf(rate, t) for t, cf in enumerate(cash_flows))


def payback_period(cash_flows: Sequence[float]) -> float | None:
    """Conventional (undiscounted) payback in periods, interpolated within the period.

    Returns None if the investment is never recovered. Payback ranks liquidity, not value:
    use npw() to decide whether a project is worth doing.
    """
    cum = 0.0
    for t, cf in enumerate(cash_flows):
        prev = cum
        cum += cf
        if t > 0 and prev < 0 <= cum:
            return t - 1 + (-prev / cf)
    return None
