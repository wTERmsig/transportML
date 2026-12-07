"""Steady-state queueing models (Kendall notation A/B/N).

Units: pass lambda and mu in the same time unit (e.g. veh/min); waiting times come back in
the inverse of that unit. Notation follows the course: rho = lambda / mu, Q = mean queue length
(excluding the one in service), w = mean wait in queue, t = mean time in system = w + 1/mu.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class QueueMetrics:
    rho: float  # traffic intensity lambda/mu
    Q: float  # mean number waiting in queue
    w: float  # mean waiting time in queue
    t: float  # mean time in system


def _check(lam: float, mu: float) -> float:
    if lam <= 0 or mu <= 0:
        raise ValueError("arrival and service rates must be positive")
    return lam / mu


def poisson_pmf(n: int, lam: float, t: float = 1.0) -> float:
    """P(exactly n arrivals in an interval t) for arrival rate lam."""
    m = lam * t
    return m**n * math.exp(-m) / math.factorial(n)


def md1(lam: float, mu: float) -> QueueMetrics:
    """Poisson arrivals, constant service, one server."""
    rho = _check(lam, mu)
    if rho >= 1:
        raise ValueError(f"unstable: rho={rho:.3f} >= 1, the queue grows without bound")
    Q = rho**2 / (2 * (1 - rho))
    w = rho / (2 * mu * (1 - rho))
    return QueueMetrics(rho, Q, w, w + 1 / mu)


def mm1(lam: float, mu: float) -> QueueMetrics:
    """Poisson arrivals, exponential service, one server."""
    rho = _check(lam, mu)
    if rho >= 1:
        raise ValueError(f"unstable: rho={rho:.3f} >= 1, the queue grows without bound")
    Q = rho**2 / (1 - rho)
    w = lam / (mu * (mu - lam))
    return QueueMetrics(rho, Q, w, 1 / (mu - lam))


def mmn_p0(lam: float, mu: float, n_servers: int) -> float:
    rho = _check(lam, mu)
    N = n_servers
    head = sum(rho**k / math.factorial(k) for k in range(N))
    tail = rho**N / (math.factorial(N) * (1 - rho / N))
    return 1 / (head + tail)


def mmn(lam: float, mu: float, n_servers: int) -> QueueMetrics:
    """Poisson arrivals, exponential service, N identical servers fed by one queue."""
    rho = _check(lam, mu)
    N = n_servers
    if N < 1:
        raise ValueError("need at least one server")
    if rho / N >= 1:
        raise ValueError(f"unstable: rho/N={rho / N:.3f} >= 1, add servers (need N > {rho:.2f})")
    p0 = mmn_p0(lam, mu, N)
    Q = p0 * rho ** (N + 1) / (math.factorial(N) * N * (1 - rho / N) ** 2)
    t = (rho + Q) / lam
    return QueueMetrics(rho, Q, t - 1 / mu, t)


def min_servers(lam: float, mu: float, max_wait: float) -> int:
    """Smallest N whose M/M/N mean queue wait is at or below max_wait."""
    N = math.floor(_check(lam, mu)) + 1
    while mmn(lam, mu, N).w > max_wait:
        N += 1
    return N
