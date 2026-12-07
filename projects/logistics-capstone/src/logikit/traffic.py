"""Macroscopic traffic flow: q = u * k and the Greenshields linear speed-density model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Greenshields:
    u_f: float  # free-flow speed, e.g. km/h
    k_j: float  # jam density, e.g. veh/km

    def speed(self, k: float) -> float:
        if not 0 <= k <= self.k_j:
            raise ValueError(f"density must be in [0, {self.k_j}]")
        return self.u_f * (1 - k / self.k_j)

    def flow(self, k: float) -> float:
        return self.speed(k) * k

    @property
    def capacity(self) -> float:
        """q_m = u_f * k_j / 4, reached at k_m = k_j / 2 and u_m = u_f / 2."""
        return self.u_f * self.k_j / 4

    def densities_for_flow(self, q: float) -> tuple[float, float]:
        """The (uncongested, congested) densities that both carry flow q."""
        if not 0 <= q <= self.capacity:
            raise ValueError(f"flow must be in [0, capacity={self.capacity:g}]")
        disc = (1 - 4 * q / (self.u_f * self.k_j)) ** 0.5
        return self.k_j / 2 * (1 - disc), self.k_j / 2 * (1 + disc)

    @classmethod
    def fit(cls, speeds: list[float], densities: list[float]) -> Greenshields:
        """Least-squares line u = a + b*k  ->  u_f = a, k_j = -a/b."""
        n = len(speeds)
        if n < 2:
            raise ValueError("need at least two observations")
        mk, mu = sum(densities) / n, sum(speeds) / n
        sxx = sum((k - mk) ** 2 for k in densities)
        sxy = sum((k - mk) * (u - mu) for k, u in zip(densities, speeds))
        b = sxy / sxx
        a = mu - b * mk
        if b >= 0:
            raise ValueError("speed must fall with density for a Greenshields fit")
        return cls(u_f=a, k_j=-a / b)
