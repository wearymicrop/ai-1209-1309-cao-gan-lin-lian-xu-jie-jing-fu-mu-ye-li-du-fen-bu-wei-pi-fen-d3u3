from __future__ import annotations

from fractions import Fraction
from typing import Any, NamedTuple


class RationalMoment(NamedTuple):
    """Exact commutative and associative Fraction moment accumulator."""

    w_sum: Fraction
    anchor: Fraction
    s1: Fraction
    s2: Fraction


class KettleFoldCarry(NamedTuple):
    policy_id: str
    campaign_lots: tuple[str, ...]
    active_kettles: int
    total_weight: Fraction
    sieve_mass_sums: tuple[Fraction, Fraction, Fraction, Fraction, Fraction]
    feat_moments: tuple[RationalMoment, RationalMoment, RationalMoment]
    d50_moment: RationalMoment
    grad_num_vec: tuple[Fraction, Fraction, Fraction]
    intercept_grad_num: Fraction
    sq_residual_num: Fraction

    def empty(self) -> bool:
        return self.active_kettles == 0 or self.total_weight <= 0


class FoldedPsdMetrics(NamedTuple):
    policy_id: str
    campaign_lots: tuple[str, ...]
    active_kettles: int
    total_weight: float
    normalized_sieve_bins: tuple[float, float, float, float, float]
    fines_fraction: float
    feat_means: tuple[float, float, float]
    feat_vars: tuple[float, float, float]
    d50_mean: float
    d50_var: float
    grad_params: tuple[float, float, float]
    grad_intercept: float
    weighted_mse: float
    carry: KettleFoldCarry

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "campaign_lots": list(self.campaign_lots),
            "active_kettles": self.active_kettles,
            "total_weight": self.total_weight,
            "normalized_sieve_bins": list(self.normalized_sieve_bins),
            "fines_fraction": self.fines_fraction,
            "feat_means": list(self.feat_means),
            "feat_vars": list(self.feat_vars),
            "d50_mean": self.d50_mean,
            "d50_var": self.d50_var,
            "grad_params": list(self.grad_params),
            "grad_intercept": self.grad_intercept,
            "weighted_mse": self.weighted_mse,
        }
