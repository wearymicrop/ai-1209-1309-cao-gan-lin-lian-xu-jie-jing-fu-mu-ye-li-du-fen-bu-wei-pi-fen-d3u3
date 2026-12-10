from __future__ import annotations

from fractions import Fraction
from typing import Any, NamedTuple


class RationalKettleSample(NamedTuple):
    snap_id: str
    kettle_code: str
    campaign_lot: str
    policy_id: str
    scaled_feats: tuple[Fraction, Fraction, Fraction]
    float_feats: tuple[float, float, float]
    sieve_rationals: tuple[Fraction, Fraction, Fraction, Fraction, Fraction]
    d50_rational: Fraction
    weight_rational: Fraction
    seeding_stage: bool
    guarded_flag: bool

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "snap_id": self.snap_id,
            "kettle_code": self.kettle_code,
            "campaign_lot": self.campaign_lot,
            "policy_id": self.policy_id,
            "float_feats": list(self.float_feats),
            "sieve_bins": [float(b) for b in self.sieve_rationals],
            "d50_micron": float(self.d50_rational),
            "weight": float(self.weight_rational),
            "seeding_stage": self.seeding_stage,
            "guarded_flag": self.guarded_flag,
        }


class SieveScaleBatch(NamedTuple):
    policy_id: str
    samples: tuple[RationalKettleSample, ...]
    active_total: int
    masked_total: int
    zero_spread_channels: tuple[int, ...]
    extreme_scaled_total: int
    active_widths: tuple[float, float, float]

    def active_only(self) -> tuple[RationalKettleSample, ...]:
        return tuple(s for s in self.samples if s.weight_rational > 0)

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "active_total": self.active_total,
            "masked_total": self.masked_total,
            "zero_spread_channels": list(self.zero_spread_channels),
            "extreme_scaled_total": self.extreme_scaled_total,
            "active_widths": list(self.active_widths),
        }
