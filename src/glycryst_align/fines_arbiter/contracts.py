from __future__ import annotations

from typing import Any, NamedTuple


class CampaignVerdict(NamedTuple):
    campaign_lot: str
    kettle_codes: tuple[str, ...]
    kettle_count: int
    mean_fines_ratio: float
    mean_d50_err: float
    seeding_share: float
    weight_factor: float
    verdict: str
    burst_code: str

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "campaign_lot": self.campaign_lot,
            "kettle_codes": list(self.kettle_codes),
            "kettle_count": self.kettle_count,
            "mean_fines_ratio": self.mean_fines_ratio,
            "mean_d50_err": self.mean_d50_err,
            "seeding_share": self.seeding_share,
            "weight_factor": self.weight_factor,
            "verdict": self.verdict,
            "burst_code": self.burst_code,
        }


class FinesArbitrationReport(NamedTuple):
    policy_id: str
    verdicts: tuple[CampaignVerdict, ...]
    lot_weights: dict[str, float]
    quarantined_lots: tuple[str, ...]
    downweighted_lots: tuple[str, ...]
    seeding_protected_lots: tuple[str, ...]
    uniformity_safe: bool
    healthy_lot_share: float

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "verdicts": [v.to_json_obj() for v in self.verdicts],
            "lot_weights": dict(self.lot_weights),
            "quarantined_lots": list(self.quarantined_lots),
            "downweighted_lots": list(self.downweighted_lots),
            "seeding_protected_lots": list(self.seeding_protected_lots),
            "uniformity_safe": self.uniformity_safe,
            "healthy_lot_share": self.healthy_lot_share,
        }
