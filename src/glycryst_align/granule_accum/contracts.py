from __future__ import annotations

from typing import Any, NamedTuple

from glycryst_align.kettle_fold.contracts import KettleFoldCarry


class PolicyEpochError(ValueError):
    """Raised when accumulated carries and crystallization policy revisions disagree."""


class PublishDecision(NamedTuple):
    """Publish-gate verdict for one sealed batch.

    `gate_open` is True only when a CALIBRATING gate actually consumed this batch;
    commit_publish_gate persists a verdict only in that case, so the common
    no-gate path stays O(1) and write-free.
    """

    policy_id: str
    state: str
    published: bool
    gate_open: bool
    seen_batches: int
    min_batches: int
    last_dev_um: float
    limit_um: float
    reason: str

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "state": self.state,
            "published": self.published,
            "seen_batches": self.seen_batches,
            "min_batches": self.min_batches,
            "last_dev_um": self.last_dev_um,
            "limit_um": self.limit_um,
            "reason": self.reason,
        }


class GranuleLedgerState(NamedTuple):
    policy_id: str
    revision_no: int
    base_params: tuple[float, float, float]
    base_intercept: float
    folded_batches: int
    carry: KettleFoldCarry | None

    def kettle_count(self) -> int:
        return 0 if self.carry is None else self.carry.active_kettles

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "revision_no": self.revision_no,
            "folded_batches": self.folded_batches,
            "kettle_count": self.kettle_count(),
        }


class GranuleUpdateSummary(NamedTuple):
    policy_id: str
    revision_no: int
    old_params: tuple[float, float, float]
    old_intercept: float
    new_params: tuple[float, float, float]
    new_intercept: float
    raw_norm: float
    clipped_norm: float
    did_clip: bool
    active_kettles: int
    total_weight: float
    weighted_mse: float
    campaign_lots: tuple[str, ...]

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "revision_no": self.revision_no,
            "old_params": list(self.old_params),
            "old_intercept": self.old_intercept,
            "new_params": list(self.new_params),
            "new_intercept": self.new_intercept,
            "raw_norm": self.raw_norm,
            "clipped_norm": self.clipped_norm,
            "did_clip": self.did_clip,
            "active_kettles": self.active_kettles,
            "total_weight": self.total_weight,
            "weighted_mse": self.weighted_mse,
            "campaign_lots": list(self.campaign_lots),
        }
