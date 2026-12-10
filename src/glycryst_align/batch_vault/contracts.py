from __future__ import annotations

from typing import Any, NamedTuple


class VaultLockConflict(RuntimeError):
    """Raised when optimistic revision check or dedup digest check fails in batch_vault."""


class CrystalPolicyRev(NamedTuple):
    policy_id: str
    revision_no: int
    supersat_center: float
    rpm_center: float
    ph_center: float
    scale_widths: tuple[float, float, float]
    zero_spread_floor: float = 1e-12
    step_size: float = 0.04
    grad_cap: float = 18.0
    fines_limit_pct: float = 0.28
    d50_residual_limit: float = 24.0
    init_params: tuple[float, float, float] = (-12.0, -8.5, 6.0)
    init_intercept: float = 165.0

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "revision_no": self.revision_no,
            "supersat_center": self.supersat_center,
            "rpm_center": self.rpm_center,
            "ph_center": self.ph_center,
            "scale_widths": list(self.scale_widths),
            "zero_spread_floor": self.zero_spread_floor,
            "step_size": self.step_size,
            "grad_cap": self.grad_cap,
            "fines_limit_pct": self.fines_limit_pct,
            "d50_residual_limit": self.d50_residual_limit,
            "init_params": list(self.init_params),
            "init_intercept": self.init_intercept,
        }

    @classmethod
    def from_json_obj(cls, raw: dict[str, Any]) -> CrystalPolicyRev:
        widths = tuple(float(v) for v in raw["scale_widths"])
        params = tuple(float(v) for v in raw.get("init_params", (-12.0, -8.5, 6.0)))
        if len(widths) != 3 or len(params) != 3:
            raise ValueError("scale_widths and init_params must each have 3 floats")
        return cls(
            policy_id=str(raw["policy_id"]),
            revision_no=int(raw["revision_no"]),
            supersat_center=float(raw["supersat_center"]),
            rpm_center=float(raw["rpm_center"]),
            ph_center=float(raw["ph_center"]),
            scale_widths=(widths[0], widths[1], widths[2]),
            zero_spread_floor=float(raw.get("zero_spread_floor", 1e-12)),
            step_size=float(raw.get("step_size", 0.04)),
            grad_cap=float(raw.get("grad_cap", 18.0)),
            fines_limit_pct=float(raw.get("fines_limit_pct", 0.28)),
            d50_residual_limit=float(raw.get("d50_residual_limit", 24.0)),
            init_params=(params[0], params[1], params[2]),
            init_intercept=float(raw.get("init_intercept", 165.0)),
        )


class VaultCheckpoint(NamedTuple):
    ckpt_key: str
    row_seq: int
    policy_id: str
    dedup_key: str
    campaign_lots: tuple[str, ...]
    params: tuple[float, float, float]
    intercept: float
    seen_kettles: int
    lifecycle: str
    prev_ckpt_key: str | None
    stamped_ts: int

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "ckpt_key": self.ckpt_key,
            "row_seq": self.row_seq,
            "policy_id": self.policy_id,
            "dedup_key": self.dedup_key,
            "campaign_lots": list(self.campaign_lots),
            "params": list(self.params),
            "intercept": self.intercept,
            "seen_kettles": self.seen_kettles,
            "lifecycle": self.lifecycle,
            "prev_ckpt_key": self.prev_ckpt_key,
            "stamped_ts": self.stamped_ts,
        }


class DedupEntry(NamedTuple):
    dedup_key: str
    digest_hex: str
    ckpt_key: str
    stored_reply: dict[str, Any]


class QuarantinedKettle(NamedTuple):
    q_id: int
    campaign_lot: str
    kettle_codes: str
    policy_id: str
    burst_code: str
    fines_ratio: float
    verdict: str
    logged_ts: int

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "q_id": self.q_id,
            "campaign_lot": self.campaign_lot,
            "kettle_codes": self.kettle_codes,
            "policy_id": self.policy_id,
            "burst_code": self.burst_code,
            "fines_ratio": self.fines_ratio,
            "verdict": self.verdict,
            "logged_ts": self.logged_ts,
        }


class RetractOutcome(NamedTuple):
    campaign_lot: str
    retracted_keys: tuple[str, ...]
    restored_ckpt: VaultCheckpoint
    note: str


class TraceRow(NamedTuple):
    trace_id: int
    category: str
    target_key: str
    policy_id: str
    info: dict[str, Any]
    when_ts: int
