from __future__ import annotations

from typing import Any, NamedTuple


class FiveModeCheck(NamedTuple):
    policy_id: str
    tested_modes: tuple[str, ...]
    max_param_err: float
    max_intercept_err: float
    max_sieve_bin_err: float
    max_var_err: float
    exact_match: bool
    ref_params: tuple[float, float, float]
    ref_intercept: float

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "tested_modes": list(self.tested_modes),
            "max_param_err": self.max_param_err,
            "max_intercept_err": self.max_intercept_err,
            "max_sieve_bin_err": self.max_sieve_bin_err,
            "max_var_err": self.max_var_err,
            "exact_match": self.exact_match,
            "ref_params": list(self.ref_params),
            "ref_intercept": self.ref_intercept,
        }


class CrystalVerifyReport(NamedTuple):
    policy_id: str
    active_kettles: int
    pre_mse: float
    post_mse: float
    d50_mean: float
    fines_fraction: float
    normalized_sieve_bins: tuple[float, float, float, float, float]
    quarantined_lots: tuple[str, ...]
    uniformity_safe: bool
    five_mode_ok: bool
    max_gap: float

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "active_kettles": self.active_kettles,
            "pre_mse": self.pre_mse,
            "post_mse": self.post_mse,
            "d50_mean": self.d50_mean,
            "fines_fraction": self.fines_fraction,
            "normalized_sieve_bins": list(self.normalized_sieve_bins),
            "quarantined_lots": list(self.quarantined_lots),
            "uniformity_safe": self.uniformity_safe,
            "five_mode_ok": self.five_mode_ok,
            "max_gap": self.max_gap,
        }


class BenchSnapshot(NamedTuple):
    total_snapshots: int
    batch_count: int
    wall_ms: float
    snapshots_per_sec: float
    p95_ms: float
    peak_kb: float

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "total_snapshots": self.total_snapshots,
            "batch_count": self.batch_count,
            "wall_ms": self.wall_ms,
            "snapshots_per_sec": self.snapshots_per_sec,
            "p95_ms": self.p95_ms,
            "peak_kb": self.peak_kb,
        }


class FaultCheckReport(NamedTuple):
    five_mode_ok: bool
    max_mode_err: float
    offset_var_err: float
    extreme_clip_finite: bool
    idempotency_ok: bool
    cas_lock_ok: bool
    rollback_ok: bool
    passed: bool

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "five_mode_ok": self.five_mode_ok,
            "max_mode_err": self.max_mode_err,
            "offset_var_err": self.offset_var_err,
            "extreme_clip_finite": self.extreme_clip_finite,
            "idempotency_ok": self.idempotency_ok,
            "cas_lock_ok": self.cas_lock_ok,
            "rollback_ok": self.rollback_ok,
            "passed": self.passed,
        }
