from __future__ import annotations

from typing import Any, NamedTuple

SIEVE_BAND_LABELS = ("<50um", "50-100um", "100-200um", "200-400um", ">400um")


class TimeBounds(NamedTuple):
    window_floor_ts: int
    window_ceil_ts: int
    include_ceil: bool = True

    def check_valid(self) -> None:
        if self.window_ceil_ts < self.window_floor_ts:
            raise ValueError("window_ceil_ts must be >= window_floor_ts")


class KettleSnapshot(NamedTuple):
    snap_id: str
    kettle_code: str
    event_ts: int
    supersat_ratio: float
    agitator_rpm: float
    mother_ph: float
    sieve_bins: tuple[float, float, float, float, float]
    d50_micron: float
    vacant_tank: bool = False
    seeding_stage: bool = False
    campaign_lot: str = "camp-default"

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> KettleSnapshot:
        bins_raw = [float(x) for x in raw["sieve_bins"]]
        if len(bins_raw) != 5:
            raise ValueError("sieve_bins must contain exactly 5 micron classes")
        return cls(
            snap_id=str(raw["snap_id"]),
            kettle_code=str(raw["kettle_code"]),
            event_ts=int(raw["event_ts"]),
            supersat_ratio=float(raw["supersat_ratio"]),
            agitator_rpm=float(raw["agitator_rpm"]),
            mother_ph=float(raw["mother_ph"]),
            sieve_bins=(bins_raw[0], bins_raw[1], bins_raw[2], bins_raw[3], bins_raw[4]),
            d50_micron=float(raw["d50_micron"]),
            vacant_tank=bool(raw.get("vacant_tank", False)),
            seeding_stage=bool(raw.get("seeding_stage", False)),
            campaign_lot=str(raw.get("campaign_lot", "camp-default")),
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "snap_id": self.snap_id,
            "kettle_code": self.kettle_code,
            "event_ts": self.event_ts,
            "supersat_ratio": self.supersat_ratio,
            "agitator_rpm": self.agitator_rpm,
            "mother_ph": self.mother_ph,
            "sieve_bins": list(self.sieve_bins),
            "d50_micron": self.d50_micron,
            "vacant_tank": self.vacant_tank,
            "seeding_stage": self.seeding_stage,
            "campaign_lot": self.campaign_lot,
        }


class AdmittedKettleRow(NamedTuple):
    snap_id: str
    kettle_code: str
    campaign_lot: str
    policy_id: str
    event_ts: int
    supersat_ratio: float
    agitator_rpm: float
    mother_ph: float
    sieve_bins: tuple[float, float, float, float, float]
    d50_micron: float
    mass_weight_micro: int
    seeding_stage: bool
    status_tag: str


class IntakeBatchPack(NamedTuple):
    policy_id: str
    bounds: TimeBounds
    rows: tuple[AdmittedKettleRow, ...]
    active_kettles: int
    vacant_masked: int
    future_blocked: int
    before_window_dropped: int
    corrupt_masked: int
    campaign_lots: tuple[str, ...]
