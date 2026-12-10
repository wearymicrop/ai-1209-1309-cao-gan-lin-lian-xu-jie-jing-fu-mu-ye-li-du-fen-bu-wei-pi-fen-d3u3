from __future__ import annotations

import math
from typing import Iterable, Sequence

from glycryst_align.batch_vault.contracts import CrystalPolicyRev
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.mother_intake.contracts import (
    AdmittedKettleRow,
    IntakeBatchPack,
    KettleSnapshot,
    TimeBounds,
)

VACANT_KETTLE_CODES = frozenset({"RINSE", "VACANT", "CLEAN", "PAD", ""})
MISSING_SENTINELS = (-999.0, -9999.0, 999999.0)
ZERO_BINS = (0.0, 0.0, 0.0, 0.0, 0.0)


class MotherIntakeService:
    """Splits multi-kettle mother-liquor micro-batches with vacant-tank masking and time-ceil guards."""

    def __init__(self, vault: BatchVaultRepository) -> None:
        self._vault = vault

    def admit_snapshots(
        self,
        snapshots: Sequence[KettleSnapshot],
        bounds: TimeBounds,
        policy_id: str | None = None,
    ) -> IntakeBatchPack:
        bounds.check_valid()
        pol = self._vault.load_policy(policy_id) if policy_id is not None else self._vault.current_policy()

        admitted: list[AdmittedKettleRow] = []
        active_n = 0
        vacant_n = 0
        future_n = 0
        early_n = 0
        corrupt_n = 0
        lots: set[str] = set()

        for snap in snapshots:
            if snap.event_ts > bounds.window_ceil_ts or (
                not bounds.include_ceil and snap.event_ts == bounds.window_ceil_ts
            ):
                future_n += 1
                continue
            if snap.event_ts < bounds.window_floor_ts:
                early_n += 1
                continue

            verdict, tag = self._screen_snapshot(snap)
            if verdict == "VACANT":
                vacant_n += 1
                admitted.append(self._masked_row(snap, pol, tag))
                continue
            if verdict == "CORRUPT":
                corrupt_n += 1
                admitted.append(self._masked_row(snap, pol, tag))
                continue

            bin_sum = math.fsum(snap.sieve_bins)
            norm_bins = tuple(v / bin_sum for v in snap.sieve_bins)
            weight_micro = self._rpm_mass_weight_micro(snap.agitator_rpm)
            active_n += 1
            lots.add(snap.campaign_lot)
            admitted.append(
                AdmittedKettleRow(
                    snap_id=snap.snap_id,
                    kettle_code=snap.kettle_code,
                    campaign_lot=snap.campaign_lot,
                    policy_id=pol.policy_id,
                    event_ts=snap.event_ts,
                    supersat_ratio=snap.supersat_ratio,
                    agitator_rpm=snap.agitator_rpm,
                    mother_ph=snap.mother_ph,
                    sieve_bins=(norm_bins[0], norm_bins[1], norm_bins[2], norm_bins[3], norm_bins[4]),
                    d50_micron=snap.d50_micron,
                    mass_weight_micro=weight_micro,
                    seeding_stage=snap.seeding_stage,
                    status_tag="ADMITTED",
                )
            )

        sorted_rows = tuple(sorted(admitted, key=lambda r: (r.snap_id, r.event_ts)))
        return IntakeBatchPack(
            policy_id=pol.policy_id,
            bounds=bounds,
            rows=sorted_rows,
            active_kettles=active_n,
            vacant_masked=vacant_n,
            future_blocked=future_n,
            before_window_dropped=early_n,
            corrupt_masked=corrupt_n,
            campaign_lots=tuple(sorted(lots)),
        )

    def split_micro_batches(
        self,
        snapshots: Sequence[KettleSnapshot],
        size: int,
    ) -> list[tuple[KettleSnapshot, ...]]:
        if size <= 0:
            raise ValueError("micro-batch size must be positive")
        return [tuple(snapshots[i : i + size]) for i in range(0, len(snapshots), size)]

    def inject_vacant_padding(
        self,
        snapshots: Sequence[KettleSnapshot],
        vacant_slots: int,
        anchor_ts: int,
    ) -> tuple[KettleSnapshot, ...]:
        if vacant_slots < 0:
            raise ValueError("vacant_slots must be >= 0")
        pads = tuple(
            KettleSnapshot(
                snap_id=f"__VACANT_TANK_{i:04d}__",
                kettle_code="RINSE",
                event_ts=anchor_ts,
                supersat_ratio=999999.0,
                agitator_rpm=-999.0,
                mother_ph=-9999.0,
                sieve_bins=(1.0, 0.0, 0.0, 0.0, 0.0),
                d50_micron=999.0,
                vacant_tank=True,
                seeding_stage=False,
                campaign_lot="camp-vacant-pad",
            )
            for i in range(vacant_slots)
        )
        return tuple(snapshots) + pads

    @staticmethod
    def parse_snapshots(records: Iterable[dict]) -> tuple[KettleSnapshot, ...]:
        return tuple(KettleSnapshot.from_mapping(rec) for rec in records)

    @staticmethod
    def _screen_snapshot(snap: KettleSnapshot) -> tuple[str, str]:
        if snap.vacant_tank or snap.kettle_code.strip().upper() in VACANT_KETTLE_CODES:
            return "VACANT", "VACANT_TANK_MASKED"
        scalars = (snap.supersat_ratio, snap.agitator_rpm, snap.mother_ph, snap.d50_micron)
        for v in scalars:
            if not math.isfinite(v):
                return "CORRUPT", "NON_FINITE_SCALAR"
            if v in MISSING_SENTINELS:
                return "CORRUPT", "SENTINEL_SCALAR"
        for b in snap.sieve_bins:
            if not math.isfinite(b) or b < 0.0:
                return "CORRUPT", "INVALID_SIEVE_BIN"
        if math.fsum(snap.sieve_bins) <= 0.0:
            return "VACANT", "EMPTY_SIEVE_HISTOGRAM"
        return "ADMITTED", "ADMITTED"

    @staticmethod
    def _rpm_mass_weight_micro(agitator_rpm: float) -> int:
        if agitator_rpm <= 0.0:
            return 1_000_000
        ratio = min(max(agitator_rpm / 180.0, 0.5), 2.0)
        return int(round(ratio * 1_000_000))

    @staticmethod
    def _masked_row(snap: KettleSnapshot, pol: CrystalPolicyRev, tag: str) -> AdmittedKettleRow:
        return AdmittedKettleRow(
            snap_id=snap.snap_id,
            kettle_code=snap.kettle_code,
            campaign_lot=snap.campaign_lot,
            policy_id=pol.policy_id,
            event_ts=snap.event_ts,
            supersat_ratio=0.0,
            agitator_rpm=0.0,
            mother_ph=0.0,
            sieve_bins=ZERO_BINS,
            d50_micron=0.0,
            mass_weight_micro=0,
            seeding_stage=False,
            status_tag=tag,
        )
