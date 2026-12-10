from __future__ import annotations

import math
import unittest

from glycryst_align.batch_vault.contracts import CrystalPolicyRev
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.mother_intake.contracts import KettleSnapshot, TimeBounds
from glycryst_align.mother_intake.service import MotherIntakeService


def _snap(sid: str, ts: int, **kw) -> KettleSnapshot:
    base = dict(
        snap_id=sid,
        kettle_code="K01",
        event_ts=ts,
        supersat_ratio=1.24,
        agitator_rpm=180.0,
        mother_ph=2.45,
        sieve_bins=(0.10, 0.22, 0.40, 0.21, 0.07),
        d50_micron=165.0,
        vacant_tank=False,
        seeding_stage=False,
        campaign_lot="camp-1",
    )
    base.update(kw)
    return KettleSnapshot(**base)


class TestMotherIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = BatchVaultRepository(":memory:")
        self.vault.activate_policy(CrystalPolicyRev("cryst-p1", 1, 1.24, 180.0, 2.45, (0.15, 40.0, 0.5)))
        self.intake = MotherIntakeService(self.vault)
        self.bounds = TimeBounds(3000, 4000)

    def tearDown(self) -> None:
        self.vault.dispose()

    def test_future_and_early_timestamps_isolated(self) -> None:
        items = [
            _snap("S-early", 2999),
            _snap("S-lo", 3000),
            _snap("S-hi", 4000),
            _snap("S-fut", 4001),
        ]
        pack = self.intake.admit_snapshots(items, self.bounds)
        self.assertEqual(pack.before_window_dropped, 1)
        self.assertEqual(pack.future_blocked, 1)
        self.assertEqual(pack.active_kettles, 2)
        self.assertEqual([r.snap_id for r in pack.rows], ["S-hi", "S-lo"])

    def test_vacant_rinse_and_empty_sieve_tanks_zero_masked(self) -> None:
        items = [
            _snap("S-ok", 3100),
            _snap("S-vac", 3101, vacant_tank=True, supersat_ratio=9.9),
            _snap("S-rinse", 3102, kettle_code="RINSE"),
            _snap("S-zerosieve", 3103, sieve_bins=(0.0, 0.0, 0.0, 0.0, 0.0)),
        ]
        pack = self.intake.admit_snapshots(items, self.bounds)
        self.assertEqual(pack.active_kettles, 1)
        self.assertEqual(pack.vacant_masked, 3)
        by_id = {r.snap_id: r for r in pack.rows}
        self.assertGreater(by_id["S-ok"].mass_weight_micro, 0)
        for sid in ("S-vac", "S-rinse", "S-zerosieve"):
            self.assertEqual(by_id[sid].mass_weight_micro, 0)
            self.assertEqual(by_id[sid].sieve_bins, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_corrupt_sentinel_and_negative_sieve_masked(self) -> None:
        items = [
            _snap("S-nan", 3200, supersat_ratio=math.nan),
            _snap("S-sent", 3201, mother_ph=-9999.0),
            _snap("S-negbin", 3202, sieve_bins=(-0.1, 0.3, 0.4, 0.3, 0.1)),
        ]
        pack = self.intake.admit_snapshots(items, self.bounds)
        self.assertEqual(pack.active_kettles, 0)
        self.assertEqual(pack.corrupt_masked, 3)

    def test_sieve_bins_are_normalized_to_unit_mass(self) -> None:
        item = _snap("S-raw", 3300, sieve_bins=(10.0, 20.0, 40.0, 20.0, 10.0))
        pack = self.intake.admit_snapshots([item], self.bounds)
        self.assertAlmostEqual(sum(pack.rows[0].sieve_bins), 1.0, places=12)
        self.assertAlmostEqual(pack.rows[0].sieve_bins[2], 0.4, places=12)

    def test_split_and_inject_vacant_padding(self) -> None:
        items = [_snap(f"S-{i}", 3400 + i) for i in range(5)]
        parts = self.intake.split_micro_batches(items, 2)
        self.assertEqual([len(p) for p in parts], [2, 2, 1])
        padded = self.intake.inject_vacant_padding(items, vacant_slots=4, anchor_ts=3500)
        pack = self.intake.admit_snapshots(padded, self.bounds)
        self.assertEqual(pack.active_kettles, 5)
        self.assertEqual(pack.vacant_masked, 4)

    def test_invalid_bounds_or_size_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.intake.admit_snapshots([], TimeBounds(4000, 3000))
        with self.assertRaises(ValueError):
            self.intake.split_micro_batches([], 0)


if __name__ == "__main__":
    unittest.main()
