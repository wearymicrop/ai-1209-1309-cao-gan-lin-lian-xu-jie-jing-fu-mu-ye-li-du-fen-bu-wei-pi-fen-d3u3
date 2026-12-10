from __future__ import annotations

import unittest

from glycryst_align.batch_vault.contracts import CrystalPolicyRev
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.fines_arbiter.service import FinesArbiterService
from glycryst_align.mother_intake.contracts import KettleSnapshot, TimeBounds
from glycryst_align.mother_intake.service import MotherIntakeService
from glycryst_align.sieve_scale.service import SieveScaleService


class TestFinesArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = BatchVaultRepository(":memory:")
        self.pol = CrystalPolicyRev(
            "cryst-p1", 1, 1.24, 180.0, 2.45, (0.15, 40.0, 0.5),
            fines_limit_pct=0.28, d50_residual_limit=24.0,
        )
        self.vault.activate_policy(self.pol)
        self.intake = MotherIntakeService(self.vault)
        self.scaler = SieveScaleService(self.vault)
        self.arbiter = FinesArbiterService(self.vault)
        self.bounds = TimeBounds(1000, 4000)

    def tearDown(self) -> None:
        self.vault.dispose()

    def _uniform_snaps(self) -> list[KettleSnapshot]:
        return [
            KettleSnapshot(
                f"U-{i}", f"K0{i + 1}", 1200 + i * 10, 1.24, 180.0, 2.45,
                (0.11, 0.22, 0.40, 0.20, 0.07), 164.0, campaign_lot=f"camp-ok-{i % 2}"
            )
            for i in range(4)
        ]

    def test_uniform_campaigns_all_kept(self) -> None:
        pk = self.intake.admit_snapshots(self._uniform_snaps(), self.bounds)
        sc = self.scaler.scale_pack(pk)
        rep = self.arbiter.arbitrate_campaigns(sc.samples, self.pol.init_params, self.pol.init_intercept)
        self.assertEqual(rep.quarantined_lots, ())
        self.assertTrue(rep.uniformity_safe)
        self.assertTrue(all(w == 1.0 for w in rep.lot_weights.values()))

    def test_severe_fines_burst_quarantined_and_recorded(self) -> None:
        snaps = self._uniform_snaps() + [
            KettleSnapshot(
                "BURST-1", "K09", 1300, 1.38, 220.0, 2.10,
                (0.54, 0.22, 0.14, 0.07, 0.03), 85.0, campaign_lot="camp-burst"
            )
        ]
        pk = self.intake.admit_snapshots(snaps, self.bounds)
        sc = self.scaler.scale_pack(pk)
        rep = self.arbiter.arbitrate_campaigns(
            sc.samples, self.pol.init_params, self.pol.init_intercept, persist_records=True
        )
        self.assertIn("camp-burst", rep.quarantined_lots)
        self.assertEqual(rep.lot_weights["camp-burst"], 0.0)
        q = self.vault.read_quarantine()
        self.assertEqual(len(q), 1)
        self.assertEqual(q[0].burst_code, "FINES_NUCLEATION_BURST")

    def test_moderate_fines_drift_downweighted(self) -> None:
        snaps = self._uniform_snaps() + [
            KettleSnapshot(
                "DRIFT-1", "K08", 1310, 1.26, 185.0, 2.40,
                (0.35, 0.25, 0.24, 0.11, 0.05), 148.0, campaign_lot="camp-drift"
            )
        ]
        pk = self.intake.admit_snapshots(snaps, self.bounds)
        sc = self.scaler.scale_pack(pk)
        rep = self.arbiter.arbitrate_campaigns(sc.samples, self.pol.init_params, self.pol.init_intercept)
        self.assertIn("camp-drift", rep.downweighted_lots)
        self.assertGreater(rep.lot_weights["camp-drift"], 0.0)
        self.assertLess(rep.lot_weights["camp-drift"], 1.0)

    def test_seeding_stage_campaign_is_protected(self) -> None:
        snaps = self._uniform_snaps() + [
            KettleSnapshot(
                "SEED-1", "K07", 1320, 1.31, 192.0, 2.38,
                (0.36, 0.24, 0.24, 0.11, 0.05), 130.0, seeding_stage=True, campaign_lot="camp-seed"
            )
        ]
        pk = self.intake.admit_snapshots(snaps, self.bounds)
        sc = self.scaler.scale_pack(pk)
        rep = self.arbiter.arbitrate_campaigns(sc.samples, self.pol.init_params, self.pol.init_intercept)
        self.assertIn("camp-seed", rep.seeding_protected_lots)
        self.assertEqual(rep.lot_weights["camp-seed"], 1.0)
        self.assertNotIn("camp-seed", rep.quarantined_lots)

    def test_uniformity_safety_fails_when_majority_quarantined(self) -> None:
        snaps = [
            KettleSnapshot("B-1", "K1", 1200, 1.35, 210.0, 2.1, (0.55, 0.2, 0.15, 0.07, 0.03), 80.0, campaign_lot="camp-b1"),
            KettleSnapshot("B-2", "K2", 1201, 1.36, 215.0, 2.1, (0.58, 0.2, 0.12, 0.07, 0.03), 78.0, campaign_lot="camp-b2"),
            KettleSnapshot("OK-1", "K3", 1202, 1.24, 180.0, 2.45, (0.10, 0.22, 0.40, 0.21, 0.07), 165.0, campaign_lot="camp-ok"),
        ]
        pk = self.intake.admit_snapshots(snaps, self.bounds)
        sc = self.scaler.scale_pack(pk)
        rep = self.arbiter.arbitrate_campaigns(sc.samples, self.pol.init_params, self.pol.init_intercept)
        self.assertFalse(rep.uniformity_safe)
        self.assertEqual(len(rep.quarantined_lots), 2)

    def test_empty_samples_returns_clean_arbitration(self) -> None:
        rep = self.arbiter.arbitrate_campaigns((), self.pol.init_params, self.pol.init_intercept)
        self.assertTrue(rep.uniformity_safe)
        self.assertEqual(rep.verdicts, ())


if __name__ == "__main__":
    unittest.main()
