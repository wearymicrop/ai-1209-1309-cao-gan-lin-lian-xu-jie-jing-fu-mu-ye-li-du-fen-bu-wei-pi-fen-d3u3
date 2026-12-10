from __future__ import annotations

import math
import unittest

from glycryst_align.batch_vault.contracts import CrystalPolicyRev
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.granule_accum.contracts import PolicyEpochError
from glycryst_align.granule_accum.service import GranuleAccumService
from glycryst_align.kettle_fold.service import KettleFoldService
from glycryst_align.mother_intake.contracts import KettleSnapshot, TimeBounds
from glycryst_align.mother_intake.service import MotherIntakeService
from glycryst_align.sieve_scale.service import SieveScaleService


class TestGranuleAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = BatchVaultRepository(":memory:")
        self.pol1 = CrystalPolicyRev("cryst-p1", 1, 1.24, 180.0, 2.45, (0.15, 40.0, 0.5))
        self.vault.activate_policy(self.pol1)
        self.intake = MotherIntakeService(self.vault)
        self.scaler = SieveScaleService(self.vault)
        self.folder = KettleFoldService()
        self.accum = GranuleAccumService(self.vault, self.folder)
        self.bounds = TimeBounds(1000, 4000)

    def tearDown(self) -> None:
        self.vault.dispose()

    def test_micro_batch_and_full_batch_parameter_updates_exact_match(self) -> None:
        snaps = [
            KettleSnapshot(
                snap_id=f"GA-{i:02d}",
                kettle_code=f"K{(i % 4) + 1}",
                event_ts=1200 + i * 25,
                supersat_ratio=1.20 + i * 0.015,
                agitator_rpm=170.0 + (i % 3) * 10.0,
                mother_ph=2.38 + (i % 4) * 0.05,
                sieve_bins=(0.10, 0.22, 0.40, 0.21, 0.07),
                d50_micron=170.0 - i * 1.8,
                campaign_lot=f"camp-{i % 2}",
            )
            for i in range(9)
        ]
        ep_full = self.accum.begin_epoch("cryst-p1")
        pk_all = self.intake.admit_snapshots(snaps, self.bounds)
        sc_all = self.scaler.scale_pack(pk_all)
        c_all = self.folder.build_carry(sc_all.samples, ep_full.base_params, ep_full.base_intercept, "cryst-p1")
        u_full = self.accum.finalize_step(self.accum.absorb_carry(ep_full, c_all))

        ep_micro = self.accum.begin_epoch("cryst-p1")
        for part in self.intake.split_micro_batches(snaps, 2):
            pk_p = self.intake.admit_snapshots(part, self.bounds)
            sc_p = self.scaler.scale_pack(pk_p)
            c_p = self.folder.build_carry(sc_p.samples, ep_micro.base_params, ep_micro.base_intercept, "cryst-p1")
            ep_micro = self.accum.absorb_carry(ep_micro, c_p)
        u_micro = self.accum.finalize_step(ep_micro)

        self.assertEqual(u_micro.new_params, u_full.new_params)
        self.assertEqual(u_micro.new_intercept, u_full.new_intercept)

    def test_policy_revision_bump_rejects_stale_epoch_and_resets(self) -> None:
        pol2 = CrystalPolicyRev("cryst-p2", 2, 1.26, 185.0, 2.40, (0.15, 40.0, 0.5))
        self.vault.activate_policy(pol2, expected_revision=1)
        ep1 = self.accum.begin_epoch("cryst-p1")

        snap = KettleSnapshot("E-1", "K1", 1500, 1.28, 185.0, 2.40, (0.1, 0.2, 0.4, 0.2, 0.1), 160.0)
        pk2 = self.intake.admit_snapshots([snap], self.bounds, policy_id="cryst-p2")
        sc2 = self.scaler.scale_pack(pk2, policy_id="cryst-p2")
        carry2 = self.folder.build_carry(sc2.samples, ep1.base_params, ep1.base_intercept, "cryst-p2")

        with self.assertRaises(PolicyEpochError):
            self.accum.absorb_carry(ep1, carry2)

        ep2, reset = self.accum.ensure_policy_epoch(ep1, pol2)
        self.assertTrue(reset)
        self.assertEqual(ep2.policy_id, "cryst-p2")
        self.assertEqual(ep2.folded_batches, 0)
        absorbed = self.accum.absorb_carry(ep2, carry2)
        self.assertEqual(absorbed.kettle_count(), 1)

    def test_clamp_grad_norm_handles_1e120_without_overflow(self) -> None:
        clamped, _, app, did = GranuleAccumService.clamp_grad_norm((3e120, -4e120, 0.0, 0.0), cap=10.0)
        self.assertTrue(did)
        self.assertTrue(all(math.isfinite(x) for x in clamped))
        self.assertAlmostEqual(app, 10.0, places=12)
        self.assertAlmostEqual(clamped[0], 6.0, places=12)
        self.assertAlmostEqual(clamped[1], -8.0, places=12)

    def test_clamp_grad_norm_preserves_tiny_1e_neg120_gradients(self) -> None:
        clamped, raw_n, app_n, did = GranuleAccumService.clamp_grad_norm((3e-120, 4e-120, 0.0, 0.0), cap=5.0)
        self.assertFalse(did)
        self.assertAlmostEqual(raw_n / 1e-120, 5.0, places=9)
        self.assertEqual(app_n, raw_n)
        self.assertEqual(clamped[0], 3e-120)

    def test_empty_epoch_finalize_is_noop(self) -> None:
        ep = self.accum.begin_epoch("cryst-p1")
        out = self.accum.finalize_step(ep)
        self.assertEqual(out.new_params, ep.base_params)
        self.assertEqual(out.new_intercept, ep.base_intercept)
        self.assertEqual(out.active_kettles, 0)

    def test_predict_d50_formula(self) -> None:
        val = GranuleAccumService.predict_d50((0.5, -1.0, 0.5), (-10.0, -8.0, 6.0), 160.0)
        self.assertAlmostEqual(val, 160.0 - 5.0 + 8.0 + 3.0, places=12)


if __name__ == "__main__":
    unittest.main()
