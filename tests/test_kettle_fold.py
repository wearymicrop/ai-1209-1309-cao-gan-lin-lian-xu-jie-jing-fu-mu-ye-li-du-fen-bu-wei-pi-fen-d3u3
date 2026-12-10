from __future__ import annotations

import random
import unittest

from glycryst_align.batch_vault.contracts import CrystalPolicyRev
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.kettle_fold.service import KettleFoldService
from glycryst_align.mother_intake.contracts import KettleSnapshot, TimeBounds
from glycryst_align.mother_intake.service import MotherIntakeService
from glycryst_align.sieve_scale.service import SieveScaleService


class TestKettleFold(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = BatchVaultRepository(":memory:")
        self.vault.activate_policy(CrystalPolicyRev("cryst-p1", 1, 1.24, 180.0, 2.45, (0.15, 40.0, 0.5)))
        self.intake = MotherIntakeService(self.vault)
        self.scaler = SieveScaleService(self.vault)
        self.folder = KettleFoldService()
        self.bounds = TimeBounds(1000, 5000)
        self.params = (-12.0, -8.5, 6.0)
        self.intercept = 165.0
        self.snaps = [
            KettleSnapshot(
                snap_id=f"F-{i:03d}",
                kettle_code=f"K{(i % 5) + 1:02d}",
                event_ts=1200 + i * 20,
                supersat_ratio=1.18 + (i % 6) * 0.025,
                agitator_rpm=165.0 + (i % 5) * 8.0,
                mother_ph=2.32 + (i % 4) * 0.09,
                sieve_bins=(0.08 + (i % 4) * 0.02, 0.21, 0.41 - (i % 4) * 0.02, 0.22, 0.08),
                d50_micron=156.0 + (i % 6) * 3.5,
                campaign_lot=f"camp-{i % 3}",
            )
            for i in range(15)
        ]

    def tearDown(self) -> None:
        self.vault.dispose()

    def _scaled(self, subset):
        pk = self.intake.admit_snapshots(subset, self.bounds)
        return self.scaler.scale_pack(pk).samples

    def test_single_micro_and_full_batch_exact_rational_equivalence(self) -> None:
        full = self.folder.fold_samples(self._scaled(self.snaps), self.params, self.intercept, "cryst-p1")

        single_carries = [
            self.folder.build_carry(self._scaled([s]), self.params, self.intercept, "cryst-p1")
            for s in self.snaps
        ]
        from_single = self.folder.readout(self.folder.merge_carries(single_carries))

        micro_carries = [
            self.folder.build_carry(self._scaled(part), self.params, self.intercept, "cryst-p1")
            for part in self.intake.split_micro_batches(self.snaps, 4)
        ]
        from_micro = self.folder.readout(self.folder.merge_carries(micro_carries))

        for cand in (from_single, from_micro):
            self.assertEqual(cand.active_kettles, full.active_kettles)
            self.assertEqual(cand.normalized_sieve_bins, full.normalized_sieve_bins)
            self.assertEqual(cand.feat_means, full.feat_means)
            self.assertEqual(cand.feat_vars, full.feat_vars)
            self.assertEqual(cand.d50_mean, full.d50_mean)
            self.assertEqual(cand.d50_var, full.d50_var)
            self.assertEqual(cand.grad_params, full.grad_params)
            self.assertEqual(cand.grad_intercept, full.grad_intercept)

    def test_permutation_invariance_is_bit_exact(self) -> None:
        ref = self.folder.fold_samples(self._scaled(self.snaps), self.params, self.intercept, "cryst-p1")
        rng = random.Random(777)
        for _ in range(4):
            perm = list(self.snaps)
            rng.shuffle(perm)
            carries = [
                self.folder.build_carry(self._scaled(p), self.params, self.intercept, "cryst-p1")
                for p in self.intake.split_micro_batches(perm, 3)
            ]
            rng.shuffle(carries)
            got = self.folder.readout(self.folder.merge_carries(carries))
            self.assertEqual(got.normalized_sieve_bins, ref.normalized_sieve_bins)
            self.assertEqual(got.grad_params, ref.grad_params)
            self.assertEqual(got.d50_var, ref.d50_var)

    def test_vacant_tank_padding_contributes_zero(self) -> None:
        base = self.folder.fold_samples(self._scaled(self.snaps), self.params, self.intercept, "cryst-p1")
        padded = self.intake.inject_vacant_padding(self.snaps, vacant_slots=8, anchor_ts=2000)
        got = self.folder.fold_samples(self._scaled(padded), self.params, self.intercept, "cryst-p1")
        self.assertEqual(got.active_kettles, base.active_kettles)
        self.assertEqual(got.normalized_sieve_bins, base.normalized_sieve_bins)
        self.assertEqual(got.grad_params, base.grad_params)

    def test_huge_offset_variance_exact_rational(self) -> None:
        self.vault.activate_policy(CrystalPolicyRev("cryst-off", 2, 0.0, 0.0, 0.0, (1.0, 1.0, 1.0)), expected_revision=1)
        rows = [
            KettleSnapshot(f"O-{k}", "K1", 1500 + k, 1e9 + float(k + 1), 180.0, 2.45, (0.1, 0.2, 0.4, 0.2, 0.1), 165.0)
            for k in range(4)
        ]
        pk = self.intake.admit_snapshots(rows, self.bounds, policy_id="cryst-off")
        scl = self.scaler.scale_pack(pk, policy_id="cryst-off")
        folded = self.folder.fold_samples(scl.samples, (0.0, 0.0, 0.0), 165.0, "cryst-off")
        self.assertEqual(folded.feat_vars[0], 1.25)

    def test_sieve_histogram_sums_to_one(self) -> None:
        folded = self.folder.fold_samples(self._scaled(self.snaps), self.params, self.intercept, "cryst-p1")
        self.assertAlmostEqual(sum(folded.normalized_sieve_bins), 1.0, places=12)
        self.assertEqual(folded.fines_fraction, folded.normalized_sieve_bins[0])

    def test_lot_weight_zero_excludes_quarantined_campaign(self) -> None:
        folded = self.folder.fold_samples(
            self._scaled(self.snaps),
            self.params,
            self.intercept,
            "cryst-p1",
            lot_weights={"camp-0": 0.0, "camp-1": 1.0, "camp-2": 1.0},
        )
        self.assertNotIn("camp-0", folded.campaign_lots)
        self.assertEqual(folded.active_kettles, 10)

    def test_empty_samples_returns_zero_metrics(self) -> None:
        empty = self.folder.fold_samples((), self.params, self.intercept, "cryst-p1")
        self.assertEqual(empty.active_kettles, 0)
        self.assertEqual(empty.normalized_sieve_bins, (0.0, 0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
