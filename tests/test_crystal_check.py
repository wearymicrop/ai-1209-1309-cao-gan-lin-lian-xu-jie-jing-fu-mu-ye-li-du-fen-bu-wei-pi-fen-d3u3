from __future__ import annotations

import unittest

from glycryst_align.batch_vault.contracts import CrystalPolicyRev
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.crystal_check.service import CrystalCheckService
from glycryst_align.mother_intake.contracts import KettleSnapshot, TimeBounds


class TestCrystalCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = BatchVaultRepository(":memory:")
        self.vault.activate_policy(CrystalPolicyRev("cryst-p1", 1, 1.24, 180.0, 2.45, (0.15, 40.0, 0.5)))
        self.checker = CrystalCheckService(self.vault)
        self.bounds = TimeBounds(1765400000, 1765403600)
        self.snaps = [
            KettleSnapshot(
                snap_id=f"CK-{i:03d}",
                kettle_code=f"K{(i % 6) + 1:02d}",
                event_ts=1765400100 + i * 45,
                supersat_ratio=1.19 + (i % 6) * 0.02,
                agitator_rpm=168.0 + (i % 5) * 6.0,
                mother_ph=2.34 + (i % 4) * 0.08,
                sieve_bins=(0.09 + (i % 3) * 0.02, 0.21, 0.41 - (i % 3) * 0.02, 0.22, 0.07),
                d50_micron=158.0 + (i % 6) * 3.0,
                campaign_lot=f"camp-{i % 3}",
            )
            for i in range(12)
        ]

    def tearDown(self) -> None:
        self.vault.dispose()

    def test_five_mode_verification_is_exact(self) -> None:
        res = self.checker.verify_five_modes(self.snaps, self.bounds)
        self.assertTrue(res.exact_match)
        self.assertEqual(len(res.tested_modes), 5)
        self.assertEqual(res.max_param_err, 0.0)
        self.assertEqual(res.max_intercept_err, 0.0)
        self.assertEqual(res.max_sieve_bin_err, 0.0)
        self.assertEqual(res.max_var_err, 0.0)

    def test_verify_batch_reconciles_psd_and_reduces_mse(self) -> None:
        rep = self.checker.verify_batch(self.snaps, self.bounds)
        self.assertTrue(rep.five_mode_ok)
        self.assertTrue(rep.uniformity_safe)
        self.assertEqual(rep.active_kettles, 12)
        self.assertAlmostEqual(sum(rep.normalized_sieve_bins), 1.0, places=12)
        self.assertLessEqual(rep.post_mse, rep.pre_mse)

    def test_fault_suite_passes_all_guards(self) -> None:
        rep = self.checker.run_fault_suite(self.snaps, self.bounds)
        self.assertTrue(rep.five_mode_ok)
        self.assertEqual(rep.offset_var_err, 0.0)
        self.assertTrue(rep.extreme_clip_finite)
        self.assertTrue(rep.idempotency_ok)
        self.assertTrue(rep.cas_lock_ok)
        self.assertTrue(rep.rollback_ok)
        self.assertTrue(rep.passed)

    def test_bench_reports_throughput_and_peak_kb(self) -> None:
        snap = self.checker.run_bench(total_snapshots=240, batch_count=6)
        self.assertEqual(snap.total_snapshots, 240)
        self.assertEqual(snap.batch_count, 6)
        self.assertGreater(snap.snapshots_per_sec, 0.0)
        self.assertGreater(snap.peak_kb, 0.0)

    def test_bench_rejects_non_positive_args(self) -> None:
        with self.assertRaises(ValueError):
            self.checker.run_bench(total_snapshots=0, batch_count=4)
        with self.assertRaises(ValueError):
            self.checker.run_bench(total_snapshots=100, batch_count=0)

    def test_five_mode_exact_with_future_and_vacant_contamination(self) -> None:
        dirty = list(self.snaps) + [
            KettleSnapshot("CK-FUT", "K9", 1765409999, 1.5, 240.0, 2.0, (0.6, 0.2, 0.1, 0.05, 0.05), 70.0, False, False, "camp-fut"),
            KettleSnapshot("CK-VAC", "RINSE", 1765401000, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, True, False, "camp-vac"),
        ]
        res = self.checker.verify_five_modes(dirty, self.bounds)
        self.assertTrue(res.exact_match)
        self.assertEqual(res.max_param_err, 0.0)


if __name__ == "__main__":
    unittest.main()
