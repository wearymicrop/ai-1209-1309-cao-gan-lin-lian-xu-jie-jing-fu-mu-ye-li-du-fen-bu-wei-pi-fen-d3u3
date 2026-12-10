from __future__ import annotations

from fractions import Fraction
import math
import unittest

from glycryst_align.batch_vault.contracts import CrystalPolicyRev
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.mother_intake.contracts import KettleSnapshot, TimeBounds
from glycryst_align.mother_intake.service import MotherIntakeService
from glycryst_align.sieve_scale.service import SieveScaleService


class TestSieveScale(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = BatchVaultRepository(":memory:")
        self.pol = CrystalPolicyRev("cryst-p1", 1, 1.24, 180.0, 2.45, (0.15, 40.0, 0.5))
        self.vault.activate_policy(self.pol)
        self.intake = MotherIntakeService(self.vault)
        self.scaler = SieveScaleService(self.vault)
        self.bounds = TimeBounds(1000, 5000)

    def tearDown(self) -> None:
        self.vault.dispose()

    def test_rational_scaling_exact_values(self) -> None:
        snap = KettleSnapshot("X-1", "K01", 2000, 1.39, 140.0, 2.95, (0.1, 0.2, 0.4, 0.2, 0.1), 160.0)
        pack = self.intake.admit_snapshots([snap], self.bounds)
        batch = self.scaler.scale_pack(pack)
        self.assertEqual(batch.samples[0].scaled_feats, (Fraction(1), Fraction(-1), Fraction(1)))

    def test_zero_spread_channels_guarded_without_div_zero(self) -> None:
        snap = KettleSnapshot("X-z", "K02", 2000, 1.30, 190.0, 2.70, (0.1, 0.2, 0.4, 0.2, 0.1), 162.0)
        pack = self.intake.admit_snapshots([snap], self.bounds)
        batch = self.scaler.scale_pack(pack, override_widths=(0.0, 1e-16, 0.5))
        self.assertEqual(batch.zero_spread_channels, (0, 1))
        self.assertEqual(batch.samples[0].scaled_feats[0], Fraction(0))
        self.assertEqual(batch.samples[0].scaled_feats[1], Fraction(0))
        self.assertAlmostEqual(batch.samples[0].float_feats[2], 0.5, places=12)

    def test_huge_offset_rational_subtraction_exact(self) -> None:
        pol_off = CrystalPolicyRev("cryst-off", 2, 1e9, 1e9, 2.45, (1.0, 1.0, 0.5))
        self.vault.activate_policy(pol_off, expected_revision=1)
        snap = KettleSnapshot("X-off", "K03", 2000, 1e9 + 3.25, 1e9 - 1.5, 2.45, (0.1, 0.2, 0.4, 0.2, 0.1), 165.0)
        pack = self.intake.admit_snapshots([snap], self.bounds, policy_id="cryst-off")
        batch = self.scaler.scale_pack(pack, policy_id="cryst-off")
        self.assertEqual(batch.samples[0].scaled_feats[0], Fraction(13, 4))
        self.assertEqual(batch.samples[0].scaled_feats[1], Fraction(-3, 2))

    def test_extreme_magnitudes_1e120_and_1e_neg120_stay_finite(self) -> None:
        snap = KettleSnapshot("X-ext", "K04", 2000, 1e120, 1e-120, 2.45, (0.1, 0.2, 0.4, 0.2, 0.1), 165.0)
        pack = self.intake.admit_snapshots([snap], self.bounds)
        batch = self.scaler.scale_pack(pack, override_widths=(1e118, 1e-118, 0.5))
        self.assertEqual(batch.extreme_scaled_total, 1)
        self.assertTrue(all(math.isfinite(v) for v in batch.samples[0].float_feats))
        self.assertAlmostEqual(batch.samples[0].float_feats[0], 100.0, places=9)

    def test_masked_vacant_rows_yield_zero_rational_weights(self) -> None:
        snap = KettleSnapshot("X-vac", "RINSE", 2000, 9.0, 9.0, 9.0, (1.0, 0.0, 0.0, 0.0, 0.0), 50.0, vacant_tank=True)
        pack = self.intake.admit_snapshots([snap], self.bounds)
        batch = self.scaler.scale_pack(pack)
        self.assertEqual(batch.active_total, 0)
        self.assertEqual(batch.masked_total, 1)
        self.assertEqual(batch.samples[0].weight_rational, Fraction(0))

    def test_policy_mismatch_rejected(self) -> None:
        self.vault.activate_policy(CrystalPolicyRev("cryst-p2", 2, 1.25, 185.0, 2.4, (0.15, 40.0, 0.5)), expected_revision=1)
        snap = KettleSnapshot("X-m", "K01", 2000, 1.25, 185.0, 2.4, (0.1, 0.2, 0.4, 0.2, 0.1), 165.0)
        pack1 = self.intake.admit_snapshots([snap], self.bounds, policy_id="cryst-p1")
        with self.assertRaises(ValueError):
            self.scaler.scale_pack(pack1, policy_id="cryst-p2")

    def test_rebase_params_width_doubling_and_center_shift(self) -> None:
        params, intercept, flags = SieveScaleService.rebase_params(
            (-12.0, -8.5, 6.0),
            165.0,
            old_centers=(1.24, 180.0, 2.45),
            old_widths=(0.15, 40.0, 0.5),
            new_centers=(1.24, 180.0, 2.45),
            new_widths=(0.30, 80.0, 1.0),
        )
        self.assertEqual(flags, ("converted", "converted", "converted"))
        self.assertAlmostEqual(params[0], -24.0, places=9)
        self.assertAlmostEqual(params[1], -17.0, places=9)
        self.assertAlmostEqual(params[2], 12.0, places=9)
        self.assertAlmostEqual(intercept, 165.0, places=9)

        _, intercept_shifted, _ = SieveScaleService.rebase_params(
            (-12.0, -8.5, 6.0),
            165.0,
            old_centers=(1.24, 180.0, 2.45),
            old_widths=(0.15, 40.0, 0.5),
            new_centers=(1.34, 170.0, 2.55),
            new_widths=(0.15, 40.0, 0.5),
        )
        # b' = b + Σ p_i (c'_i - c_i) / w_i = 165 - 8.0 + 2.125 + 1.2
        self.assertAlmostEqual(intercept_shifted, 160.325, places=9)

    def test_rebase_params_dead_channels_never_reuse_old_weights(self) -> None:
        params, _, flags = SieveScaleService.rebase_params(
            (-12.0, -8.5, 6.0),
            165.0,
            old_centers=(1.24, 180.0, 2.45),
            old_widths=(0.0, 40.0, 1e-16),
            new_centers=(1.24, 180.0, 2.45),
            new_widths=(0.30, 1e-15, 0.0),
        )
        self.assertEqual(flags, ("reset_dead_old_channel", "masked_dead_new_channel", "dead_both_channels"))
        self.assertEqual(params, (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
