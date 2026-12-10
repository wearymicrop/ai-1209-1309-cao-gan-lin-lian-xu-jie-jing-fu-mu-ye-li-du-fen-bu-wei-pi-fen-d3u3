from __future__ import annotations

import time
import tracemalloc
import unittest

from glycryst_align.batch_vault.contracts import CrystalPolicyRev, VaultLockConflict
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.granule_accum.service import GranuleAccumService
from glycryst_align.mother_intake.contracts import KettleSnapshot, TimeBounds
from glycryst_align.pipeline import CrystallizerCoordinator


def _pol(pid: str = "cryst-p1", rev: int = 1) -> CrystalPolicyRev:
    return CrystalPolicyRev(pid, rev, 1.24, 180.0, 2.45, (0.15, 40.0, 0.5))


def _shifted_snaps(bounds: TimeBounds, d50_shift: float, tag: str) -> tuple[KettleSnapshot, ...]:
    return tuple(
        KettleSnapshot(
            snap_id=f"{tag}-{i:03d}",
            kettle_code=f"K{(i % 4) + 1:02d}",
            event_ts=bounds.window_floor_ts + 100 + i * 30,
            supersat_ratio=1.19 + (i % 4) * 0.03,
            agitator_rpm=170.0 + (i % 3) * 8.0,
            mother_ph=2.40 + (i % 3) * 0.06,
            sieve_bins=(0.10, 0.22, 0.40, 0.21, 0.07),
            d50_micron=165.0 + d50_shift + (i % 3),
            campaign_lot=f"camp-{tag}",
        )
        for i in range(8)
    )


class TestPolicyRollbackVault(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = BatchVaultRepository(":memory:")

    def tearDown(self) -> None:
        self.repo.dispose()

    def test_rollback_resumes_original_params_and_traces(self) -> None:
        self.repo.activate_policy(_pol("cryst-p1", 1))
        base = self.repo.latest_ckpt("cryst-p1")
        c1 = self.repo.seal_checkpoint(
            "dk-1", "cryst-p1", base.ckpt_key, ("camp-a",), (-11.5, -8.2, 6.1), 166.5, 8,
            self.repo.fingerprint_payload({"a": 1}), {},
        )
        self.repo.activate_policy(_pol("cryst-p2", 1), expected_revision=1)
        self.assertEqual(self.repo.current_policy().policy_id, "cryst-p2")

        out = self.repo.rollback_policy("cryst-p1", note="switch_failed", expected_revision=1)
        self.assertEqual(out.previous_policy_id, "cryst-p2")
        self.assertEqual(out.policy.policy_id, "cryst-p1")
        self.assertEqual(out.policy.revision_no, 1)
        # Rolled-back policy resumes exactly from its original checkpoint parameters.
        self.assertEqual(out.restored_ckpt.ckpt_key, c1.ckpt_key)
        self.assertEqual(out.restored_ckpt.params, (-11.5, -8.2, 6.1))
        self.assertEqual(self.repo.current_policy().policy_id, "cryst-p1")
        tip = self.repo.latest_ckpt("cryst-p1")
        self.assertEqual(tip.params, (-11.5, -8.2, 6.1))
        self.assertEqual(tip.intercept, 166.5)

        traces = {t.category: t for t in self.repo.read_traces()}
        self.assertIn("POLICY_ROLLBACK", traces)
        info = traces["POLICY_ROLLBACK"].info
        self.assertEqual(info["from_policy_id"], "cryst-p2")
        self.assertEqual(info["resumed_ckpt_key"], c1.ckpt_key)
        self.assertEqual(info["note"], "switch_failed")

    def test_rollback_rejects_current_unknown_and_cas_mismatch(self) -> None:
        self.repo.activate_policy(_pol("cryst-p1", 1))
        with self.assertRaises(VaultLockConflict):
            self.repo.rollback_policy("cryst-p1")
        with self.assertRaises(LookupError):
            self.repo.rollback_policy("cryst-ghost")
        self.repo.activate_policy(_pol("cryst-p2", 1))
        with self.assertRaises(VaultLockConflict):
            self.repo.rollback_policy("cryst-p1", expected_revision=9)

    def test_rollback_on_empty_vault_raises_lookup(self) -> None:
        with self.assertRaises(LookupError):
            self.repo.rollback_policy("cryst-p1")

    def test_rescale_preserves_baseline_chain_and_opens_gate(self) -> None:
        self.repo.activate_policy(_pol("cryst-p1", 1))
        base = self.repo.latest_ckpt("cryst-p1")
        c1 = self.repo.seal_checkpoint(
            "dk-1", "cryst-p1", base.ckpt_key, ("camp-a",), (-12.0, -8.5, 6.0), 165.0, 8,
            self.repo.fingerprint_payload({"a": 1}), {},
        )
        new_pol = _pol("cryst-p1", 1)._replace(scale_widths=(0.30, 80.0, 0.5))
        out = self.repo.rescale_policy(
            new_pol, rebased_params=(-24.0, -17.0, 6.0), rebased_intercept=165.0,
            note="width_doubling", min_calib_batches=2,
        )
        # Revision kept (same version), baseline preserved in the chain.
        self.assertEqual(out.policy.revision_no, 1)
        self.assertEqual(out.ckpt.prev_ckpt_key, c1.ckpt_key)
        self.assertEqual(out.ckpt.seen_kettles, 8)
        self.assertEqual(out.old_params, (-12.0, -8.5, 6.0))
        self.assertEqual(out.new_params, (-24.0, -17.0, 6.0))
        tip = self.repo.latest_ckpt("cryst-p1")
        self.assertEqual(tip.ckpt_key, out.ckpt.ckpt_key)
        self.assertEqual(tip.params, (-24.0, -17.0, 6.0))
        self.assertEqual(self.repo.current_policy().scale_widths, (0.30, 80.0, 0.5))

        gate = self.repo.read_publish_gate("cryst-p1")
        self.assertIsNotNone(gate)
        self.assertEqual(gate.state, "CALIBRATING")
        self.assertEqual(gate.min_batches, 2)
        self.assertEqual(gate.seen_batches, 0)
        cats = {t.category for t in self.repo.read_traces()}
        self.assertIn("POLICY_RESCALED", cats)
        self.assertIn("GATE_OPENED", cats)

    def test_rescale_rejects_revision_change_non_current_and_bad_batches(self) -> None:
        self.repo.activate_policy(_pol("cryst-p1", 1))
        with self.assertRaises(VaultLockConflict):
            self.repo.rescale_policy(_pol("cryst-p1", 2), (0.0, 0.0, 0.0), 0.0)
        with self.assertRaises(ValueError):
            self.repo.rescale_policy(_pol("cryst-p1", 1), (0.0, 0.0, 0.0), 0.0, min_calib_batches=0)
        with self.assertRaises(LookupError):
            self.repo.rescale_policy(_pol("cryst-ghost", 1), (0.0, 0.0, 0.0), 0.0)
        self.repo.activate_policy(_pol("cryst-p2", 1), expected_revision=1)
        with self.assertRaises(VaultLockConflict):
            self.repo.rescale_policy(_pol("cryst-p1", 1), (0.0, 0.0, 0.0), 0.0)

    def test_new_revision_activation_clears_stale_gate(self) -> None:
        self.repo.activate_policy(_pol("cryst-p1", 1))
        self.repo.rescale_policy(_pol("cryst-p1", 1)._replace(scale_widths=(0.3, 80.0, 0.5)), (-24.0, -17.0, 6.0), 165.0)
        self.assertIsNotNone(self.repo.read_publish_gate("cryst-p1"))
        self.repo.activate_policy(_pol("cryst-p1", 2), expected_revision=1)
        self.assertIsNone(self.repo.read_publish_gate("cryst-p1"))

    def test_gate_verdict_roundtrip_and_traces(self) -> None:
        self.repo.activate_policy(_pol("cryst-p1", 1))
        self.repo.rescale_policy(_pol("cryst-p1", 1)._replace(scale_widths=(0.3, 80.0, 0.5)), (-24.0, -17.0, 6.0), 165.0)
        self.repo.record_gate_verdict("cryst-p1", "CALIBRATING", 1, 3.5, {"reason": "awaiting_calibration_batches"})
        gate = self.repo.read_publish_gate("cryst-p1")
        self.assertEqual(gate.state, "CALIBRATING")
        self.assertEqual(gate.seen_batches, 1)
        self.assertAlmostEqual(gate.last_dev_um, 3.5)
        self.repo.record_gate_verdict("cryst-p1", "PUBLISHED", 2, 0.9, {"reason": "calibration_converged"})
        gate = self.repo.read_publish_gate("cryst-p1")
        self.assertEqual(gate.state, "PUBLISHED")
        cats = [t.category for t in self.repo.read_traces()]
        self.assertIn("PREDICTION_DEFERRED", cats)
        self.assertIn("PREDICTION_PUBLISHED", cats)
        with self.assertRaises(LookupError):
            self.repo.record_gate_verdict("cryst-ghost", "PUBLISHED", 1, 0.0, {})
        with self.assertRaises(ValueError):
            self.repo.record_gate_verdict("cryst-p1", "BOGUS", 1, 0.0, {})

    def test_retract_cannot_cross_rescale_boundary(self) -> None:
        self.repo.activate_policy(_pol("cryst-p1", 1))
        base = self.repo.latest_ckpt("cryst-p1")
        c1 = self.repo.seal_checkpoint(
            "dk-pre", "cryst-p1", base.ckpt_key, ("camp-pre",), (-12.0, -8.5, 6.0), 165.0, 4,
            self.repo.fingerprint_payload({"p": 1}), {},
        )
        rs = self.repo.rescale_policy(
            _pol("cryst-p1", 1)._replace(scale_widths=(0.3, 80.0, 0.5)), (-24.0, -17.0, 6.0), 165.0
        )
        self.repo.seal_checkpoint(
            "dk-post", "cryst-p1", rs.ckpt.ckpt_key, ("camp-post",), (-23.0, -16.5, 6.1), 165.5, 8,
            self.repo.fingerprint_payload({"p": 2}), {},
        )
        # Pre-rescale campaign retraction would drop the rescale checkpoint: refuse.
        with self.assertRaises(VaultLockConflict):
            self.repo.retract_campaign("camp-pre", note="too_far")
        # Post-rescale retraction stops exactly at the rescale checkpoint.
        out = self.repo.retract_campaign("camp-post", note="late_burst")
        self.assertEqual(out.restored_ckpt.ckpt_key, rs.ckpt.ckpt_key)
        self.assertEqual(out.restored_ckpt.params, (-24.0, -17.0, 6.0))
        self.assertEqual(self.repo.latest_ckpt("cryst-p1").ckpt_key, rs.ckpt.ckpt_key)
        self.assertEqual(c1.ckpt_key, self.repo.latest_ckpt("cryst-p1").prev_ckpt_key)


class TestPolicyRollbackPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = CrystallizerCoordinator(vault_uri=":memory:")

    def tearDown(self) -> None:
        self.coord.dispose()

    def test_downstream_verify_follows_rolled_back_version(self) -> None:
        dk, bounds, snaps = self.coord.load_bundled_batch()
        sealed = self.coord.fold_and_seal(dk, snaps, bounds, stride=3)
        self.coord.vault.activate_policy(
            CrystalPolicyRev("cryst-p2", 1, 1.30, 170.0, 2.50, (0.20, 50.0, 0.6)),
            expected_revision=sealed["revision_no"],
        )
        out = self.coord.rollback_policy("cryst-p1", note="p2_fold_rejected")
        self.assertEqual(out["policy"]["revision_no"], 1)
        # Downstream verification runs against the rolled-back version.
        rep = self.coord.checker.verify_batch(snaps, bounds)
        self.assertEqual(rep.policy_id, "cryst-p1")
        self.assertTrue(rep.five_mode_ok)
        ready = self.coord.readiness()
        self.assertEqual(ready["policy_id"], "cryst-p1")
        self.assertEqual(ready["revision_no"], 1)
        self.assertEqual(ready["ckpt_key"], sealed["ckpt_key"])

    def test_rescale_rebases_weights_and_keeps_prediction_continuity(self) -> None:
        dk, bounds, snaps = self.coord.load_bundled_batch()
        self.coord.fold_and_seal(dk, snaps, bounds, stride=3)
        pack = self.coord.intake.admit_snapshots(snaps, bounds)
        scaled_old = self.coord.scaler.scale_pack(pack)
        tip_old = self.coord.vault.latest_ckpt("cryst-p1")
        preds_old = [
            GranuleAccumService.predict_d50(s.float_feats, tip_old.params, tip_old.intercept)
            for s in scaled_old.active_only()
        ]

        out = self.coord.rescale_current_policy(
            (0.30, 80.0, 1.0), centers=(1.30, 170.0, 2.55), note="broaden_scale"
        )
        self.assertEqual(out["rescale"]["policy"]["revision_no"], 1)
        self.assertEqual(out["rebase_channels"], ["converted", "converted", "converted"])
        # Old weights are converted, never reused verbatim.
        self.assertNotEqual(out["rescale"]["new_params"], out["rescale"]["old_params"])

        scaled_new = self.coord.scaler.scale_pack(pack)
        tip_new = self.coord.vault.latest_ckpt("cryst-p1")
        preds_new = [
            GranuleAccumService.predict_d50(s.float_feats, tip_new.params, tip_new.intercept)
            for s in scaled_new.active_only()
        ]
        self.assertEqual(len(preds_old), len(preds_new))
        for before, after in zip(preds_old, preds_new):
            self.assertAlmostEqual(before, after, delta=1e-3)
        # Reusing old weights on the new scale would jump by far more.
        preds_naive = [
            GranuleAccumService.predict_d50(s.float_feats, tip_old.params, tip_old.intercept)
            for s in scaled_new.active_only()
        ]
        worst_naive = max(abs(a - b) for a, b in zip(preds_old, preds_naive))
        self.assertGreater(worst_naive, 0.5)

    def test_publish_gate_defers_then_publishes_with_rationale(self) -> None:
        dk, bounds, snaps = self.coord.load_bundled_batch()
        first = self.coord.fold_and_seal(dk, snaps, bounds, stride=3)
        self.assertEqual(first["publish"]["reason"], "gate_not_open")
        self.assertTrue(first["publish"]["published"])

        self.coord.rescale_current_policy((0.30, 80.0, 0.5), note="widen", min_calib_batches=2)
        cal1 = self.coord.fold_and_seal(f"{dk}-cal-1", snaps, bounds, stride=3)
        self.assertEqual(cal1["publish"]["state"], "CALIBRATING")
        self.assertFalse(cal1["publish"]["published"])
        self.assertEqual(cal1["publish"]["seen_batches"], 1)
        self.assertEqual(cal1["publish"]["reason"], "awaiting_calibration_batches")

        cal2 = self.coord.fold_and_seal(f"{dk}-cal-2", snaps, bounds, stride=3)
        self.assertEqual(cal2["publish"]["state"], "PUBLISHED")
        self.assertTrue(cal2["publish"]["published"])
        self.assertEqual(cal2["publish"]["seen_batches"], 2)
        self.assertEqual(cal2["publish"]["reason"], "calibration_converged")
        self.assertLessEqual(cal2["publish"]["last_dev_um"], cal2["publish"]["limit_um"])

        gate = self.coord.publish_gate_status()
        self.assertEqual(gate["state"], "PUBLISHED")
        self.assertEqual(gate["gate"]["seen_batches"], 2)
        traces = {t.category: t for t in self.coord.vault.read_traces()}
        self.assertIn("PREDICTION_DEFERRED", traces)
        self.assertIn("PREDICTION_PUBLISHED", traces)
        rationale = traces["PREDICTION_PUBLISHED"].info
        self.assertEqual(rationale["reason"], "calibration_converged")
        self.assertEqual(rationale["seen_batches"], 2)
        self.assertEqual(self.coord.readiness()["publish_state"], "PUBLISHED")

    def test_gate_holds_on_high_deviation_then_publishes(self) -> None:
        dk, bounds, _ = self.coord.load_bundled_batch()
        self.coord.rescale_current_policy((0.30, 80.0, 0.5), note="widen", min_calib_batches=2)
        wild = _shifted_snaps(bounds, d50_shift=40.0, tag="wild")
        out1 = self.coord.fold_and_seal(f"{dk}-wild-1", wild, bounds, stride=3)
        self.assertEqual(out1["publish"]["state"], "CALIBRATING")
        self.assertEqual(out1["publish"]["reason"], "awaiting_calibration_batches")
        self.assertGreater(out1["publish"]["last_dev_um"], out1["publish"]["limit_um"])
        out2 = self.coord.fold_and_seal(f"{dk}-wild-2", wild, bounds, stride=3)
        self.assertEqual(out2["publish"]["state"], "CALIBRATING")
        self.assertEqual(out2["publish"]["reason"], "deviation_above_limit")
        self.assertGreater(out2["publish"]["last_dev_um"], out2["publish"]["limit_um"])
        gate = self.coord.publish_gate_status()
        self.assertEqual(gate["state"], "CALIBRATING")
        self.assertEqual(gate["gate"]["seen_batches"], 2)

        calm = _shifted_snaps(bounds, d50_shift=0.0, tag="calm")
        out = self.coord.fold_and_seal(f"{dk}-calm-1", calm, bounds, stride=3)
        self.assertEqual(out["publish"]["state"], "PUBLISHED")
        self.assertEqual(out["publish"]["seen_batches"], 3)

    def test_five_mode_equivalence_and_retry_consistency_around_rescale(self) -> None:
        dk, bounds, snaps = self.coord.load_bundled_batch()
        first = self.coord.fold_and_seal(dk, snaps, bounds, stride=2)
        retry = self.coord.fold_and_seal(dk, snaps, bounds, stride=4)
        # Retried submission replays the identical whole-batch result.
        self.assertTrue(retry["dedup_hit"])
        self.assertEqual(retry["ckpt_key"], first["ckpt_key"])
        self.assertEqual(retry["psd_metrics"], first["psd_metrics"])
        self.assertEqual(retry["update"], first["update"])

        self.coord.rescale_current_policy((0.30, 80.0, 0.5), note="widen")
        # Same dedup key under a changed scale is a payload conflict, not a replay.
        with self.assertRaises(VaultLockConflict):
            self.coord.fold_and_seal(dk, snaps, bounds, stride=2)
        # Micro-batch splitting stays exactly equivalent to the whole-batch fold.
        five = self.coord.checker.verify_five_modes(snaps, bounds)
        self.assertTrue(five.exact_match)
        self.assertEqual(five.max_param_err, 0.0)
        self.assertEqual(five.max_intercept_err, 0.0)

    def test_gate_adds_no_per_sample_cost(self) -> None:
        _, bounds, _ = self.coord.load_bundled_batch()
        snaps = _shifted_snaps(bounds, 0.0, "perf") * 6  # 48 snapshots per fold

        def run_phase(keys: list[str]) -> tuple[float, int]:
            tracemalloc.start()
            t0 = time.perf_counter()
            for key in keys:
                self.coord.fold_and_seal(key, snaps, bounds, stride=4)
            wall = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return wall, peak

        wall_plain, peak_plain = run_phase([f"plain-{i}" for i in range(3)])
        self.coord.rescale_current_policy((0.30, 80.0, 0.5), note="widen", min_calib_batches=2)
        wall_gated, peak_gated = run_phase([f"gated-{i}" for i in range(3)])
        # Gate work is O(1) per batch: no per-sample time or memory growth.
        self.assertLessEqual(wall_gated, wall_plain * 3.0 + 0.5)
        self.assertLessEqual(peak_gated, peak_plain + 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
