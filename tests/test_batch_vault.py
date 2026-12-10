from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from glycryst_align.batch_vault.contracts import CrystalPolicyRev, VaultLockConflict
from glycryst_align.batch_vault.service import BatchVaultRepository


def _pol(pid: str = "cryst-p1", rev: int = 1) -> CrystalPolicyRev:
    return CrystalPolicyRev(pid, rev, 1.24, 180.0, 2.45, (0.15, 40.0, 0.5))


class TestBatchVault(unittest.TestCase):
    def test_wal_vault_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            uri = Path(tmp) / "vault.sqlite3"
            repo = BatchVaultRepository(uri)
            repo.activate_policy(_pol("cryst-p1", 1))
            base = repo.latest_ckpt("cryst-p1")
            repo.seal_checkpoint(
                dedup_key="dk-disk-1",
                policy_id="cryst-p1",
                expected_prev_key=base.ckpt_key,
                campaign_lots=("camp-1",),
                params=(-11.5, -8.2, 6.1),
                intercept=166.2,
                seen_kettles=8,
                digest_hex=repo.fingerprint_payload({"n": 1}),
                reply_payload={"ok": True},
            )
            repo.dispose()

            repo2 = BatchVaultRepository(uri)
            try:
                self.assertEqual(repo2.current_policy().policy_id, "cryst-p1")
                tip = repo2.latest_ckpt("cryst-p1")
                self.assertEqual(tip.seen_kettles, 8)
                self.assertEqual(tip.params, (-11.5, -8.2, 6.1))
            finally:
                repo2.dispose()

    def test_optimistic_cas_rejects_stale_policy_revision(self) -> None:
        repo = BatchVaultRepository(":memory:")
        try:
            repo.activate_policy(_pol("cryst-p1", 1))
            with self.assertRaises(VaultLockConflict):
                repo.activate_policy(_pol("cryst-p2", 2), expected_revision=0)
            p2 = repo.activate_policy(_pol("cryst-p2", 2), expected_revision=1)
            self.assertEqual(p2.revision_no, 2)
            self.assertEqual(repo.current_policy().policy_id, "cryst-p2")
        finally:
            repo.dispose()

    def test_optimistic_cas_rejects_stale_checkpoint_tip(self) -> None:
        repo = BatchVaultRepository(":memory:")
        try:
            repo.activate_policy(_pol())
            base = repo.latest_ckpt("cryst-p1")
            c1 = repo.seal_checkpoint(
                "dk-1", "cryst-p1", base.ckpt_key, ("camp-a",), (-12.0, -8.0, 6.0), 165.0, 4, repo.fingerprint_payload({"a": 1}), {}
            )
            with self.assertRaises(VaultLockConflict):
                repo.seal_checkpoint(
                    "dk-stale", "cryst-p1", base.ckpt_key, ("camp-b",), (-11.0, -8.0, 6.0), 164.0, 8, repo.fingerprint_payload({"b": 2}), {}
                )
            self.assertEqual(repo.latest_ckpt("cryst-p1").ckpt_key, c1.ckpt_key)
        finally:
            repo.dispose()

    def test_idempotent_dedup_key_and_digest_conflict(self) -> None:
        repo = BatchVaultRepository(":memory:")
        try:
            repo.activate_policy(_pol())
            base = repo.latest_ckpt("cryst-p1")
            dig = repo.fingerprint_payload({"snaps": [1, 2]})
            c1 = repo.seal_checkpoint(
                "dk-dup", "cryst-p1", base.ckpt_key, ("camp-1",), (-12.0, -8.5, 6.0), 165.0, 3, dig, {"n": 3}
            )
            c2 = repo.seal_checkpoint(
                "dk-dup", "cryst-p1", base.ckpt_key, ("camp-1",), (-12.0, -8.5, 6.0), 165.0, 3, dig, {"n": 3}
            )
            self.assertEqual(c1.ckpt_key, c2.ckpt_key)
            with self.assertRaises(VaultLockConflict):
                repo.seal_checkpoint(
                    "dk-dup", "cryst-p1", c1.ckpt_key, ("camp-1",), (-10.0, -7.0, 5.0), 160.0, 6, repo.fingerprint_payload({"snaps": [9]}), {}
                )
        finally:
            repo.dispose()

    def test_late_campaign_retraction_restores_prior_checkpoint(self) -> None:
        repo = BatchVaultRepository(":memory:")
        try:
            repo.activate_policy(_pol())
            base = repo.latest_ckpt("cryst-p1")
            c_ok = repo.seal_checkpoint(
                "dk-ok", "cryst-p1", base.ckpt_key, ("camp-good",), (-11.8, -8.4, 6.1), 166.0, 5, repo.fingerprint_payload({"s": 1}), {}
            )
            c_bad = repo.seal_checkpoint(
                "dk-bad", "cryst-p1", c_ok.ckpt_key, ("camp-burst",), (-50.0, -50.0, 50.0), 80.0, 10, repo.fingerprint_payload({"s": 2}), {}
            )
            repo.seal_checkpoint(
                "dk-after", "cryst-p1", c_bad.ckpt_key, ("camp-next",), (-48.0, -49.0, 49.0), 82.0, 14, repo.fingerprint_payload({"s": 3}), {}
            )
            res = repo.retract_campaign("camp-burst", note="late_fines_burst")
            self.assertEqual(len(res.retracted_keys), 2)
            self.assertEqual(res.restored_ckpt.ckpt_key, c_ok.ckpt_key)
            self.assertEqual(repo.latest_ckpt("cryst-p1").params, c_ok.params)
            self.assertIsNone(repo.check_dedup("dk-bad"))
            self.assertIsNone(repo.check_dedup("dk-after"))
        finally:
            repo.dispose()

    def test_quarantine_and_trace_persistence(self) -> None:
        repo = BatchVaultRepository(":memory:")
        try:
            repo.activate_policy(_pol())
            rec = repo.save_quarantine("camp-q", "K08,K09", "cryst-p1", "FINES_NUCLEATION_BURST", 0.52, "QUARANTINE")
            listed = repo.read_quarantine()
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0].q_id, rec.q_id)
            cats = {t.category for t in repo.read_traces()}
            self.assertIn("POLICY_SAVED", cats)
            self.assertIn("KETTLE_QUARANTINED", cats)
        finally:
            repo.dispose()

    def test_lookup_errors_on_missing_policy_or_campaign(self) -> None:
        repo = BatchVaultRepository(":memory:")
        try:
            with self.assertRaises(LookupError):
                repo.current_policy()
            repo.activate_policy(_pol())
            with self.assertRaises(LookupError):
                repo.retract_campaign("camp-missing", note="none")
        finally:
            repo.dispose()


if __name__ == "__main__":
    unittest.main()
