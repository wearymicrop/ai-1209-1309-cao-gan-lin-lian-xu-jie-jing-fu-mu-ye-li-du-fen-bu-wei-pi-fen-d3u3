from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from glycryst_align.batch_vault.contracts import CrystalPolicyRev, VaultLockConflict
from glycryst_align.cli import invoke as cli_invoke
from glycryst_align.http_api import GlyCrystApi, make_glycryst_httpd
from glycryst_align.pipeline import CrystallizerCoordinator


class TestGlyCrystPipelineApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = CrystallizerCoordinator(vault_uri=":memory:")
        self.api = GlyCrystApi(self.coord)

    def tearDown(self) -> None:
        self.coord.dispose()

    def test_fold_and_seal_with_idempotent_dedup(self) -> None:
        dk, bounds, snaps = self.coord.load_bundled_batch()
        first = self.coord.fold_and_seal(dk, snaps, bounds, stride=3)
        self.assertFalse(first["dedup_hit"])
        self.assertEqual(first["intake"]["active_kettles"], 8)
        self.assertEqual(first["intake"]["vacant_masked"], 1)
        self.assertEqual(first["intake"]["future_blocked"], 1)

        second = self.coord.fold_and_seal(dk, snaps, bounds, stride=2)
        self.assertTrue(second["dedup_hit"])
        self.assertEqual(second["ckpt_key"], first["ckpt_key"])

    def test_mutated_duplicate_dedup_key_raises_conflict(self) -> None:
        dk, bounds, snaps = self.coord.load_bundled_batch()
        self.coord.fold_and_seal(dk, snaps, bounds)
        with self.assertRaises(VaultLockConflict):
            self.coord.fold_and_seal(dk, snaps[:4], bounds)

    def test_api_dispatch_health_routes_and_policy(self) -> None:
        st1, b1 = self.api.dispatch("GET", "/healthz")
        self.assertEqual(st1, 200)
        self.assertTrue(b1["ok"])

        st2, b2 = self.api.dispatch("GET", "/routes")
        self.assertEqual(st2, 200)
        paths = {r["path"] for r in b2["routes"]}
        self.assertIn("/cryst/v1/kettles/fold", paths)
        self.assertIn("/cryst/v1/kettles/verify", paths)
        self.assertIn("/cryst/v1/kettles/retract", paths)

        st3, b3 = self.api.dispatch("GET", "/cryst/v1/policy")
        self.assertEqual(st3, 200)
        self.assertEqual(b3["policy_id"], "cryst-p1")

    def test_api_dispatch_fold_verify_retract_and_quarantine(self) -> None:
        dk, bounds, snaps = self.coord.load_bundled_batch()
        payload = json.dumps(
            {
                "dedup_key": dk,
                "window_floor_ts": bounds.window_floor_ts,
                "window_ceil_ts": bounds.window_ceil_ts,
                "snapshots": [s.to_mapping() for s in snaps],
                "stride": 3,
            }
        ).encode("utf-8")
        s_fold, b_fold = self.api.dispatch("POST", "/cryst/v1/kettles/fold", payload)
        self.assertEqual(s_fold, 200)
        self.assertEqual(b_fold["policy_id"], "cryst-p1")

        s_ver, b_ver = self.api.dispatch("POST", "/cryst/v1/kettles/verify", payload)
        self.assertEqual(s_ver, 200)
        self.assertTrue(b_ver["five_mode_ok"])

        ret_body = json.dumps({"campaign_lot": "camp-a1", "note": "api_retract_test"}).encode("utf-8")
        s_ret, b_ret = self.api.dispatch("POST", "/cryst/v1/kettles/retract", ret_body)
        self.assertEqual(s_ret, 200)
        self.assertEqual(b_ret["restored_ckpt"]["seen_kettles"], 0)

        s_q, b_q = self.api.dispatch("GET", "/cryst/v1/quarantine")
        self.assertEqual(s_q, 200)
        self.assertIn("records", b_q)

    def test_api_dispatch_error_responses(self) -> None:
        s404, _ = self.api.dispatch("GET", "/cryst/v1/nope")
        self.assertEqual(s404, 404)
        s400, _ = self.api.dispatch("POST", "/cryst/v1/kettles/fold", b"{bad")
        self.assertEqual(s400, 400)

    def test_api_policy_rescale_gate_and_rollback_routes(self) -> None:
        dk, bounds, snaps = self.coord.load_bundled_batch()
        payload = json.dumps(
            {
                "dedup_key": dk,
                "window_floor_ts": bounds.window_floor_ts,
                "window_ceil_ts": bounds.window_ceil_ts,
                "snapshots": [s.to_mapping() for s in snaps],
            }
        ).encode("utf-8")
        s0, _ = self.api.dispatch("POST", "/cryst/v1/kettles/fold", payload)
        self.assertEqual(s0, 200)

        s_rs, b_rs = self.api.dispatch(
            "POST",
            "/cryst/v1/policy/rescale",
            json.dumps({"scale_widths": [0.3, 80.0, 0.5], "note": "api_widen", "min_calib_batches": 2}).encode("utf-8"),
        )
        self.assertEqual(s_rs, 200)
        self.assertEqual(b_rs["rescale"]["policy"]["revision_no"], 1)
        self.assertEqual(b_rs["rescale"]["new_widths"], [0.3, 80.0, 0.5])
        self.assertEqual(b_rs["gate"]["state"], "CALIBRATING")

        s_g, b_g = self.api.dispatch("GET", "/cryst/v1/policy/gate")
        self.assertEqual(s_g, 200)
        self.assertEqual(b_g["state"], "CALIBRATING")
        self.assertEqual(b_g["gate"]["min_batches"], 2)

        # Two calibration batches under new dedup keys converge and publish.
        for rnd in (1, 2):
            cal_body = json.loads(payload)
            cal_body["dedup_key"] = f"{dk}-api-cal-{rnd}"
            s_c, b_c = self.api.dispatch("POST", "/cryst/v1/kettles/fold", json.dumps(cal_body).encode("utf-8"))
            self.assertEqual(s_c, 200)
        self.assertTrue(b_c["publish"]["published"])
        s_h, b_h = self.api.dispatch("GET", "/healthz")
        self.assertEqual(s_h, 200)
        self.assertEqual(b_h["publish_state"], "PUBLISHED")

        # Rolling back to the already-active policy is a conflict; after a real
        # switch the rollback route restores the original policy and its params.
        s_c1, _ = self.api.dispatch(
            "POST", "/cryst/v1/policy/rollback", json.dumps({"policy_id": "cryst-p1"}).encode("utf-8")
        )
        self.assertEqual(s_c1, 409)
        self.coord.vault.activate_policy(
            CrystalPolicyRev("cryst-p2", 1, 1.30, 170.0, 2.50, (0.20, 50.0, 0.6)),
            expected_revision=1,
        )
        s_rb, b_rb = self.api.dispatch(
            "POST", "/cryst/v1/policy/rollback", json.dumps({"policy_id": "cryst-p1", "note": "api_rb"}).encode("utf-8")
        )
        self.assertEqual(s_rb, 200)
        self.assertEqual(b_rb["policy"]["policy_id"], "cryst-p1")
        self.assertEqual(b_rb["previous_policy_id"], "cryst-p2")
        s_p, b_p = self.api.dispatch("GET", "/cryst/v1/policy")
        self.assertEqual(s_p, 200)
        self.assertEqual(b_p["policy_id"], "cryst-p1")

        s_r, b_r = self.api.dispatch("GET", "/routes")
        self.assertEqual(s_r, 200)
        paths = {r["path"] for r in b_r["routes"]}
        self.assertIn("/cryst/v1/policy/rescale", paths)
        self.assertIn("/cryst/v1/policy/rollback", paths)
        self.assertIn("/cryst/v1/policy/gate", paths)

    def test_api_rescale_validation_errors(self) -> None:
        s_bad, b_bad = self.api.dispatch(
            "POST", "/cryst/v1/policy/rescale", json.dumps({"scale_widths": [0.3, 80.0]}).encode("utf-8")
        )
        self.assertEqual(s_bad, 400)
        self.assertIn("error", b_bad)
        s_nan, _ = self.api.dispatch(
            "POST", "/cryst/v1/policy/rescale", json.dumps({"scale_widths": [0.3, float("inf"), 0.5]}).encode("utf-8")
        )
        self.assertEqual(s_nan, 400)

    def test_ephemeral_httpd_smoke(self) -> None:
        httpd = make_glycryst_httpd(self.api, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertTrue(data["ok"])
        finally:
            httpd.shutdown()
            httpd.server_close()
            th.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        for argv, act in (
            (["demo"], "demo"),
            (["bench", "--items", "120", "--batches", "4"], "bench"),
            (["fault-replay"], "fault-replay"),
            (["gate-replay"], "gate-replay"),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_invoke(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["action"], act)
        gate_report = parsed["report"]
        self.assertEqual(gate_report["gate"]["state"], "PUBLISHED")
        self.assertEqual(gate_report["rollback"]["policy"]["policy_id"], "cryst-p1")
        self.assertTrue(any(t["category"] == "PREDICTION_PUBLISHED" for t in gate_report["traces"]))


if __name__ == "__main__":
    unittest.main()
