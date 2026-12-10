from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from glycryst_align.batch_vault.contracts import CrystalPolicyRev
from glycryst_align.http_api import GlyCrystApi, make_glycryst_httpd
from glycryst_align.pipeline import CrystallizerCoordinator


def create_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="glycryst_align",
        description="Glyphosate crystallizer PSD micro-batch rational folding CLI",
    )
    p.add_argument(
        "--vault",
        default=os.environ.get("GLYCRYST_VAULT_DB", ":memory:"),
        help="SQLite WAL vault database path",
    )
    sp = p.add_subparsers(dest="action", required=True)

    d = sp.add_parser("demo", help="Fold bundled crystallizer sample batch")
    d.add_argument("--batch-json", default=None)
    d.add_argument("--stride", type=int, default=3)

    b = sp.add_parser("bench", help="Measure O(N) rational PSD folding throughput and peak memory")
    b.add_argument("--items", type=int, default=1200)
    b.add_argument("--batches", type=int, default=12)

    f = sp.add_parser("fault-replay", help="Replay 5-mode invariance, huge offset, CAS, and rollback")
    f.add_argument("--batch-json", default=None)

    g = sp.add_parser(
        "gate-replay",
        help="Replay policy rollback, same-version rescale, and publish-gate calibration",
    )
    g.add_argument("--batch-json", default=None)
    g.add_argument("--min-calib-batches", type=int, default=2)

    s = sp.add_parser("serve", help="Start HTTP API server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    return p


def invoke(argv: Sequence[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    coord = CrystallizerCoordinator(vault_uri=args.vault)
    try:
        match args.action:
            case "demo":
                dk, bounds, snaps = coord.load_bundled_batch(args.batch_json)
                folded = coord.fold_and_seal(dk, snaps, bounds, stride=args.stride)
                verified = coord.checker.verify_batch(snaps, bounds)
                print(
                    json.dumps(
                        {
                            "action": "demo",
                            "readiness": coord.readiness(),
                            "fold": folded,
                            "verify": verified.to_json_obj(),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return 0
            case "bench":
                snap = coord.checker.run_bench(total_snapshots=args.items, batch_count=args.batches)
                print(json.dumps({"action": "bench", "metrics": snap.to_json_obj()}, ensure_ascii=False, indent=2))
                return 0
            case "fault-replay":
                _, bounds, snaps = coord.load_bundled_batch(args.batch_json)
                rep = coord.checker.run_fault_suite(snaps, bounds)
                print(json.dumps({"action": "fault-replay", "report": rep.to_json_obj()}, ensure_ascii=False, indent=2))
                return 0 if rep.passed else 2
            case "gate-replay":
                report = _run_gate_replay(coord, args)
                print(json.dumps({"action": "gate-replay", "report": report}, ensure_ascii=False, indent=2))
                return 0 if report["gate"]["state"] == "PUBLISHED" else 2
            case "serve":
                httpd = make_glycryst_httpd(GlyCrystApi(coord), host=args.host, port=args.port)
                try:
                    httpd.serve_forever()
                except KeyboardInterrupt:
                    pass
                finally:
                    httpd.server_close()
                return 0
            case _:
                return 1
    finally:
        coord.dispose()


def _run_gate_replay(coord: CrystallizerCoordinator, args: argparse.Namespace) -> dict:
    """Replay switch/rollback/rescale/calibrate and collect the rationale trail."""
    dk, bounds, snaps = coord.load_bundled_batch(args.batch_json)
    first = coord.fold_and_seal(dk, snaps, bounds, stride=3)

    pol1 = coord.vault.current_policy()
    coord.vault.activate_policy(
        CrystalPolicyRev("cryst-p2", 1, 1.30, 170.0, 2.50, (0.20, 50.0, 0.6)),
        expected_revision=pol1.revision_no,
    )
    rollback = coord.rollback_policy("cryst-p1", note="gate_replay_switch_back")

    rescale = coord.rescale_current_policy(
        (0.30, 80.0, 0.5),
        note="gate_replay_rescale",
        min_calib_batches=max(1, args.min_calib_batches),
    )
    calibrations = []
    for rnd in range(1, max(2, args.min_calib_batches) + 1):
        calibrations.append(
            coord.fold_and_seal(f"{dk}-cal-{rnd}", snaps, bounds, stride=3)["publish"]
        )
    gate = coord.publish_gate_status()
    traces = [
        {"category": t.category, "target_key": t.target_key, "info": t.info}
        for t in coord.vault.read_traces(limit=40)
        if t.category
        in {"POLICY_ROLLBACK", "POLICY_RESCALED", "GATE_OPENED", "PREDICTION_PUBLISHED", "PREDICTION_DEFERRED"}
    ]
    return {
        "first_publish": first["publish"],
        "rollback": rollback,
        "rescale": rescale,
        "calibrations": calibrations,
        "gate": gate,
        "traces": traces,
    }


if __name__ == "__main__":
    sys.exit(invoke())
