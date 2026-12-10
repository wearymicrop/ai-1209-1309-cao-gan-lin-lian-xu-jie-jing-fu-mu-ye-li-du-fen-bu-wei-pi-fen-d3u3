from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from glycryst_align.batch_vault.contracts import (
    CrystalPolicyRev,
    DedupEntry,
    PolicyRollbackOutcome,
    PublishGateRow,
    QuarantinedKettle,
    RescaleOutcome,
    RetractOutcome,
    TraceRow,
    VaultCheckpoint,
    VaultLockConflict,
)

VAULT_TABLES = [
    (
        "cryst_policy_revs",
        "policy_id TEXT PRIMARY KEY, revision_no INTEGER NOT NULL, current_flag INTEGER NOT NULL, "
        "policy_json TEXT NOT NULL, saved_ts INTEGER NOT NULL",
    ),
    (
        "cryst_vault_ckpts",
        "row_seq INTEGER PRIMARY KEY AUTOINCREMENT, ckpt_key TEXT UNIQUE NOT NULL, "
        "policy_id TEXT NOT NULL, dedup_key TEXT NOT NULL, lots_json TEXT NOT NULL, "
        "params_json TEXT NOT NULL, intercept_val REAL NOT NULL, seen_kettles INTEGER NOT NULL, "
        "lifecycle TEXT NOT NULL, prev_ckpt_key TEXT, stamped_ts INTEGER NOT NULL",
    ),
    (
        "cryst_dedup_keys",
        "dedup_key TEXT PRIMARY KEY, digest_hex TEXT NOT NULL, ckpt_key TEXT NOT NULL, "
        "reply_json TEXT NOT NULL, stamped_ts INTEGER NOT NULL",
    ),
    (
        "cryst_quarantined_kettles",
        "q_id INTEGER PRIMARY KEY AUTOINCREMENT, campaign_lot TEXT NOT NULL, kettle_codes TEXT NOT NULL, "
        "policy_id TEXT NOT NULL, burst_code TEXT NOT NULL, fines_ratio REAL NOT NULL, "
        "verdict TEXT NOT NULL, logged_ts INTEGER NOT NULL",
    ),
    (
        "cryst_trace_entries",
        "trace_id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT NOT NULL, target_key TEXT NOT NULL, "
        "policy_id TEXT NOT NULL, info_json TEXT NOT NULL, when_ts INTEGER NOT NULL",
    ),
    (
        "cryst_publish_gates",
        "policy_id TEXT PRIMARY KEY, revision_no INTEGER NOT NULL, state TEXT NOT NULL, "
        "opened_by TEXT NOT NULL, min_batches INTEGER NOT NULL, seen_batches INTEGER NOT NULL, "
        "last_dev_um REAL NOT NULL, rationale_json TEXT NOT NULL, updated_ts INTEGER NOT NULL",
    ),
]

RESCALE_DEDUP_PREFIX = "rescale:"


class BatchVaultRepository:
    """SQLite WAL vault storing continuous crystallizer policy revisions and snapshots."""

    def __init__(self, vault_uri: str | Path = ":memory:") -> None:
        self._uri = str(vault_uri)
        self._cx = sqlite3.connect(self._uri, check_same_thread=False)
        self._cx.row_factory = sqlite3.Row
        if self._uri != ":memory:":
            self._cx.execute("PRAGMA journal_mode=WAL")
        self._cx.execute("PRAGMA synchronous=NORMAL")
        for tbl_name, cols in VAULT_TABLES:
            self._cx.execute(f"CREATE TABLE IF NOT EXISTS {tbl_name} ({cols})")
        self._cx.commit()

    def dispose(self) -> None:
        self._cx.close()

    @staticmethod
    def fingerprint_payload(obj: Any) -> str:
        blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def activate_policy(
        self,
        policy: CrystalPolicyRev,
        expected_revision: int | None = None,
        set_current: bool = True,
    ) -> CrystalPolicyRev:
        now_ts = int(time.time())
        with self._cx:
            live = self._cx.execute(
                "SELECT policy_id, revision_no FROM cryst_policy_revs WHERE current_flag = 1"
            ).fetchone()
            live_pid = str(live["policy_id"]) if live else None
            live_rev = int(live["revision_no"]) if live else 0
            if expected_revision is not None and live_rev != expected_revision:
                raise VaultLockConflict(
                    f"policy revision CAS failed: expected {expected_revision}, actual {live_rev}"
                )
            prev = self._cx.execute(
                "SELECT revision_no FROM cryst_policy_revs WHERE policy_id = ?",
                (policy.policy_id,),
            ).fetchone()
            if prev is not None and int(prev["revision_no"]) >= policy.revision_no:
                raise VaultLockConflict(
                    f"policy {policy.policy_id} cannot move from rev {prev['revision_no']} to {policy.revision_no}"
                )
            if set_current:
                self._cx.execute("UPDATE cryst_policy_revs SET current_flag = 0 WHERE current_flag = 1")
            gate_cur = self._cx.execute(
                "DELETE FROM cryst_publish_gates WHERE policy_id = ?",
                (policy.policy_id,),
            )
            self._cx.execute(
                "INSERT OR REPLACE INTO cryst_policy_revs "
                "(policy_id, revision_no, current_flag, policy_json, saved_ts) VALUES (?, ?, ?, ?, ?)",
                (policy.policy_id, policy.revision_no, 1 if set_current else 0, json.dumps(policy.to_json_obj()), now_ts),
            )
            self._emit_trace(
                "POLICY_SAVED",
                policy.policy_id,
                policy.policy_id,
                {
                    "revision_no": policy.revision_no,
                    "previous_policy_id": live_pid,
                    "previous_revision_no": live_rev,
                    "publish_gate_cleared": gate_cur.rowcount > 0,
                },
                now_ts,
            )
            seed = self._cx.execute(
                "SELECT 1 FROM cryst_vault_ckpts WHERE policy_id = ? AND lifecycle = 'LIVE' LIMIT 1",
                (policy.policy_id,),
            ).fetchone()
            if seed is None:
                base_key = f"vk-base-{policy.policy_id}-r{policy.revision_no}"
                self._cx.execute(
                    "INSERT INTO cryst_vault_ckpts "
                    "(ckpt_key, policy_id, dedup_key, lots_json, params_json, intercept_val, "
                    "seen_kettles, lifecycle, prev_ckpt_key, stamped_ts) "
                    "VALUES (?, ?, ?, '[]', ?, ?, 0, 'LIVE', NULL, ?)",
                    (base_key, policy.policy_id, f"base:{policy.policy_id}", json.dumps(list(policy.init_params)), policy.init_intercept, now_ts),
                )
        return policy

    def current_policy(self) -> CrystalPolicyRev:
        row = self._cx.execute("SELECT policy_json FROM cryst_policy_revs WHERE current_flag = 1").fetchone()
        if row is None:
            raise LookupError("no current crystallization policy registered")
        return CrystalPolicyRev.from_json_obj(json.loads(row["policy_json"]))

    def load_policy(self, policy_id: str) -> CrystalPolicyRev:
        row = self._cx.execute(
            "SELECT policy_json FROM cryst_policy_revs WHERE policy_id = ?",
            (policy_id,),
        ).fetchone()
        if row is None:
            raise LookupError(f"unknown crystallization policy_id: {policy_id}")
        return CrystalPolicyRev.from_json_obj(json.loads(row["policy_json"]))

    def latest_ckpt(self, policy_id: str | None = None) -> VaultCheckpoint:
        pid = policy_id or self.current_policy().policy_id
        row = self._cx.execute(
            "SELECT * FROM cryst_vault_ckpts WHERE policy_id = ? AND lifecycle = 'LIVE' ORDER BY row_seq DESC LIMIT 1",
            (pid,),
        ).fetchone()
        if row is None:
            raise LookupError(f"no LIVE checkpoint for policy {pid}")
        return self._to_ckpt(row)

    def check_dedup(self, dedup_key: str) -> DedupEntry | None:
        row = self._cx.execute(
            "SELECT dedup_key, digest_hex, ckpt_key, reply_json FROM cryst_dedup_keys WHERE dedup_key = ?",
            (dedup_key,),
        ).fetchone()
        if row is None:
            return None
        return DedupEntry(
            dedup_key=str(row["dedup_key"]),
            digest_hex=str(row["digest_hex"]),
            ckpt_key=str(row["ckpt_key"]),
            stored_reply=json.loads(row["reply_json"]),
        )

    def seal_checkpoint(
        self,
        dedup_key: str,
        policy_id: str,
        expected_prev_key: str | None,
        campaign_lots: tuple[str, ...],
        params: tuple[float, float, float],
        intercept: float,
        seen_kettles: int,
        digest_hex: str,
        reply_payload: dict[str, Any],
    ) -> VaultCheckpoint:
        now_ts = int(time.time())
        with self._cx:
            existing = self._cx.execute(
                "SELECT digest_hex, ckpt_key FROM cryst_dedup_keys WHERE dedup_key = ?",
                (dedup_key,),
            ).fetchone()
            if existing is not None:
                if str(existing["digest_hex"]) != digest_hex:
                    raise VaultLockConflict(f"dedup_key {dedup_key} already sealed with different digest")
                old = self._cx.execute(
                    "SELECT * FROM cryst_vault_ckpts WHERE ckpt_key = ?",
                    (str(existing["ckpt_key"]),),
                ).fetchone()
                if old is not None:
                    return self._to_ckpt(old)

            tip = self._cx.execute(
                "SELECT ckpt_key FROM cryst_vault_ckpts WHERE policy_id = ? AND lifecycle = 'LIVE' ORDER BY row_seq DESC LIMIT 1",
                (policy_id,),
            ).fetchone()
            tip_key = str(tip["ckpt_key"]) if tip else None
            if expected_prev_key is not None and tip_key != expected_prev_key:
                raise VaultLockConflict(
                    f"optimistic checkpoint CAS failed: expected {expected_prev_key}, tip is {tip_key}"
                )

            ckpt_key = f"vk-{policy_id}-{dedup_key}-{digest_hex[:8]}"
            clean_lots = sorted(set(campaign_lots))
            self._cx.execute(
                "INSERT INTO cryst_vault_ckpts "
                "(ckpt_key, policy_id, dedup_key, lots_json, params_json, intercept_val, "
                "seen_kettles, lifecycle, prev_ckpt_key, stamped_ts) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'LIVE', ?, ?)",
                (ckpt_key, policy_id, dedup_key, json.dumps(clean_lots), json.dumps(list(params)), float(intercept), int(seen_kettles), tip_key, now_ts),
            )
            saved_reply = dict(reply_payload)
            saved_reply["ckpt_key"] = ckpt_key
            self._cx.execute(
                "INSERT INTO cryst_dedup_keys (dedup_key, digest_hex, ckpt_key, reply_json, stamped_ts) VALUES (?, ?, ?, ?, ?)",
                (dedup_key, digest_hex, ckpt_key, json.dumps(saved_reply), now_ts),
            )
            self._emit_trace("CKPT_SEALED", ckpt_key, policy_id, {"dedup_key": dedup_key, "lots": clean_lots}, now_ts)
            sealed = self._cx.execute("SELECT * FROM cryst_vault_ckpts WHERE ckpt_key = ?", (ckpt_key,)).fetchone()
        return self._to_ckpt(sealed)

    def retract_campaign(self, campaign_lot: str, note: str, policy_id: str | None = None) -> RetractOutcome:
        pid = policy_id or self.current_policy().policy_id
        now_ts = int(time.time())
        with self._cx:
            live_rows = self._cx.execute(
                "SELECT * FROM cryst_vault_ckpts WHERE policy_id = ? AND lifecycle = 'LIVE' ORDER BY row_seq ASC",
                (pid,),
            ).fetchall()
            cut_seq: int | None = None
            for r in live_rows:
                if campaign_lot in json.loads(r["lots_json"]):
                    cut_seq = int(r["row_seq"])
                    break
            if cut_seq is None:
                raise LookupError(f"campaign_lot {campaign_lot} not present in LIVE checkpoints")
            dropped_keys = [str(r["ckpt_key"]) for r in live_rows if int(r["row_seq"]) >= cut_seq]
            dropped_dedups = [str(r["dedup_key"]) for r in live_rows if int(r["row_seq"]) >= cut_seq]
            if any(dk.startswith(RESCALE_DEDUP_PREFIX) for dk in dropped_dedups):
                raise VaultLockConflict(
                    f"retracting {campaign_lot} would cross a same-version rescale checkpoint; "
                    "revert the rescale before retracting pre-rescale campaigns"
                )
            self._cx.execute(
                "UPDATE cryst_vault_ckpts SET lifecycle = 'RETRACTED' WHERE policy_id = ? AND row_seq >= ? AND lifecycle = 'LIVE'",
                (pid, cut_seq),
            )
            for dk in dropped_dedups:
                self._cx.execute("DELETE FROM cryst_dedup_keys WHERE dedup_key = ?", (dk,))
            fallback = self._cx.execute(
                "SELECT * FROM cryst_vault_ckpts WHERE policy_id = ? AND lifecycle = 'LIVE' ORDER BY row_seq DESC LIMIT 1",
                (pid,),
            ).fetchone()
            if fallback is None:
                raise VaultLockConflict(f"cannot retract {campaign_lot}: baseline checkpoint missing")
            self._emit_trace("CAMPAIGN_RETRACTED", campaign_lot, pid, {"dropped": dropped_keys, "note": note}, now_ts)
        return RetractOutcome(campaign_lot, tuple(dropped_keys), self._to_ckpt(fallback), note)

    def rollback_policy(
        self,
        target_policy_id: str,
        note: str = "",
        expected_revision: int | None = None,
    ) -> PolicyRollbackOutcome:
        """Roll the active policy back to a previously registered policy.

        The target policy keeps its stored revision and its LIVE checkpoint chain, so
        downstream folding and verification resume from the original parameters. A
        POLICY_ROLLBACK trace row records the rationale for the switch-back.
        """
        now_ts = int(time.time())
        with self._cx:
            live = self._cx.execute(
                "SELECT policy_id, revision_no FROM cryst_policy_revs WHERE current_flag = 1"
            ).fetchone()
            if live is None:
                raise LookupError("no current crystallization policy to roll back from")
            live_pid = str(live["policy_id"])
            live_rev = int(live["revision_no"])
            if live_pid == target_policy_id:
                raise VaultLockConflict(f"policy {target_policy_id} is already the active policy")
            if expected_revision is not None and live_rev != expected_revision:
                raise VaultLockConflict(
                    f"policy rollback CAS failed: expected {expected_revision}, actual {live_rev}"
                )
            tgt = self._cx.execute(
                "SELECT policy_json FROM cryst_policy_revs WHERE policy_id = ?",
                (target_policy_id,),
            ).fetchone()
            if tgt is None:
                raise LookupError(f"unknown crystallization policy_id: {target_policy_id}")
            tip = self._cx.execute(
                "SELECT * FROM cryst_vault_ckpts WHERE policy_id = ? AND lifecycle = 'LIVE' ORDER BY row_seq DESC LIMIT 1",
                (target_policy_id,),
            ).fetchone()
            if tip is None:
                raise VaultLockConflict(
                    f"cannot roll back to {target_policy_id}: no LIVE checkpoint to resume parameters from"
                )
            self._cx.execute("UPDATE cryst_policy_revs SET current_flag = 0 WHERE current_flag = 1")
            self._cx.execute(
                "UPDATE cryst_policy_revs SET current_flag = 1 WHERE policy_id = ?",
                (target_policy_id,),
            )
            self._emit_trace(
                "POLICY_ROLLBACK",
                target_policy_id,
                target_policy_id,
                {
                    "from_policy_id": live_pid,
                    "from_revision_no": live_rev,
                    "to_revision_no": CrystalPolicyRev.from_json_obj(json.loads(tgt["policy_json"])).revision_no,
                    "resumed_ckpt_key": str(tip["ckpt_key"]),
                    "note": note,
                },
                now_ts,
            )
        return PolicyRollbackOutcome(
            policy=CrystalPolicyRev.from_json_obj(json.loads(tgt["policy_json"])),
            restored_ckpt=self._to_ckpt(tip),
            previous_policy_id=live_pid,
            previous_revision_no=live_rev,
            note=note,
        )

    def rescale_policy(
        self,
        policy: CrystalPolicyRev,
        rebased_params: tuple[float, float, float],
        rebased_intercept: float,
        note: str = "",
        expected_revision: int | None = None,
        min_calib_batches: int = 2,
    ) -> RescaleOutcome:
        """Apply a same-revision sieve-scale change while preserving the baseline.

        The stored policy JSON is updated in place (revision_no unchanged), a new
        checkpoint carrying the analytically rebased weights is appended on top of the
        current tip (so the original baseline stays in the chain), and the publish
        gate is reopened in CALIBRATING state until enough batches converge.
        """
        if min_calib_batches < 1:
            raise ValueError("min_calib_batches must be >= 1")
        now_ts = int(time.time())
        with self._cx:
            row = self._cx.execute(
                "SELECT revision_no, current_flag, policy_json FROM cryst_policy_revs WHERE policy_id = ?",
                (policy.policy_id,),
            ).fetchone()
            if row is None:
                raise LookupError(f"unknown crystallization policy_id: {policy.policy_id}")
            stored_rev = int(row["revision_no"])
            if stored_rev != policy.revision_no:
                raise VaultLockConflict(
                    f"same-version rescale must keep revision_no {stored_rev}, got {policy.revision_no}"
                )
            if int(row["current_flag"]) != 1:
                raise VaultLockConflict(f"rescale target {policy.policy_id} must be the active policy")
            if expected_revision is not None and stored_rev != expected_revision:
                raise VaultLockConflict(
                    f"policy rescale CAS failed: expected {expected_revision}, actual {stored_rev}"
                )
            old_pol = CrystalPolicyRev.from_json_obj(json.loads(row["policy_json"]))
            tip = self._cx.execute(
                "SELECT * FROM cryst_vault_ckpts WHERE policy_id = ? AND lifecycle = 'LIVE' ORDER BY row_seq DESC LIMIT 1",
                (policy.policy_id,),
            ).fetchone()
            if tip is None:
                raise VaultLockConflict(f"cannot rescale {policy.policy_id}: baseline checkpoint missing")
            old_tip = self._to_ckpt(tip)

            self._cx.execute(
                "UPDATE cryst_policy_revs SET policy_json = ?, saved_ts = ? WHERE policy_id = ?",
                (json.dumps(policy.to_json_obj()), now_ts, policy.policy_id),
            )
            ckpt_key = f"vk-rescale-{policy.policy_id}-r{policy.revision_no}-seq{old_tip.row_seq}"
            self._cx.execute(
                "INSERT INTO cryst_vault_ckpts "
                "(ckpt_key, policy_id, dedup_key, lots_json, params_json, intercept_val, "
                "seen_kettles, lifecycle, prev_ckpt_key, stamped_ts) "
                "VALUES (?, ?, ?, '[]', ?, ?, ?, 'LIVE', ?, ?)",
                (
                    ckpt_key,
                    policy.policy_id,
                    f"{RESCALE_DEDUP_PREFIX}{policy.policy_id}:{old_tip.ckpt_key}",
                    json.dumps(list(rebased_params)),
                    float(rebased_intercept),
                    old_tip.seen_kettles,
                    old_tip.ckpt_key,
                    now_ts,
                ),
            )
            rationale = {
                "opened_by": "RESCALE",
                "note": note,
                "old_widths": list(old_pol.scale_widths),
                "new_widths": list(policy.scale_widths),
            }
            self._cx.execute(
                "INSERT INTO cryst_publish_gates "
                "(policy_id, revision_no, state, opened_by, min_batches, seen_batches, "
                "last_dev_um, rationale_json, updated_ts) VALUES (?, ?, 'CALIBRATING', 'RESCALE', ?, 0, 0.0, ?, ?) "
                "ON CONFLICT(policy_id) DO UPDATE SET revision_no = excluded.revision_no, "
                "state = 'CALIBRATING', opened_by = 'RESCALE', min_batches = excluded.min_batches, "
                "seen_batches = 0, last_dev_um = 0.0, rationale_json = excluded.rationale_json, "
                "updated_ts = excluded.updated_ts",
                (policy.policy_id, policy.revision_no, int(min_calib_batches), json.dumps(rationale), now_ts),
            )
            self._emit_trace(
                "POLICY_RESCALED",
                ckpt_key,
                policy.policy_id,
                {
                    "revision_no": policy.revision_no,
                    "old_widths": list(old_pol.scale_widths),
                    "new_widths": list(policy.scale_widths),
                    "old_params": list(old_tip.params),
                    "rebased_params": list(rebased_params),
                    "old_intercept": old_tip.intercept,
                    "rebased_intercept": float(rebased_intercept),
                    "prev_ckpt_key": old_tip.ckpt_key,
                    "min_calib_batches": int(min_calib_batches),
                    "note": note,
                },
                now_ts,
            )
            self._emit_trace(
                "GATE_OPENED",
                policy.policy_id,
                policy.policy_id,
                {"opened_by": "RESCALE", "min_batches": int(min_calib_batches), "note": note},
                now_ts,
            )
            sealed = self._cx.execute(
                "SELECT * FROM cryst_vault_ckpts WHERE ckpt_key = ?", (ckpt_key,)
            ).fetchone()
        return RescaleOutcome(
            policy=policy,
            ckpt=self._to_ckpt(sealed),
            old_params=old_tip.params,
            new_params=tuple(float(v) for v in rebased_params),
            old_intercept=old_tip.intercept,
            new_intercept=float(rebased_intercept),
            old_widths=old_pol.scale_widths,
            new_widths=policy.scale_widths,
            note=note,
        )

    def read_publish_gate(self, policy_id: str) -> PublishGateRow | None:
        row = self._cx.execute(
            "SELECT * FROM cryst_publish_gates WHERE policy_id = ?", (policy_id,)
        ).fetchone()
        if row is None:
            return None
        return PublishGateRow(
            policy_id=str(row["policy_id"]),
            revision_no=int(row["revision_no"]),
            state=str(row["state"]),
            opened_by=str(row["opened_by"]),
            min_batches=int(row["min_batches"]),
            seen_batches=int(row["seen_batches"]),
            last_dev_um=float(row["last_dev_um"]),
            rationale=json.loads(row["rationale_json"]),
            updated_ts=int(row["updated_ts"]),
        )

    def record_gate_verdict(
        self,
        policy_id: str,
        state: str,
        seen_batches: int,
        last_dev_um: float,
        rationale: dict[str, Any],
    ) -> PublishGateRow:
        """Persist a publish-gate verdict and trace the publish/defer rationale."""
        if state not in ("CALIBRATING", "PUBLISHED"):
            raise ValueError(f"invalid gate state: {state}")
        now_ts = int(time.time())
        with self._cx:
            cur = self._cx.execute(
                "UPDATE cryst_publish_gates SET state = ?, seen_batches = ?, last_dev_um = ?, "
                "rationale_json = ?, updated_ts = ? WHERE policy_id = ?",
                (state, int(seen_batches), float(last_dev_um), json.dumps(rationale), now_ts, policy_id),
            )
            if cur.rowcount == 0:
                raise LookupError(f"no publish gate registered for policy {policy_id}")
            self._emit_trace(
                "PREDICTION_PUBLISHED" if state == "PUBLISHED" else "PREDICTION_DEFERRED",
                policy_id,
                policy_id,
                dict(rationale),
                now_ts,
            )
        gate = self.read_publish_gate(policy_id)
        assert gate is not None
        return gate

    def save_quarantine(
        self,
        campaign_lot: str,
        kettle_codes: str,
        policy_id: str,
        burst_code: str,
        fines_ratio: float,
        verdict: str,
    ) -> QuarantinedKettle:
        now_ts = int(time.time())
        with self._cx:
            cur = self._cx.execute(
                "INSERT INTO cryst_quarantined_kettles "
                "(campaign_lot, kettle_codes, policy_id, burst_code, fines_ratio, verdict, logged_ts) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (campaign_lot, kettle_codes, policy_id, burst_code, float(fines_ratio), verdict, now_ts),
            )
            qid = int(cur.lastrowid)
            self._emit_trace("KETTLE_QUARANTINED", campaign_lot, policy_id, {"kettles": kettle_codes, "code": burst_code}, now_ts)
        return QuarantinedKettle(qid, campaign_lot, kettle_codes, policy_id, burst_code, float(fines_ratio), verdict, now_ts)

    def read_quarantine(self, limit: int = 50) -> list[QuarantinedKettle]:
        rows = self._cx.execute("SELECT * FROM cryst_quarantined_kettles ORDER BY q_id DESC LIMIT ?", (int(limit),)).fetchall()
        return [
            QuarantinedKettle(int(r["q_id"]), str(r["campaign_lot"]), str(r["kettle_codes"]), str(r["policy_id"]), str(r["burst_code"]), float(r["fines_ratio"]), str(r["verdict"]), int(r["logged_ts"]))
            for r in rows
        ]

    def read_traces(self, limit: int = 50) -> list[TraceRow]:
        rows = self._cx.execute("SELECT * FROM cryst_trace_entries ORDER BY trace_id DESC LIMIT ?", (int(limit),)).fetchall()
        return [
            TraceRow(int(r["trace_id"]), str(r["category"]), str(r["target_key"]), str(r["policy_id"]), json.loads(r["info_json"]), int(r["when_ts"]))
            for r in rows
        ]

    def _emit_trace(self, category: str, target_key: str, policy_id: str, info: dict[str, Any], ts: int) -> None:
        self._cx.execute(
            "INSERT INTO cryst_trace_entries (category, target_key, policy_id, info_json, when_ts) VALUES (?, ?, ?, ?, ?)",
            (category, target_key, policy_id, json.dumps(info), ts),
        )

    @staticmethod
    def _to_ckpt(row: sqlite3.Row) -> VaultCheckpoint:
        p = json.loads(row["params_json"])
        lots = json.loads(row["lots_json"])
        return VaultCheckpoint(
            ckpt_key=str(row["ckpt_key"]),
            row_seq=int(row["row_seq"]),
            policy_id=str(row["policy_id"]),
            dedup_key=str(row["dedup_key"]),
            campaign_lots=tuple(str(x) for x in lots),
            params=(float(p[0]), float(p[1]), float(p[2])),
            intercept=float(row["intercept_val"]),
            seen_kettles=int(row["seen_kettles"]),
            lifecycle=str(row["lifecycle"]),
            prev_ckpt_key=row["prev_ckpt_key"],
            stamped_ts=int(row["stamped_ts"]),
        )
