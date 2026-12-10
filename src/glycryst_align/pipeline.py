from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from glycryst_align.batch_vault.contracts import CrystalPolicyRev, VaultLockConflict
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.crystal_check.service import CrystalCheckService
from glycryst_align.fines_arbiter.service import FinesArbiterService
from glycryst_align.granule_accum.service import GranuleAccumService
from glycryst_align.kettle_fold.service import KettleFoldService
from glycryst_align.mother_intake.contracts import KettleSnapshot, TimeBounds
from glycryst_align.mother_intake.service import MotherIntakeService
from glycryst_align.sieve_scale.service import SieveScaleService


def bundled_data_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


class CrystallizerCoordinator:
    """Coordinates glyphosate continuous crystallizer micro-batch PSD folding and vaulting."""

    def __init__(
        self,
        vault_uri: str | Path = ":memory:",
        policy_file: str | Path | None = None,
    ) -> None:
        self.vault = BatchVaultRepository(vault_uri=vault_uri)
        self.intake = MotherIntakeService(self.vault)
        self.scaler = SieveScaleService(self.vault)
        self.folder = KettleFoldService()
        self.accum = GranuleAccumService(self.vault, self.folder)
        self.arbiter = FinesArbiterService(self.vault)
        self.checker = CrystalCheckService(
            vault=self.vault,
            intake=self.intake,
            scaler=self.scaler,
            folder=self.folder,
            accum=self.accum,
            arbiter=self.arbiter,
        )
        self._init_default_policy(policy_file)

    def _init_default_policy(self, policy_file: str | Path | None) -> None:
        try:
            self.vault.current_policy()
            return
        except LookupError:
            pass
        path = Path(policy_file) if policy_file is not None else bundled_data_root() / "crystal_policy.json"
        if path.is_file():
            pol = CrystalPolicyRev.from_json_obj(json.loads(path.read_text(encoding="utf-8")))
        else:
            pol = CrystalPolicyRev("cryst-p1", 1, 1.24, 180.0, 2.45, (0.15, 40.0, 0.5))
        self.vault.activate_policy(pol)

    def dispose(self) -> None:
        self.vault.dispose()

    def load_bundled_batch(
        self,
        batch_json: str | Path | None = None,
    ) -> tuple[str, TimeBounds, tuple[KettleSnapshot, ...]]:
        path = Path(batch_json) if batch_json is not None else bundled_data_root() / "kettle_batches.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        bounds = TimeBounds(int(raw["window_floor_ts"]), int(raw["window_ceil_ts"]))
        snaps = self.intake.parse_snapshots(raw["snapshots"])
        return str(raw["dedup_key"]), bounds, snaps

    def fold_and_seal(
        self,
        dedup_key: str,
        snapshots: Sequence[KettleSnapshot],
        bounds: TimeBounds,
        stride: int = 4,
        policy_id: str | None = None,
    ) -> dict[str, Any]:
        pol = self.vault.load_policy(policy_id) if policy_id is not None else self.vault.current_policy()
        canonical = {
            "policy_id": pol.policy_id,
            "policy_fingerprint": self.vault.fingerprint_payload(pol.to_json_obj()),
            "window_floor_ts": bounds.window_floor_ts,
            "window_ceil_ts": bounds.window_ceil_ts,
            "snapshots": sorted(
                (s.to_mapping() for s in snapshots),
                key=lambda m: (m["snap_id"], m["event_ts"]),
            ),
        }
        digest = self.vault.fingerprint_payload(canonical)
        hit = self.vault.check_dedup(dedup_key)
        if hit is not None:
            if hit.digest_hex != digest:
                raise VaultLockConflict(f"dedup_key {dedup_key} payload digest collision")
            replayed = dict(hit.stored_reply)
            replayed["dedup_hit"] = True
            return replayed

        prev_ckpt = self.vault.latest_ckpt(pol.policy_id)
        pack_all = self.intake.admit_snapshots(snapshots, bounds, policy_id=pol.policy_id)
        scaled_all = self.scaler.scale_pack(pack_all, policy_id=pol.policy_id)
        arb = self.arbiter.arbitrate_campaigns(
            scaled_all.samples,
            params=prev_ckpt.params,
            intercept=prev_ckpt.intercept,
            policy=pol,
            persist_records=True,
        )

        epoch = self.accum.begin_epoch(pol.policy_id)
        for part in self.intake.split_micro_batches(snapshots, stride):
            pk = self.intake.admit_snapshots(part, bounds, policy_id=pol.policy_id)
            scl = self.scaler.scale_pack(pk, policy_id=pol.policy_id)
            carry = self.folder.build_carry(
                scl.samples,
                params=epoch.base_params,
                intercept=epoch.base_intercept,
                policy_id=pol.policy_id,
                lot_weights=arb.lot_weights,
            )
            epoch = self.accum.absorb_carry(epoch, carry)

        upd = self.accum.finalize_step(epoch, policy=pol)
        decision = self.accum.plan_publish_gate(pol, upd)
        psd = (
            self.folder.readout(epoch.carry)
            if epoch.carry is not None
            else self.folder.fold_samples((), epoch.base_params, epoch.base_intercept, pol.policy_id)
        )
        seen_total = prev_ckpt.seen_kettles + upd.active_kettles
        reply: dict[str, Any] = {
            "dedup_key": dedup_key,
            "policy_id": pol.policy_id,
            "revision_no": pol.revision_no,
            "dedup_hit": False,
            "intake": {
                "active_kettles": pack_all.active_kettles,
                "vacant_masked": pack_all.vacant_masked,
                "future_blocked": pack_all.future_blocked,
                "before_window_dropped": pack_all.before_window_dropped,
                "corrupt_masked": pack_all.corrupt_masked,
            },
            "psd_metrics": psd.to_json_obj(),
            "update": upd.to_json_obj(),
            "fines_arbiter": arb.to_json_obj(),
            "publish": decision.to_json_obj(),
            "seen_kettles_total": seen_total,
        }
        sealed = self.vault.seal_checkpoint(
            dedup_key=dedup_key,
            policy_id=pol.policy_id,
            expected_prev_key=prev_ckpt.ckpt_key,
            campaign_lots=upd.campaign_lots,
            params=upd.new_params,
            intercept=upd.new_intercept,
            seen_kettles=seen_total,
            digest_hex=digest,
            reply_payload=reply,
        )
        self.accum.commit_publish_gate(decision)
        reply["ckpt_key"] = sealed.ckpt_key
        reply["row_seq"] = sealed.row_seq
        return reply

    def retract_campaign(self, campaign_lot: str, note: str) -> dict[str, Any]:
        out = self.vault.retract_campaign(campaign_lot=campaign_lot, note=note)
        return {
            "campaign_lot": out.campaign_lot,
            "note": out.note,
            "retracted_keys": list(out.retracted_keys),
            "restored_ckpt": out.restored_ckpt.to_json_obj(),
        }

    def rollback_policy(
        self,
        policy_id: str,
        note: str = "",
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Roll the active policy back to `policy_id`, resuming its original parameters."""
        out = self.vault.rollback_policy(
            target_policy_id=policy_id,
            note=note,
            expected_revision=expected_revision,
        )
        return out.to_json_obj()

    def rescale_current_policy(
        self,
        scale_widths: Sequence[float],
        centers: Sequence[float] | None = None,
        note: str = "",
        min_calib_batches: int = 2,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Change sieve-scale widths (and optionally centers) on the current revision.

        The revision number is kept, the tip checkpoint's weights are analytically
        rebased onto the new scale (old weights are never reused verbatim), the
        original baseline stays in the checkpoint chain, and the publish gate
        reopens until `min_calib_batches` batches converge within the D50 residual
        limit.
        """
        widths = tuple(float(w) for w in scale_widths)
        if len(widths) != 3 or not all(math.isfinite(w) for w in widths):
            raise ValueError("scale_widths must contain exactly 3 finite floats")
        pol = self.vault.current_policy()
        if centers is None:
            new_centers = (pol.supersat_center, pol.rpm_center, pol.ph_center)
        else:
            new_centers = tuple(float(c) for c in centers)
            if len(new_centers) != 3 or not all(math.isfinite(c) for c in new_centers):
                raise ValueError("centers must contain exactly 3 finite floats")
        tip = self.vault.latest_ckpt(pol.policy_id)
        new_params, new_intercept, channel_flags = SieveScaleService.rebase_params(
            tip.params,
            tip.intercept,
            old_centers=(pol.supersat_center, pol.rpm_center, pol.ph_center),
            old_widths=pol.scale_widths,
            new_centers=new_centers,
            new_widths=widths,
            zero_spread_floor=pol.zero_spread_floor,
        )
        new_pol = pol._replace(
            supersat_center=new_centers[0],
            rpm_center=new_centers[1],
            ph_center=new_centers[2],
            scale_widths=(widths[0], widths[1], widths[2]),
        )
        outcome = self.vault.rescale_policy(
            new_pol,
            rebased_params=new_params,
            rebased_intercept=new_intercept,
            note=note,
            expected_revision=expected_revision,
            min_calib_batches=min_calib_batches,
        )
        return {
            "rescale": outcome.to_json_obj(),
            "rebase_channels": list(channel_flags),
            "gate": self.publish_gate_status(pol.policy_id),
        }

    def publish_gate_status(self, policy_id: str | None = None) -> dict[str, Any]:
        pol = self.vault.load_policy(policy_id) if policy_id is not None else self.vault.current_policy()
        gate = self.vault.read_publish_gate(pol.policy_id)
        return {
            "policy_id": pol.policy_id,
            "revision_no": pol.revision_no,
            "state": gate.state if gate is not None else "PUBLISHED",
            "gate": gate.to_json_obj() if gate is not None else None,
        }

    def readiness(self) -> dict[str, Any]:
        pol = self.vault.current_policy()
        tip = self.vault.latest_ckpt(pol.policy_id)
        gate = self.vault.read_publish_gate(pol.policy_id)
        return {
            "ok": True,
            "package": "glycryst_align",
            "policy_id": pol.policy_id,
            "revision_no": pol.revision_no,
            "ckpt_key": tip.ckpt_key,
            "row_seq": tip.row_seq,
            "seen_kettles": tip.seen_kettles,
            "publish_state": gate.state if gate is not None else "PUBLISHED",
        }
