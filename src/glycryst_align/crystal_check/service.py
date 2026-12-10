from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from glycryst_align.batch_vault.contracts import CrystalPolicyRev, VaultLockConflict
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.crystal_check.contracts import (
    BenchSnapshot,
    CrystalVerifyReport,
    FaultCheckReport,
    FiveModeCheck,
)
from glycryst_align.fines_arbiter.service import FinesArbiterService
from glycryst_align.granule_accum.service import GranuleAccumService
from glycryst_align.kettle_fold.service import KettleFoldService
from glycryst_align.mother_intake.contracts import KettleSnapshot, TimeBounds
from glycryst_align.mother_intake.service import MotherIntakeService
from glycryst_align.sieve_scale.service import SieveScaleService


class CrystalCheckService:
    """PSD reconciliation, 5-mode permutation equivalence verification, and O(N) benchmark."""

    def __init__(
        self,
        vault: BatchVaultRepository,
        intake: MotherIntakeService | None = None,
        scaler: SieveScaleService | None = None,
        folder: KettleFoldService | None = None,
        accum: GranuleAccumService | None = None,
        arbiter: FinesArbiterService | None = None,
    ) -> None:
        self._vault = vault
        self._intake = intake or MotherIntakeService(vault)
        self._scaler = scaler or SieveScaleService(vault)
        self._folder = folder or KettleFoldService()
        self._accum = accum or GranuleAccumService(vault, self._folder)
        self._arbiter = arbiter or FinesArbiterService(vault)

    def _fold_with_stride(
        self,
        snapshots: Sequence[KettleSnapshot],
        bounds: TimeBounds,
        stride: int,
        policy_id: str,
        lot_weights: dict[str, float],
    ) -> tuple[
        tuple[float, float, float],
        float,
        tuple[float, float, float, float, float],
        tuple[float, float, float],
    ]:
        pol = self._vault.load_policy(policy_id)
        epoch = self._accum.begin_epoch(policy_id)
        for part in self._intake.split_micro_batches(snapshots, stride):
            pack = self._intake.admit_snapshots(part, bounds, policy_id=policy_id)
            scaled = self._scaler.scale_pack(pack, policy_id=policy_id)
            carry = self._folder.build_carry(
                scaled.samples,
                params=epoch.base_params,
                intercept=epoch.base_intercept,
                policy_id=policy_id,
                lot_weights=lot_weights,
            )
            epoch = self._accum.absorb_carry(epoch, carry)
        upd = self._accum.finalize_step(epoch, policy=pol)
        metrics = self._folder.readout(epoch.carry) if epoch.carry else None
        bins = metrics.normalized_sieve_bins if metrics else (0.0, 0.0, 0.0, 0.0, 0.0)
        fvars = metrics.feat_vars if metrics else (0.0, 0.0, 0.0)
        return upd.new_params, upd.new_intercept, bins, fvars

    def verify_five_modes(
        self,
        snapshots: Sequence[KettleSnapshot],
        bounds: TimeBounds,
        policy_id: str | None = None,
        tol: float = 1e-12,
    ) -> FiveModeCheck:
        pid = policy_id or self._vault.current_policy().policy_id
        pol = self._vault.load_policy(pid)
        tip = self._vault.latest_ckpt(pid)
        pack_all = self._intake.admit_snapshots(snapshots, bounds, policy_id=pid)
        scaled_all = self._scaler.scale_pack(pack_all, policy_id=pid)
        arb = self._arbiter.arbitrate_campaigns(
            scaled_all.samples, tip.params, tip.intercept, policy=pol, persist_records=False
        )
        lw = arb.lot_weights

        shuffled = list(snapshots)
        random.Random(13092026).shuffle(shuffled)
        padded = self._intake.inject_vacant_padding(snapshots, vacant_slots=6, anchor_ts=bounds.window_floor_ts)

        outcomes = {
            "single": self._fold_with_stride(snapshots, bounds, 1, pid, lw),
            "micro_batch": self._fold_with_stride(snapshots, bounds, 3, pid, lw),
            "full_batch": self._fold_with_stride(snapshots, bounds, max(1, len(snapshots)), pid, lw),
            "shuffled": self._fold_with_stride(shuffled, bounds, 2, pid, lw),
            "padded": self._fold_with_stride(padded, bounds, 4, pid, lw),
        }
        ref_p, ref_b, ref_sieve, ref_var = outcomes["full_batch"]
        ep = eb = es = ev = 0.0
        for p, b, s_bins, v_vec in outcomes.values():
            ep = max(ep, *(abs(p[i] - ref_p[i]) for i in range(3)))
            eb = max(eb, abs(b - ref_b))
            es = max(es, *(abs(s_bins[i] - ref_sieve[i]) for i in range(5)))
            ev = max(ev, *(abs(v_vec[i] - ref_var[i]) for i in range(3)))

        return FiveModeCheck(
            policy_id=pid,
            tested_modes=tuple(outcomes.keys()),
            max_param_err=ep,
            max_intercept_err=eb,
            max_sieve_bin_err=es,
            max_var_err=ev,
            exact_match=max(ep, eb, es, ev) <= tol,
            ref_params=ref_p,
            ref_intercept=ref_b,
        )

    def verify_batch(
        self,
        snapshots: Sequence[KettleSnapshot],
        bounds: TimeBounds,
        policy_id: str | None = None,
    ) -> CrystalVerifyReport:
        pid = policy_id or self._vault.current_policy().policy_id
        pol = self._vault.load_policy(pid)
        tip = self._vault.latest_ckpt(pid)
        pack = self._intake.admit_snapshots(snapshots, bounds, policy_id=pid)
        scaled = self._scaler.scale_pack(pack, policy_id=pid)
        arb = self._arbiter.arbitrate_campaigns(
            scaled.samples, tip.params, tip.intercept, policy=pol, persist_records=False
        )
        pre = self._folder.fold_samples(scaled.samples, tip.params, tip.intercept, pid, lot_weights=arb.lot_weights)
        ep = self._accum.absorb_carry(self._accum.begin_epoch(pid), pre.carry)
        step = self._accum.finalize_step(ep, policy=pol)
        post = self._folder.fold_samples(
            scaled.samples, step.new_params, step.new_intercept, pid, lot_weights=arb.lot_weights
        )
        five = self.verify_five_modes(snapshots, bounds, policy_id=pid)
        gap = max(five.max_param_err, five.max_intercept_err, five.max_sieve_bin_err, five.max_var_err)
        return CrystalVerifyReport(
            policy_id=pid,
            active_kettles=pre.active_kettles,
            pre_mse=pre.weighted_mse,
            post_mse=post.weighted_mse,
            d50_mean=pre.d50_mean,
            fines_fraction=pre.fines_fraction,
            normalized_sieve_bins=pre.normalized_sieve_bins,
            quarantined_lots=arb.quarantined_lots,
            uniformity_safe=arb.uniformity_safe,
            five_mode_ok=five.exact_match,
            max_gap=gap,
        )

    def run_fault_suite(self, snapshots: Sequence[KettleSnapshot], bounds: TimeBounds) -> FaultCheckReport:
        five = self.verify_five_modes(snapshots, bounds)
        gap = max(five.max_param_err, five.max_intercept_err, five.max_sieve_bin_err, five.max_var_err)

        scratch = BatchVaultRepository(":memory:")
        try:
            pol1 = CrystalPolicyRev("probe-p1", 1, 0.0, 0.0, 0.0, (1.0, 1.0, 1.0))
            scratch.activate_policy(pol1)
            sc_in = MotherIntakeService(scratch)
            sc_sc = SieveScaleService(scratch)

            # 1e9 + delta rational variance precision check
            off_snaps = [
                KettleSnapshot(
                    snap_id=f"OFF-{i}",
                    kettle_code=f"K{i}",
                    event_ts=bounds.window_floor_ts + i,
                    supersat_ratio=1e9 + float(i + 1),
                    agitator_rpm=180.0,
                    mother_ph=2.45,
                    sieve_bins=(0.1, 0.2, 0.4, 0.2, 0.1),
                    d50_micron=165.0,
                    campaign_lot="camp-off",
                )
                for i in range(4)
            ]
            pk = sc_in.admit_snapshots(off_snaps, bounds, policy_id="probe-p1")
            scl = sc_sc.scale_pack(pk, policy_id="probe-p1")
            folded = self._folder.fold_samples(scl.samples, (0.0, 0.0, 0.0), 165.0, "probe-p1")
            off_var_err = abs(folded.feat_vars[0] - 1.25)

            clamped, _, app_norm, clipped = GranuleAccumService.clamp_grad_norm(
                (3e120, -4e120, 0.0, 1e-120),
                cap=18.0,
            )
            clip_ok = clipped and all(math.isfinite(x) for x in clamped) and abs(app_norm - 18.0) < 1e-9

            # Idempotent dedup + CAS optimistic lock + rollback
            base = scratch.latest_ckpt("probe-p1")
            dig1 = scratch.fingerprint_payload({"k": 1})
            c1 = scratch.seal_checkpoint(
                "dk-1", "probe-p1", base.ckpt_key, ("camp-good",), (-11.0, -8.0, 6.2), 166.0, 4, dig1, {"ok": True}
            )
            c1_dup = scratch.seal_checkpoint(
                "dk-1", "probe-p1", base.ckpt_key, ("camp-good",), (-11.0, -8.0, 6.2), 166.0, 4, dig1, {"ok": True}
            )
            idem_ok = c1.ckpt_key == c1_dup.ckpt_key

            cas_ok = False
            try:
                scratch.activate_policy(CrystalPolicyRev("probe-p2", 2, 1.2, 180.0, 2.5, (0.1, 30.0, 0.5)), expected_revision=9)
            except VaultLockConflict:
                cas_ok = True

            scratch.seal_checkpoint(
                "dk-2",
                "probe-p1",
                c1.ckpt_key,
                ("camp-fines-late",),
                (-99.0, -99.0, 99.0),
                50.0,
                8,
                scratch.fingerprint_payload({"k": 2}),
                {"ok": True},
            )
            ret = scratch.retract_campaign("camp-fines-late", note="fault-suite", policy_id="probe-p1")
            rb_ok = ret.restored_ckpt.ckpt_key == c1.ckpt_key and ret.restored_ckpt.params == c1.params
        finally:
            scratch.dispose()

        passed = five.exact_match and off_var_err < 1e-12 and clip_ok and idem_ok and cas_ok and rb_ok
        return FaultCheckReport(five.exact_match, gap, off_var_err, clip_ok, idem_ok, cas_ok, rb_ok, passed)

    def run_bench(self, total_snapshots: int = 1200, batch_count: int = 12) -> BenchSnapshot:
        if total_snapshots <= 0 or batch_count <= 0:
            raise ValueError("total_snapshots and batch_count must be positive")
        pid = self._vault.current_policy().policy_id
        bounds = TimeBounds(1765400000, 1765499999)
        synth = [
            KettleSnapshot(
                snap_id=f"SYN-{i:06d}",
                kettle_code=f"K{(i % 8) + 1:02d}",
                event_ts=1765400000 + i,
                supersat_ratio=1.24 + ((i % 9) - 4) * 0.015,
                agitator_rpm=180.0 + ((i % 7) - 3) * 5.0,
                mother_ph=2.45 + ((i % 5) - 2) * 0.05,
                sieve_bins=(0.10, 0.22, 0.40, 0.21, 0.07),
                d50_micron=165.0 + ((i % 11) - 5) * 2.0,
                vacant_tank=(i % 21 == 0),
                seeding_stage=(i % 13 == 0),
                campaign_lot=f"camp-{(i % batch_count):02d}",
            )
            for i in range(total_snapshots)
        ]
        stride = max(1, (total_snapshots + batch_count - 1) // batch_count)
        parts = self._intake.split_micro_batches(synth, stride)

        tracemalloc.start()
        t_start = time.perf_counter()
        lat_ms: list[float] = []
        epoch = self._accum.begin_epoch(pid)
        for part in parts:
            p0 = time.perf_counter()
            pk = self._intake.admit_snapshots(part, bounds, policy_id=pid)
            scl = self._scaler.scale_pack(pk, policy_id=pid)
            carry = self._folder.build_carry(scl.samples, epoch.base_params, epoch.base_intercept, pid)
            epoch = self._accum.absorb_carry(epoch, carry)
            lat_ms.append((time.perf_counter() - p0) * 1000.0)
        _ = self._accum.finalize_step(epoch)
        wall_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        lat_sorted = sorted(lat_ms)
        idx95 = min(len(lat_sorted) - 1, int(math.ceil(0.95 * len(lat_sorted))) - 1)
        sps = total_snapshots / (wall_ms / 1000.0) if wall_ms > 0 else 0.0
        return BenchSnapshot(
            total_snapshots=total_snapshots,
            batch_count=len(parts),
            wall_ms=round(wall_ms, 3),
            snapshots_per_sec=round(sps, 1),
            p95_ms=round(lat_sorted[idx95], 3),
            peak_kb=round(peak_b / 1024.0, 2),
        )
