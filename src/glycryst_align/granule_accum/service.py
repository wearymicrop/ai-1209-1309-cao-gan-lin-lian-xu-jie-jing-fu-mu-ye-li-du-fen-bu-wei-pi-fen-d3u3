from __future__ import annotations

from fractions import Fraction
import math
from typing import Sequence

from glycryst_align.batch_vault.contracts import CrystalPolicyRev
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.granule_accum.contracts import (
    GranuleLedgerState,
    GranuleUpdateSummary,
    PolicyEpochError,
    PublishDecision,
)
from glycryst_align.kettle_fold.contracts import KettleFoldCarry
from glycryst_align.kettle_fold.service import KettleFoldService
from glycryst_align.sieve_scale.service import SieveScaleService


class GranuleAccumService:
    """Micro-batch D50 parameter accumulator with policy revision guard and scale-safe clipping."""

    def __init__(
        self,
        vault: BatchVaultRepository,
        folder: KettleFoldService | None = None,
    ) -> None:
        self._vault = vault
        self._folder = folder or KettleFoldService()

    def begin_epoch(self, policy_id: str | None = None) -> GranuleLedgerState:
        pol = self._vault.load_policy(policy_id) if policy_id is not None else self._vault.current_policy()
        ckpt = self._vault.latest_ckpt(pol.policy_id)
        return GranuleLedgerState(
            policy_id=pol.policy_id,
            revision_no=pol.revision_no,
            base_params=ckpt.params,
            base_intercept=ckpt.intercept,
            folded_batches=0,
            carry=None,
        )

    def ensure_policy_epoch(
        self,
        state: GranuleLedgerState,
        policy: CrystalPolicyRev,
    ) -> tuple[GranuleLedgerState, bool]:
        if state.policy_id == policy.policy_id and state.revision_no == policy.revision_no:
            return state, False
        return self.begin_epoch(policy.policy_id), True

    def absorb_carry(
        self,
        state: GranuleLedgerState,
        incoming: KettleFoldCarry,
    ) -> GranuleLedgerState:
        if incoming.policy_id != state.policy_id:
            raise PolicyEpochError(
                f"carry policy {incoming.policy_id} does not match epoch {state.policy_id}"
            )
        if incoming.empty():
            return state
        fused = incoming if state.carry is None else self._folder.fuse_two(state.carry, incoming)
        return GranuleLedgerState(
            policy_id=state.policy_id,
            revision_no=state.revision_no,
            base_params=state.base_params,
            base_intercept=state.base_intercept,
            folded_batches=state.folded_batches + 1,
            carry=fused,
        )

    def absorb_many(
        self,
        state: GranuleLedgerState,
        carries: Sequence[KettleFoldCarry],
    ) -> GranuleLedgerState:
        cur = state
        for item in carries:
            cur = self.absorb_carry(cur, item)
        return cur

    def finalize_step(
        self,
        state: GranuleLedgerState,
        policy: CrystalPolicyRev | None = None,
    ) -> GranuleUpdateSummary:
        pol = policy or self._vault.load_policy(state.policy_id)
        if pol.policy_id != state.policy_id or pol.revision_no != state.revision_no:
            raise PolicyEpochError(
                f"epoch mismatch: state={state.policy_id}@r{state.revision_no}, policy={pol.policy_id}@r{pol.revision_no}"
            )
        if state.carry is None or state.carry.empty():
            return GranuleUpdateSummary(
                policy_id=state.policy_id,
                revision_no=state.revision_no,
                old_params=state.base_params,
                old_intercept=state.base_intercept,
                new_params=state.base_params,
                new_intercept=state.base_intercept,
                raw_norm=0.0,
                clipped_norm=0.0,
                did_clip=False,
                active_kettles=0,
                total_weight=0.0,
                weighted_mse=0.0,
                campaign_lots=(),
            )

        metrics = self._folder.readout(state.carry)
        raw_g = (
            metrics.grad_params[0],
            metrics.grad_params[1],
            metrics.grad_params[2],
            metrics.grad_intercept,
        )
        clipped_g, raw_norm, app_norm, did_clip = self.clamp_grad_norm(raw_g, pol.grad_cap)

        step_q = SieveScaleService.to_quantized_fraction(pol.step_size)
        updated_p = tuple(
            float(
                SieveScaleService.to_quantized_fraction(state.base_params[i])
                - step_q * SieveScaleService.to_quantized_fraction(clipped_g[i])
            )
            for i in range(3)
        )
        updated_b = float(
            SieveScaleService.to_quantized_fraction(state.base_intercept)
            - step_q * SieveScaleService.to_quantized_fraction(clipped_g[3])
        )

        return GranuleUpdateSummary(
            policy_id=state.policy_id,
            revision_no=state.revision_no,
            old_params=state.base_params,
            old_intercept=state.base_intercept,
            new_params=(updated_p[0], updated_p[1], updated_p[2]),
            new_intercept=updated_b,
            raw_norm=raw_norm,
            clipped_norm=app_norm,
            did_clip=did_clip,
            active_kettles=metrics.active_kettles,
            total_weight=metrics.total_weight,
            weighted_mse=metrics.weighted_mse,
            campaign_lots=metrics.campaign_lots,
        )

    def plan_publish_gate(
        self,
        policy: CrystalPolicyRev,
        update: GranuleUpdateSummary,
    ) -> PublishDecision:
        """Decide whether this batch's D50 predictions may be published.

        Full-history recalculation is deliberately avoided: the verdict uses only
        the current batch's weighted residual deviation (O(1) per batch). A gate in
        CALIBRATING state requires at least `min_batches` consecutive calibration
        batches (calibrating only the first batch could miss drift) and a deviation
        within the policy's D50 residual limit before it publishes.
        """
        limit = float(policy.d50_residual_limit)
        gate = self._vault.read_publish_gate(policy.policy_id)
        if gate is None:
            return PublishDecision(policy.policy_id, "PUBLISHED", True, False, 0, 0, 0.0, limit, "gate_not_open")
        if gate.state == "PUBLISHED":
            return PublishDecision(
                policy.policy_id, "PUBLISHED", True, False,
                gate.seen_batches, gate.min_batches, gate.last_dev_um, limit, "already_published",
            )
        if update.active_kettles <= 0:
            return PublishDecision(
                policy.policy_id, "CALIBRATING", False, False,
                gate.seen_batches, gate.min_batches, gate.last_dev_um, limit, "no_active_kettles",
            )

        dev = math.sqrt(update.weighted_mse) if update.weighted_mse > 0.0 else 0.0
        seen = gate.seen_batches + 1
        if seen < gate.min_batches:
            ready, reason = False, "awaiting_calibration_batches"
        elif dev > limit:
            ready, reason = False, "deviation_above_limit"
        else:
            ready, reason = True, "calibration_converged"
        return PublishDecision(
            policy_id=policy.policy_id,
            state="PUBLISHED" if ready else "CALIBRATING",
            published=ready,
            gate_open=True,
            seen_batches=seen,
            min_batches=gate.min_batches,
            last_dev_um=dev,
            limit_um=limit,
            reason=reason,
        )

    def commit_publish_gate(self, decision: PublishDecision) -> None:
        """Persist a planned verdict and leave the publish/defer rationale in the trace log."""
        if not decision.gate_open:
            return
        self._vault.record_gate_verdict(
            policy_id=decision.policy_id,
            state=decision.state,
            seen_batches=decision.seen_batches,
            last_dev_um=decision.last_dev_um,
            rationale={
                "reason": decision.reason,
                "seen_batches": decision.seen_batches,
                "min_batches": decision.min_batches,
                "last_dev_um": round(decision.last_dev_um, 6),
                "limit_um": decision.limit_um,
            },
        )

    @staticmethod
    def clamp_grad_norm(
        grad_vec: tuple[float, ...],
        cap: float,
    ) -> tuple[tuple[float, ...], float, float, bool]:
        if cap <= 0.0:
            raise ValueError("grad_cap must be positive")
        hi = max((abs(v) for v in grad_vec), default=0.0)
        if hi == 0.0 or not math.isfinite(hi):
            return tuple(0.0 for _ in grad_vec), 0.0, 0.0, False

        normed = tuple(v / hi for v in grad_vec)
        unit_mag = math.hypot(*normed)
        total_mag = float("inf") if hi > 1e150 else hi * unit_mag
        if total_mag <= cap:
            return tuple(grad_vec), total_mag, total_mag, False

        gain = cap / unit_mag
        clamped = tuple(c * gain for c in normed)
        return clamped, total_mag, cap, True

    @staticmethod
    def predict_d50(
        float_feats: tuple[float, float, float],
        params: tuple[float, float, float],
        intercept: float,
    ) -> float:
        return math.fsum(
            [
                intercept,
                params[0] * float_feats[0],
                params[1] * float_feats[1],
                params[2] * float_feats[2],
            ]
        )
