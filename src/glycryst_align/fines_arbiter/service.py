from __future__ import annotations

import math
from typing import Sequence

from glycryst_align.batch_vault.contracts import CrystalPolicyRev
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.fines_arbiter.contracts import CampaignVerdict, FinesArbitrationReport
from glycryst_align.granule_accum.service import GranuleAccumService
from glycryst_align.sieve_scale.contracts import RationalKettleSample

SEEDING_FINES_CEIL = 0.40
SEEDING_ERR_CEIL = 42.0
UNIFORMITY_SAFE_MIN = 0.50


class FinesArbiterService:
    """Identifies fine-crystal nucleation bursts while preserving legitimate seeding ramp stages."""

    def __init__(self, vault: BatchVaultRepository) -> None:
        self._vault = vault

    def arbitrate_campaigns(
        self,
        samples: Sequence[RationalKettleSample],
        params: tuple[float, float, float],
        intercept: float,
        policy: CrystalPolicyRev | None = None,
        persist_records: bool = False,
    ) -> FinesArbitrationReport:
        pol = policy or self._vault.current_policy()
        live = [s for s in samples if s.weight_rational > 0]
        if not live:
            return FinesArbitrationReport(
                policy_id=pol.policy_id,
                verdicts=(),
                lot_weights={},
                quarantined_lots=(),
                downweighted_lots=(),
                seeding_protected_lots=(),
                uniformity_safe=True,
                healthy_lot_share=1.0,
            )

        buckets: dict[str, list[tuple[RationalKettleSample, float, float]]] = {}
        for item in live:
            if item.policy_id != pol.policy_id:
                raise ValueError(f"sample {item.snap_id} policy {item.policy_id} != {pol.policy_id}")
            fines = float(item.sieve_rationals[0])
            pred = GranuleAccumService.predict_d50(item.float_feats, params, intercept)
            d50_err = abs(pred - float(item.d50_rational))
            buckets.setdefault(item.campaign_lot, []).append((item, fines, d50_err))

        verdicts: list[CampaignVerdict] = []
        weights: dict[str, float] = {}
        quarantined: list[str] = []
        downweighted: list[str] = []
        seeding_ok: list[str] = []

        for lot in sorted(buckets):
            rows = buckets[lot]
            kettles = tuple(sorted({entry[0].kettle_code for entry in rows}))
            mean_fines = math.fsum(entry[1] for entry in rows) / len(rows)
            mean_err = math.fsum(entry[2] for entry in rows) / len(rows)
            seed_share = sum(1 for entry in rows if entry[0].seeding_stage) / len(rows)

            verdict, factor, code = self._judge_campaign(
                mean_fines=mean_fines,
                mean_err=mean_err,
                seed_share=seed_share,
                fines_lim=pol.fines_limit_pct,
                err_lim=pol.d50_residual_limit,
            )
            weights[lot] = factor
            if verdict == "QUARANTINE":
                quarantined.append(lot)
                if persist_records:
                    self._vault.save_quarantine(lot, ",".join(kettles), pol.policy_id, code, mean_fines, verdict)
            elif verdict == "DOWNWEIGHT":
                downweighted.append(lot)
                if persist_records:
                    self._vault.save_quarantine(lot, ",".join(kettles), pol.policy_id, code, mean_fines, verdict)
            elif verdict == "SEEDING_PROTECTED":
                seeding_ok.append(lot)

            verdicts.append(
                CampaignVerdict(
                    campaign_lot=lot,
                    kettle_codes=kettles,
                    kettle_count=len(rows),
                    mean_fines_ratio=round(mean_fines, 6),
                    mean_d50_err=round(mean_err, 6),
                    seeding_share=round(seed_share, 4),
                    weight_factor=factor,
                    verdict=verdict,
                    burst_code=code,
                )
            )

        kept = len(buckets) - len(quarantined)
        share = kept / len(buckets)
        return FinesArbitrationReport(
            policy_id=pol.policy_id,
            verdicts=tuple(verdicts),
            lot_weights=weights,
            quarantined_lots=tuple(quarantined),
            downweighted_lots=tuple(downweighted),
            seeding_protected_lots=tuple(seeding_ok),
            uniformity_safe=share >= UNIFORMITY_SAFE_MIN,
            healthy_lot_share=round(share, 4),
        )

    @staticmethod
    def _judge_campaign(
        mean_fines: float,
        mean_err: float,
        seed_share: float,
        fines_lim: float,
        err_lim: float,
    ) -> tuple[str, float, str]:
        if mean_fines <= fines_lim and mean_err <= err_lim:
            return "KEEP", 1.0, "UNIFORM_GROWTH"

        if seed_share >= 0.5 and mean_fines <= SEEDING_FINES_CEIL and mean_err <= SEEDING_ERR_CEIL:
            return "SEEDING_PROTECTED", 1.0, "SEEDING_RAMP_EXEMPT"

        if mean_fines >= fines_lim * 1.65 or mean_err >= err_lim * 2.1:
            return "QUARANTINE", 0.0, "FINES_NUCLEATION_BURST"

        fines_pen = fines_lim / max(mean_fines, fines_lim)
        err_pen = err_lim / max(mean_err, err_lim)
        factor = round(max(0.2, min(0.65, min(fines_pen, err_pen))), 4)
        return "DOWNWEIGHT", factor, "MODERATE_FINES_DRIFT"
