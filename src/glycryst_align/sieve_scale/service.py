from __future__ import annotations

from fractions import Fraction
import math
from typing import Sequence

from glycryst_align.batch_vault.contracts import CrystalPolicyRev
from glycryst_align.batch_vault.service import BatchVaultRepository
from glycryst_align.mother_intake.contracts import AdmittedKettleRow, IntakeBatchPack
from glycryst_align.sieve_scale.contracts import RationalKettleSample, SieveScaleBatch

QUANT_DENOM = 1_000_000
ZERO_RATIONAL_BINS = (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0))


class SieveScaleService:
    """Versioned rational feature scaling with zero-variance and extreme-magnitude guards."""

    def __init__(self, vault: BatchVaultRepository) -> None:
        self._vault = vault

    def scale_pack(
        self,
        pack: IntakeBatchPack,
        policy_id: str | None = None,
        override_widths: tuple[float, float, float] | None = None,
    ) -> SieveScaleBatch:
        pid = policy_id or pack.policy_id
        pol = self._vault.load_policy(pid)
        if pack.policy_id != pol.policy_id:
            raise ValueError(f"pack policy {pack.policy_id} does not match target policy {pol.policy_id}")
        return self.scale_rows(pack.rows, pol, override_widths=override_widths)

    def scale_rows(
        self,
        rows: Sequence[AdmittedKettleRow],
        pol: CrystalPolicyRev,
        override_widths: tuple[float, float, float] | None = None,
    ) -> SieveScaleBatch:
        widths = override_widths if override_widths is not None else pol.scale_widths
        centers = (
            self.to_quantized_fraction(pol.supersat_center),
            self.to_quantized_fraction(pol.rpm_center),
            self.to_quantized_fraction(pol.ph_center),
        )

        zero_ch: list[int] = []
        width_fracs: list[Fraction] = []
        eff_widths: list[float] = []
        for idx, w in enumerate(widths):
            if not math.isfinite(w) or abs(w) <= pol.zero_spread_floor:
                zero_ch.append(idx)
                width_fracs.append(Fraction(0))
                eff_widths.append(0.0)
            else:
                width_fracs.append(self.to_quantized_fraction(abs(w)))
                eff_widths.append(abs(float(w)))

        scaled_list: list[RationalKettleSample] = []
        active_n = 0
        masked_n = 0
        extreme_n = 0

        for row in rows:
            if row.policy_id != pol.policy_id:
                raise ValueError(f"row {row.snap_id} policy {row.policy_id} != {pol.policy_id}")
            if row.mass_weight_micro <= 0:
                masked_n += 1
                scaled_list.append(self._zero_sample(row, pol.policy_id))
                continue

            active_n += 1
            raw_tuple = (row.supersat_ratio, row.agitator_rpm, row.mother_ph)
            f_rats: list[Fraction] = []
            f_flts: list[float] = []
            hit_extreme = False

            for idx in range(3):
                wf = width_fracs[idx]
                if wf == 0:
                    f_rats.append(Fraction(0))
                    f_flts.append(0.0)
                    continue
                val = raw_tuple[idx]
                if abs(val) >= 1e30 or (val != 0.0 and abs(val) <= 1e-30):
                    hit_extreme = True
                val_q = self.to_quantized_fraction(val)
                scaled_q = self._quantize_quotient(val_q - centers[idx], wf)
                f_rats.append(scaled_q)
                f_flts.append(self.fraction_to_safe_float(scaled_q))

            if hit_extreme:
                extreme_n += 1

            sieve_q = tuple(Fraction(round(b * QUANT_DENOM), QUANT_DENOM) for b in row.sieve_bins)
            d50_q = self.to_quantized_fraction(row.d50_micron)
            w_q = Fraction(row.mass_weight_micro, QUANT_DENOM)
            scaled_list.append(
                RationalKettleSample(
                    snap_id=row.snap_id,
                    kettle_code=row.kettle_code,
                    campaign_lot=row.campaign_lot,
                    policy_id=pol.policy_id,
                    scaled_feats=(f_rats[0], f_rats[1], f_rats[2]),
                    float_feats=(f_flts[0], f_flts[1], f_flts[2]),
                    sieve_rationals=(sieve_q[0], sieve_q[1], sieve_q[2], sieve_q[3], sieve_q[4]),
                    d50_rational=d50_q,
                    weight_rational=w_q,
                    seeding_stage=row.seeding_stage,
                    guarded_flag=bool(zero_ch) or hit_extreme,
                )
            )

        return SieveScaleBatch(
            policy_id=pol.policy_id,
            samples=tuple(scaled_list),
            active_total=active_n,
            masked_total=masked_n,
            zero_spread_channels=tuple(zero_ch),
            extreme_scaled_total=extreme_n,
            active_widths=(eff_widths[0], eff_widths[1], eff_widths[2]),
        )

    @staticmethod
    def rebase_params(
        params: tuple[float, float, float],
        intercept: float,
        old_centers: tuple[float, float, float],
        old_widths: tuple[float, float, float],
        new_centers: tuple[float, float, float],
        new_widths: tuple[float, float, float],
        zero_spread_floor: float = 1e-12,
    ) -> tuple[tuple[float, float, float], float, tuple[str, str, str]]:
        """Analytically convert D50 model weights across a same-version scale change.

        With x_i = (raw_i - c_i) / w_i and x'_i = (raw_i - c'_i) / w'_i, prediction
        continuity (b + p·x == b' + p'·x' for every raw input) requires
        p'_i = p_i * w'_i / w_i and b' = b + Σ p_i (c'_i - c_i) / w_i. Old weights are
        therefore never carried over verbatim: channels whose old or new width is
        degenerate (non-finite or below the zero-spread floor) are reset to zero and
        flagged, since their old weight carries no usable information.
        """
        out_params: list[float] = []
        flags: list[str] = []
        shift = Fraction(0)
        for idx in range(3):
            old_w = old_widths[idx]
            new_w = new_widths[idx]
            old_live = math.isfinite(old_w) and abs(old_w) > zero_spread_floor
            new_live = math.isfinite(new_w) and abs(new_w) > zero_spread_floor
            p_q = SieveScaleService.to_quantized_fraction(params[idx])
            if old_live:
                old_wq = SieveScaleService.to_quantized_fraction(abs(old_w))
                c_old = SieveScaleService.to_quantized_fraction(old_centers[idx])
                c_new = SieveScaleService.to_quantized_fraction(new_centers[idx])
                shift += p_q * (c_new - c_old) / old_wq
            else:
                old_wq = Fraction(0)
            if old_live and new_live:
                new_wq = SieveScaleService.to_quantized_fraction(abs(new_w))
                rebased = p_q * new_wq / old_wq
                out_params.append(SieveScaleService.fraction_to_safe_float(rebased))
                flags.append("converted")
            elif not old_live and new_live:
                out_params.append(0.0)
                flags.append("reset_dead_old_channel")
            elif old_live and not new_live:
                out_params.append(0.0)
                flags.append("masked_dead_new_channel")
            else:
                out_params.append(0.0)
                flags.append("dead_both_channels")
        b_q = SieveScaleService.to_quantized_fraction(intercept)
        new_intercept = SieveScaleService.fraction_to_safe_float(b_q + shift)
        return (
            (out_params[0], out_params[1], out_params[2]),
            new_intercept,
            (flags[0], flags[1], flags[2]),
        )

    @staticmethod
    def to_quantized_fraction(value: float) -> Fraction:
        if value == 0.0:
            return Fraction(0)
        mag = abs(value)
        if mag >= 1e7 or mag <= 1e-7:
            return Fraction(value)
        return Fraction(round(value * QUANT_DENOM), QUANT_DENOM)

    @staticmethod
    def _quantize_quotient(num_diff: Fraction, denom: Fraction) -> Fraction:
        q = num_diff / denom
        if q == 0:
            return Fraction(0)
        abs_q = abs(q)
        if abs_q >= Fraction(10**12) or abs_q <= Fraction(1, 10**12):
            return q
        scaled_int = round(q * QUANT_DENOM)
        return Fraction(scaled_int, QUANT_DENOM)

    @staticmethod
    def fraction_to_safe_float(val: Fraction) -> float:
        if val == 0:
            return 0.0
        try:
            out = float(val)
        except OverflowError:
            return 1e300 if val > 0 else -1e300
        return out if math.isfinite(out) else 0.0

    @staticmethod
    def _zero_sample(row: AdmittedKettleRow, policy_id: str) -> RationalKettleSample:
        return RationalKettleSample(
            snap_id=row.snap_id,
            kettle_code=row.kettle_code,
            campaign_lot=row.campaign_lot,
            policy_id=policy_id,
            scaled_feats=(Fraction(0), Fraction(0), Fraction(0)),
            float_feats=(0.0, 0.0, 0.0),
            sieve_rationals=ZERO_RATIONAL_BINS,
            d50_rational=Fraction(0),
            weight_rational=Fraction(0),
            seeding_stage=False,
            guarded_flag=False,
        )
