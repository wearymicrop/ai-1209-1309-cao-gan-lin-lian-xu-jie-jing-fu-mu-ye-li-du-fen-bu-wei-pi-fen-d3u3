from __future__ import annotations

from fractions import Fraction
import math
from typing import Mapping, Sequence

from glycryst_align.kettle_fold.contracts import (
    FoldedPsdMetrics,
    KettleFoldCarry,
    RationalMoment,
)
from glycryst_align.sieve_scale.contracts import RationalKettleSample
from glycryst_align.sieve_scale.service import SieveScaleService

GAIN_DENOM = 10_000


class KettleFoldService:
    """Exact Fraction rational sieve histogram folding and permutation-invariant moment fusion."""

    def fold_samples(
        self,
        samples: Sequence[RationalKettleSample],
        params: tuple[float, float, float],
        intercept: float,
        policy_id: str,
        lot_weights: Mapping[str, float] | None = None,
    ) -> FoldedPsdMetrics:
        carry = self.build_carry(samples, params, intercept, policy_id, lot_weights=lot_weights)
        return self.readout(carry)

    def build_carry(
        self,
        samples: Sequence[RationalKettleSample],
        params: tuple[float, float, float],
        intercept: float,
        policy_id: str,
        lot_weights: Mapping[str, float] | None = None,
    ) -> KettleFoldCarry:
        p_rat = tuple(SieveScaleService.to_quantized_fraction(v) for v in params)
        b_rat = SieveScaleService.to_quantized_fraction(intercept)

        filtered: list[tuple[RationalKettleSample, Fraction]] = []
        for item in samples:
            if item.weight_rational <= 0:
                continue
            if item.policy_id != policy_id:
                raise ValueError(f"sample {item.snap_id} policy {item.policy_id} != {policy_id}")
            mult_f = lot_weights.get(item.campaign_lot, 1.0) if lot_weights is not None else 1.0
            mult_q = Fraction(round(mult_f * GAIN_DENOM), GAIN_DENOM)
            eff_w = item.weight_rational * mult_q
            if eff_w > 0:
                filtered.append((item, eff_w))

        if not filtered:
            return self.empty_carry(policy_id)

        filtered.sort(key=lambda pair: (pair[0].snap_id, pair[0].campaign_lot, pair[0].kettle_code))
        w_total = sum((w for _, w in filtered), Fraction(0))
        lots = tuple(sorted({pair[0].campaign_lot for pair in filtered}))

        sieve_sums = [Fraction(0)] * 5
        for item, w in filtered:
            for b_idx in range(5):
                sieve_sums[b_idx] += w * item.sieve_rationals[b_idx]

        feat_moments = tuple(
            self._moment_from_pairs([(item.scaled_feats[ax], w) for item, w in filtered], w_total)
            for ax in range(3)
        )
        d50_moment = self._moment_from_pairs([(item.d50_rational, w) for item, w in filtered], w_total)

        g_acc = [Fraction(0), Fraction(0), Fraction(0)]
        gb_acc = Fraction(0)
        sq_acc = Fraction(0)

        for item, w in filtered:
            x0, x1, x2 = item.scaled_feats
            pred = b_rat + p_rat[0] * x0 + p_rat[1] * x1 + p_rat[2] * x2
            residual = pred - item.d50_rational
            coeff = 2 * w * residual
            g_acc[0] += coeff * x0
            g_acc[1] += coeff * x1
            g_acc[2] += coeff * x2
            gb_acc += coeff
            sq_acc += w * residual * residual

        return KettleFoldCarry(
            policy_id=policy_id,
            campaign_lots=lots,
            active_kettles=len(filtered),
            total_weight=w_total,
            sieve_mass_sums=(sieve_sums[0], sieve_sums[1], sieve_sums[2], sieve_sums[3], sieve_sums[4]),
            feat_moments=(feat_moments[0], feat_moments[1], feat_moments[2]),
            d50_moment=d50_moment,
            grad_num_vec=(g_acc[0], g_acc[1], g_acc[2]),
            intercept_grad_num=gb_acc,
            sq_residual_num=sq_acc,
        )

    def merge_carries(self, carries: Sequence[KettleFoldCarry]) -> KettleFoldCarry:
        non_empty = [c for c in carries if not c.empty()]
        if not non_empty:
            if carries:
                return self.empty_carry(carries[0].policy_id)
            raise ValueError("cannot merge empty carry sequence")
        acc = non_empty[0]
        for nxt in non_empty[1:]:
            acc = self.fuse_two(acc, nxt)
        return acc

    def fuse_two(self, a: KettleFoldCarry, b: KettleFoldCarry) -> KettleFoldCarry:
        if a.policy_id != b.policy_id:
            raise ValueError(f"policy mismatch during fusion: {a.policy_id} vs {b.policy_id}")
        if a.empty():
            return b
        if b.empty():
            return a

        sieve_fused = tuple(a.sieve_mass_sums[i] + b.sieve_mass_sums[i] for i in range(5))
        feat_fused = tuple(self._fuse_moments(a.feat_moments[i], b.feat_moments[i]) for i in range(3))
        d50_fused = self._fuse_moments(a.d50_moment, b.d50_moment)
        grad_fused = tuple(a.grad_num_vec[i] + b.grad_num_vec[i] for i in range(3))

        return KettleFoldCarry(
            policy_id=a.policy_id,
            campaign_lots=tuple(sorted(set(a.campaign_lots) | set(b.campaign_lots))),
            active_kettles=a.active_kettles + b.active_kettles,
            total_weight=a.total_weight + b.total_weight,
            sieve_mass_sums=(sieve_fused[0], sieve_fused[1], sieve_fused[2], sieve_fused[3], sieve_fused[4]),
            feat_moments=(feat_fused[0], feat_fused[1], feat_fused[2]),
            d50_moment=d50_fused,
            grad_num_vec=(grad_fused[0], grad_fused[1], grad_fused[2]),
            intercept_grad_num=a.intercept_grad_num + b.intercept_grad_num,
            sq_residual_num=a.sq_residual_num + b.sq_residual_num,
        )

    def readout(self, carry: KettleFoldCarry) -> FoldedPsdMetrics:
        if carry.empty():
            return FoldedPsdMetrics(
                policy_id=carry.policy_id,
                campaign_lots=(),
                active_kettles=0,
                total_weight=0.0,
                normalized_sieve_bins=(0.0, 0.0, 0.0, 0.0, 0.0),
                fines_fraction=0.0,
                feat_means=(0.0, 0.0, 0.0),
                feat_vars=(0.0, 0.0, 0.0),
                d50_mean=0.0,
                d50_var=0.0,
                grad_params=(0.0, 0.0, 0.0),
                grad_intercept=0.0,
                weighted_mse=0.0,
                carry=carry,
            )

        sieve_tot = sum(carry.sieve_mass_sums, Fraction(0))
        norm_bins = (
            tuple(self._to_float(b / sieve_tot) for b in carry.sieve_mass_sums)
            if sieve_tot > 0
            else (0.0, 0.0, 0.0, 0.0, 0.0)
        )
        f_means: list[float] = []
        f_vars: list[float] = []
        for m in carry.feat_moments:
            mu, vr = self._extract_moment(m)
            f_means.append(self._to_float(mu))
            f_vars.append(max(0.0, self._to_float(vr)))
        d50_mu, d50_vr = self._extract_moment(carry.d50_moment)

        w = carry.total_weight
        g_params = tuple(self._to_float(carry.grad_num_vec[i] / w) for i in range(3))
        g_int = self._to_float(carry.intercept_grad_num / w)
        mse = max(0.0, self._to_float(carry.sq_residual_num / w))

        return FoldedPsdMetrics(
            policy_id=carry.policy_id,
            campaign_lots=carry.campaign_lots,
            active_kettles=carry.active_kettles,
            total_weight=self._to_float(w),
            normalized_sieve_bins=(norm_bins[0], norm_bins[1], norm_bins[2], norm_bins[3], norm_bins[4]),
            fines_fraction=norm_bins[0],
            feat_means=(f_means[0], f_means[1], f_means[2]),
            feat_vars=(f_vars[0], f_vars[1], f_vars[2]),
            d50_mean=self._to_float(d50_mu),
            d50_var=max(0.0, self._to_float(d50_vr)),
            grad_params=(g_params[0], g_params[1], g_params[2]),
            grad_intercept=g_int,
            weighted_mse=mse,
            carry=carry,
        )

    @staticmethod
    def _moment_from_pairs(pairs: Sequence[tuple[Fraction, Fraction]], w_total: Fraction) -> RationalMoment:
        anchor = min(val for val, _ in pairs)
        s1 = Fraction(0)
        s2 = Fraction(0)
        for val, w in pairs:
            diff = val - anchor
            s1 += w * diff
            s2 += w * diff * diff
        return RationalMoment(w_total, anchor, s1, s2)

    @staticmethod
    def _fuse_moments(m1: RationalMoment, m2: RationalMoment) -> RationalMoment:
        if m1.w_sum == 0:
            return m2
        if m2.w_sum == 0:
            return m1
        base = m1.anchor if m1.anchor <= m2.anchor else m2.anchor
        d1 = m1.anchor - base
        d2 = m2.anchor - base
        s1_new = (m1.s1 + m1.w_sum * d1) + (m2.s1 + m2.w_sum * d2)
        s2_new = (
            (m1.s2 + 2 * d1 * m1.s1 + m1.w_sum * d1 * d1)
            + (m2.s2 + 2 * d2 * m2.s1 + m2.w_sum * d2 * d2)
        )
        return RationalMoment(m1.w_sum + m2.w_sum, base, s1_new, s2_new)

    @staticmethod
    def _extract_moment(m: RationalMoment) -> tuple[Fraction, Fraction]:
        if m.w_sum == 0:
            return Fraction(0), Fraction(0)
        shift_mean = m.s1 / m.w_sum
        mean = m.anchor + shift_mean
        var = (m.s2 / m.w_sum) - (shift_mean * shift_mean)
        return mean, (var if var > 0 else Fraction(0))

    @staticmethod
    def empty_carry(policy_id: str) -> KettleFoldCarry:
        zm = RationalMoment(Fraction(0), Fraction(0), Fraction(0), Fraction(0))
        z5 = (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0))
        return KettleFoldCarry(
            policy_id=policy_id,
            campaign_lots=(),
            active_kettles=0,
            total_weight=Fraction(0),
            sieve_mass_sums=z5,
            feat_moments=(zm, zm, zm),
            d50_moment=zm,
            grad_num_vec=(Fraction(0), Fraction(0), Fraction(0)),
            intercept_grad_num=Fraction(0),
            sq_residual_num=Fraction(0),
        )

    @staticmethod
    def _to_float(q: Fraction) -> float:
        if q == 0:
            return 0.0
        try:
            f = float(q)
        except OverflowError:
            return 1e300 if q > 0 else -1e300
        return f if math.isfinite(f) else 0.0
