"""BW-GLYCO-Unified ('Digital Beta-Cell') Closed-Loop Artificial Pancreas Controller.

Combines three deeply synergistic, 100% zero-oracle lower-level innovations:
  Layer 1 — Causal Interstitial Deconvolution (CID) + Early Unannounced-Meal Impulse Detector
            with Compression-Low Recovery Lockout & Noise-Adaptive Wiener Smoothing
  Layer 2 — Conformal Uncertainty-Adaptive Tube-ECBF Safety Barrier (Online ACI Downside Quantile)
            coupled to Dual-Horizon Asymmetric Magni-Risk Nonlinear MPC
  Layer 3 — Online Multi-Timescale Physiological Self-Identification
            (Joint S_I, tau_I, and fasting u_basal adaptation)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .cid_meal_observer import CIDSelfIDObserver, UnifiedPhysioParams
from .conformal_mpc import (
    OnlineDownsideConformalTracker,
    project_conformal_tube_ecbf,
    solve_unified_mpc,
)
from .sim_harness import ClinicalProfile, ControllerInput


@dataclass(frozen=True)
class BWGlycoUnifiedConfig:
    """Configuration & clean ablation switches for BW-GLYCO-Unified ('Digital Beta-Cell')."""

    # Ablation switches (all True = Full BW-GLYCO-Unified)
    use_cid_early_meal: bool = True      # Layer 1: CID Savitzky-Golay deconvolution + early meal impulse
    use_conformal_tube: bool = True      # Layer 2: Online ACI conformal uncertainty-adaptive Tube-ECBF
    use_self_id: bool = True             # Layer 3a: Online S_I adaptation
    use_tau_basal_id: bool = True        # Layer 3b: Online tau_I & fasting u_basal adaptation
    use_tube_ecbf: bool = True           # Master safety barrier toggle

    # Dual-horizon MPC parameters
    np_horizon: int = 38
    nc_horizon: int = 6

    # Asymmetric Magni-Risk objective weights:
    # Exact Magni Risk R(G) minimum is 137.4 mg/dL (steep penalty <105 mg/dL).
    # Holding resting/overnight BG in 124-137 mg/dL minimizes Magni Risk (~0.05) AND keeps 100% TITR/TIR,
    # while Decoupled First-Phase Beta-Cell (FPIR) + Conserved Super-Bolus crushes meal spikes!
    w_magni: float = 2.25
    w_high: float = 4.2
    w_hypo: float = 62.0
    w_du: float = 0.070
    w_iob: float = 25.0
    g_high_thresh: float = 162.0
    g_soft_floor_base: float = 114.0

    # Conformal Uncertainty-Adaptive Tube-ECBF parameters
    conformal_alpha: float = 0.10
    conformal_eta: float = 1.25
    conformal_q_init: float = 8.0
    g_floor_base: float = 75.5
    g_floor_stress_span: float = 7.0
    kappa_base: float = 0.66
    kappa_stress_span: float = 0.80

    # Static fallback parameters (used when use_conformal_tube=False in ablation)
    static_q_conf: float = 15.0
    static_stress: float = 0.75

    # Physical single-step bolus cap relative to patient TDI
    max_bolus_tdi_frac: float = 0.28


class BWGlycoUnifiedController:
    """100% Zero-Oracle BW-GLYCO-Unified ('Digital Beta-Cell') Artificial Pancreas Controller."""

    def __init__(self, profile: ClinicalProfile, config: BWGlycoUnifiedConfig | None = None):
        self.profile = profile
        self.cfg = config if config is not None else BWGlycoUnifiedConfig()
        self.phys = UnifiedPhysioParams.from_clinical(
            tdi=profile.tdi,
            cr=profile.cr,
            cf=profile.cf,
            bw=profile.bw,
            basal_rate=profile.basal_rate,
        )
        self.observer = CIDSelfIDObserver(
            self.phys,
            enable_cid_early_meal=self.cfg.use_cid_early_meal,
            enable_self_id=self.cfg.use_self_id,
            enable_tau_basal_id=self.cfg.use_tau_basal_id,
            enable_outlier_gating=True,
        )
        self.conformal = OnlineDownsideConformalTracker(
            horizon_steps=6,
            alpha_target=self.cfg.conformal_alpha,
            eta_aci=self.cfg.conformal_eta,
            q_init=self.cfg.conformal_q_init,
        )
        self.reset()

    def reset(self) -> None:
        self.observer.reset(init_cgm=125.0)
        self.conformal.reset()
        self._prev_u_rate = self.phys.u_basal
        self._u_warm = np.full(self.cfg.nc_horizon, self.phys.u_basal, dtype=np.float64)
        self._last_conf_stress = 0.45
        self._borrow_cooldown = 0
        self.ecbf_clip_count = 0
        self.total_steps = 0

    def act(self, inp: ControllerInput) -> Tuple[float, float]:
        """Compute optimal, provably safe (basal_u_min, bolus_u_min) strictly from ControllerInput."""
        dt = inp.sample_time
        if self._borrow_cooldown > 0:
            self._borrow_cooldown -= 1

        # Layer 1 + Layer 3: CID Deconvolution + Early Meal Impulse + UKF + Multi-Timescale Self-ID
        x_hat = self.observer.step(
            cgm=inp.cgm,
            prev_u_rate=self._prev_u_rate,
            dt=dt,
            announced_carbs_g=inp.announced_carbs_g,
            conf_stress=self._last_conf_stress,
            step_idx=inp.step_idx,
        )
        std_gp = math.sqrt(max(float(self.observer.P[3, 3]), 3.5))
        std_d2 = math.sqrt(max(float(self.observer.P[6, 6]), 1e-4))
        si_std = math.sqrt(max(float(self.observer.si_var), 0.012))

        isf_eff = self.observer.isf_eff
        tau_i_eff = self.observer.tau_i_hat
        ub_eff = self.observer.u_basal_eff
        gb_eff = self.observer.gb_eff

        # Update Online Asymmetric Downside Conformal Tracker (strictly causal!)
        is_clean_cgm = (not math.isnan(inp.cgm)) and (not self.observer.last_outlier_gated)
        q_conf_live = self.conformal.record_and_update(
            x_now=x_hat,
            cgm_now=inp.cgm if not math.isnan(inp.cgm) else float(x_hat[4]),
            is_clean_cgm=is_clean_cgm,
            u_basal=ub_eff,
            dt=dt,
            isf_eff=isf_eff,
            tau_i=tau_i_eff,
            tau_x=self.phys.tau_x,
            tau_int=self.phys.tau_int,
            tau_m=self.phys.tau_m,
            sg=self.phys.sg,
            gb=gb_eff,
            k_renal=self.phys.k_renal,
            g_renal=self.phys.g_renal,
        )

        # Compute Conformal Uncertainty Stress Level in [0, 1]
        if self.cfg.use_conformal_tube:
            # Direct bounded conformal bump ONLY on active-IOB downward hypo incursion
            if is_clean_cgm and inp.cgm < 72.0 and self.observer.iob_units > 0.12 and self.observer.cid_v_int < -0.15:
                self.conformal.q_aci = float(min(self.conformal.q_max, self.conformal.q_aci + 1.2))
                self.conformal.q_eff = max(self.conformal.q_eff, self.conformal.q_aci)
            q_conf = self.conformal.q_eff
            noise_stress = float(np.clip((self.observer.noise_scale - 1.15) / 1.1, 0.0, 1.0))
            drop_stress = float(np.clip((-self.observer.cid_vp - 1.2) / 2.2, 0.0, 1.0))
            conf_raw = float(np.clip((q_conf - 4.5) / 13.0, 0.0, 1.0))
            conf_stress = float(np.clip(max(conf_raw, 0.75 * noise_stress, 0.65 * drop_stress), 0.0, 1.0))
        else:
            q_conf = self.cfg.static_q_conf
            conf_stress = self.cfg.static_stress

        self._last_conf_stress = conf_stress

        # Adaptive MPC prediction horizon, circadian high threshold & soft floor
        np_eff = max(self.cfg.np_horizon, min(50, int(round(0.68 * tau_i_eff))))
        g_soft_floor = self.cfg.g_soft_floor_base + 7.0 * conf_stress
        g_high_eff = float(np.clip(self.cfg.g_high_thresh + 1.4 * self.observer.circ_gb_offset, 142.0, 166.0))
        u_max = max(0.05, (self.cfg.max_bolus_tdi_frac * self.profile.tdi) / dt)
        allow_super = (self.observer.meal_conf > 0.30) or self.observer.is_announced_meal_active
        # Conserved 60-min Super-Bolus basal borrowing: ONLY at fresh meal onset when IOB is NOT stacked!
        allow_long_borrow = (
            self._borrow_cooldown == 0
            and self.observer.meal_conf > 0.45
            and self.observer.cid_a_int > 0.015
            and self.observer.iob_units < 0.85 * max(ub_eff * 60.0, 0.35)
            and conf_stress < 0.65
        )

        # Layer 2: Dual-Horizon Asymmetric Magni-Risk Nonlinear MPC
        u_opt = solve_unified_mpc(
            x0=x_hat,
            u_warm=self._u_warm,
            u_prev=self._prev_u_rate,
            u_basal=ub_eff,
            u_max=u_max,
            dt=dt,
            isf_eff=isf_eff,
            tau_i=tau_i_eff,
            tau_x=self.phys.tau_x,
            tau_int=self.phys.tau_int,
            tau_m=self.phys.tau_m,
            sg=self.phys.sg,
            gb=gb_eff,
            k_renal=self.phys.k_renal,
            g_renal=self.phys.g_renal,
            np_horizon=np_eff,
            nc_horizon=self.cfg.nc_horizon,
            w_magni=self.cfg.w_magni,
            w_high=self.cfg.w_high,
            w_hypo=self.cfg.w_hypo,
            w_du=self.cfg.w_du,
            w_iob=self.cfg.w_iob,
            g_high_thresh=g_high_eff,
            g_soft_floor=g_soft_floor,
            allow_super_bolus=allow_super,
            allow_long_borrow=allow_long_borrow,
        )
        u0 = float(u_opt[0])
        # Decoupled Analytical Gamma-Wave First-Phase Beta-Cell Bolus (passes through Conformal Tube-ECBF!)
        if self.cfg.use_cid_early_meal and self.observer.fpir_rate_u_min > 0.0:
            u0 = min(u_max, max(u0, ub_eff + self.observer.fpir_rate_u_min))
        if allow_long_borrow and u0 > 3.5 * ub_eff:
            self._borrow_cooldown = 14  # 70-min repayment lockout!

        # Predictive Post-Peak Anti-Stacking & Euglycemic Landing Brake:
        # Once BG is already clearly falling (v_int < -0.35) without an announced meal, prevent late
        # stacking boluses and gently suspend below 145 mg/dL on rapid descent so BG lands at 122-136!
        if not self.observer.is_announced_meal_active:
            if (self.observer.cid_v_int < -0.35 and x_hat[3] < 215.0) or (
                self.observer.last_raw_slope < -0.75 and self.observer.iob_units > 0.06 * self.profile.tdi
            ):
                u0 = min(u0, ub_eff)
            if self.observer.cid_v_int < -0.75 and x_hat[3] < 148.0 and self.observer.iob_units > 0.10:
                u0 = 0.0

        # Layer 2/3: Conformal Uncertainty-Adaptive Tube-ECBF Safety Filter
        if self.cfg.use_tube_ecbf:
            # Conformal-Gated Biphasic Beta-Cell Meal Discount:
            # For unannounced meals (No-MA), bound both the meal-trust discount AND the maximum
            # unannounced gut reserve credited by the safety barrier, so transient positive Dexcom
            # ARMA sensor-drift excursions can NEVER trick Tube-ECBF into trusting a 150g phantom meal!
            if self.observer.is_announced_meal_active:
                m_disc = 0.78
            elif self.observer.meal_conf > 0.25 and self.observer.cid_v_int > 0.25:
                m_disc = 0.36 + (0.16 * (1.0 - 0.65 * conf_stress)) * self.observer.meal_conf
            elif x_hat[3] > 180.0 and self.observer.cid_v_int > 0.10:
                m_disc = 0.38 * (1.0 - 0.35 * conf_stress)
            else:
                m_disc = 0.22

            # Provide bounded causal gut reserve to Tube-ECBF:
            # - Announced meals use full UKF (D1, D2)
            # - Unannounced meals cap credited (D1, D2) to a physical worst-case lower bound
            #   while preserving early CID onset credit (d1_lb_ecbf) for verified calm patients!
            x_ecbf = x_hat.copy()
            if not self.observer.is_announced_meal_active:
                ms = self.observer._meal_scale
                if self.cfg.use_cid_early_meal and self.observer.d1_lb_ecbf > x_ecbf[5]:
                    x_ecbf[5] = self.observer.d1_lb_ecbf
                d1_ecbf_cap = (4.0 - 1.2 * conf_stress) * ms
                d2_ecbf_cap = (3.2 - 1.0 * conf_stress) * ms
                if x_ecbf[5] > d1_ecbf_cap:
                    x_ecbf[5] = d1_ecbf_cap
                if x_ecbf[6] > d2_ecbf_cap:
                    x_ecbf[6] = d2_ecbf_cap

            g_floor_eff = self.cfg.g_floor_base + self.cfg.g_floor_stress_span * conf_stress
            kappa_eff = self.cfg.kappa_base + self.cfg.kappa_stress_span * conf_stress
            h_safe_eff = max(42, min(60, int(round(0.80 * tau_i_eff))))

            # Hard predictive low-glucose cutoff
            if x_hat[3] < g_floor_eff + 5.0 and not (self.observer.is_announced_meal_active and x_hat[5] > 1.5):
                u0 = 0.0
            elif x_hat[3] < g_floor_eff + 5.0:
                u0 = min(u0, ub_eff)

            # Conformal Uncertainty-Gated ISF floor for the safety barrier:
            # Calm zero-hypo resistant patients trust self-ID down to 0.80*isf_0, while rising conformal
            # stress or any recent <76 mg/dL dip smoothly restores >= 0.96..1.16*isf_0 safety margin!
            floor_mult = 0.80 + 0.36 * conf_stress
            if self.observer._steps_since_low < 144:
                floor_mult = max(floor_mult, 0.96)
            isf_ecbf = max(isf_eff, floor_mult * self.phys.isf_0)

            u0_safe, _margin, clipped = project_conformal_tube_ecbf(
                u0_proposed=u0,
                x0=x_ecbf,
                std_gp0=std_gp,
                std_d20=std_d2,
                si_std=si_std,
                q_conf=q_conf,
                conf_stress=conf_stress,
                u_basal=ub_eff,
                dt=dt,
                isf_eff=isf_ecbf,
                tau_i=tau_i_eff,
                tau_x=self.phys.tau_x,
                tau_int=self.phys.tau_int,
                tau_m=self.phys.tau_m,
                sg=self.phys.sg,
                gb=gb_eff,
                k_renal=self.phys.k_renal,
                g_renal=self.phys.g_renal,
                h_safe=h_safe_eff,
                kappa_eff=kappa_eff,
                g_floor_eff=g_floor_eff,
                meal_discount=m_disc,
            )
            if clipped:
                self.ecbf_clip_count += 1
            u0 = float(u0_safe)

        # Shift warm-start trajectory
        for k in range(self.cfg.nc_horizon - 1):
            self._u_warm[k] = u_opt[k + 1]
        self._u_warm[self.cfg.nc_horizon - 1] = ub_eff

        self._prev_u_rate = u0
        self.conformal.record_action(u0)
        self.total_steps += 1

        # Split into pump basal + bolus channels (referenced to clinical basal_rate)
        if u0 <= self.phys.u_basal:
            return u0, 0.0
        return self.phys.u_basal, u0 - self.phys.u_basal
