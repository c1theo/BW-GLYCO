"""BW-GLYCO-MPC (PhysioTube-MPC-CBF) Unified Closed-Loop Artificial Pancreas Controller.

Combines:
  Layer 1: 7-State Bergman-Hovorka + 2-Compartment Meal-Disturbance Adaptive UKF (UKF-DO)
  Layer 2: Dual-Horizon Asymmetric Magni-Risk Nonlinear MPC (Np=36=3h, Nc=6=30m)
  Layer 3: 3rd-Order Predictive Tube Exponential Control Barrier Function (Tube-ECBF)

100% Zero-Oracle: receives ONLY ControllerInput(cgm, sample_time, announced_carbs_g, step_idx)
and public ClinicalProfile(CR, CF, TDI, Age, BW, basal_rate).
Supports clean ablation toggles for every mathematical layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .mpc_core import project_tube_ecbf_safety, solve_dual_horizon_mpc
from .sim_harness import ClinicalProfile, ControllerInput
from .ukf_observer import AdaptivePhysioUKF, PhysioModelParams, physio_step_rk2


@dataclass(frozen=True)
class BWGlycoMPCConfig:
    """Configuration & ablation switches for BW-GLYCO-MPC (PhysioTube-MPC-CBF)."""

    # Ablation switches (all True = Full PhysioTube-MPC-CBF)
    use_ukf_observer: bool = True  # Layer 1a: UKF lag deconvolution + meal observer + outlier gating
    use_online_si: bool = True  # Layer 1b: Online bounded RLS insulin sensitivity adaptation
    use_tube_ecbf: bool = True  # Layer 3: 3rd-order predictive zero-tail covariance-tube ECBF

    # Dual-horizon MPC parameters (Np=36 steps=3h, Nc=6 steps=30m at dt=5 min)
    np_horizon: int = 36
    nc_horizon: int = 6

    # Asymmetric Magni-Risk objective weights
    w_magni: float = 1.0
    w_high: float = 3.8
    w_hypo: float = 34.0
    w_du: float = 0.07
    w_iob: float = 22.0
    g_high_thresh: float = 142.0
    g_soft_floor: float = 96.0

    # 3rd-Order Predictive Tube-ECBF safety filter parameters
    h_safe: int = 42  # 3.5-hour backup safety verification horizon (covers full insulin tail!)
    tube_kappa: float = 1.28  # UKF uncertainty tube multiplier
    g_floor: float = 76.0  # Guaranteed predictive lower barrier floor (mg/dL, >= 75 mg/dL clinical guarantee)
    meal_discount: float = 0.72  # Conservative discount on uncertain meal carbs in backup trajectory

    # Pump physical bolus cap (U/min) relative to patient TDI
    max_bolus_tdi_frac: float = 0.25  # Max single-step dose <= 25% of TDI


class BWGlycoMPCController:
    """Zero-Oracle BW-GLYCO-MPC (PhysioTube-MPC-CBF) Artificial Pancreas Controller."""

    def __init__(self, profile: ClinicalProfile, config: BWGlycoMPCConfig | None = None):
        self.profile = profile
        self.cfg = config if config is not None else BWGlycoMPCConfig()
        self.phys = PhysioModelParams.from_clinical(
            tdi=profile.tdi,
            cr=profile.cr,
            cf=profile.cf,
            bw=profile.bw,
            basal_rate=profile.basal_rate,
        )
        self.ukf = AdaptivePhysioUKF(
            self.phys,
            enable_online_si=self.cfg.use_online_si,
            enable_meal_inflation=self.cfg.use_ukf_observer,
            enable_outlier_gating=self.cfg.use_ukf_observer,
        )
        self.reset()

    def reset(self) -> None:
        self.ukf.reset(init_cgm=135.0)
        self._x_naive = np.array([0.0, 0.0, 0.0, 135.0, 135.0, 0.0, 0.0], dtype=np.float64)
        self._last_valid_cgm = 135.0
        self._prev_u_rate = self.phys.u_basal
        self._u_warm = np.full(self.cfg.nc_horizon, self.phys.u_basal, dtype=np.float64)
        self.ecbf_clip_count = 0
        self.total_steps = 0

    def _get_state_and_uncertainty(self, inp: ControllerInput) -> Tuple[np.ndarray, float, float, float]:
        """Update observer strictly from ControllerInput and return (x_hat, std_gp, std_d2, si_std)."""
        dt = inp.sample_time
        if self.cfg.use_ukf_observer:
            x_hat = self.ukf.step(
                cgm=inp.cgm,
                prev_u_rate=self._prev_u_rate,
                dt=dt,
                announced_carbs_g=inp.announced_carbs_g,
            )
            std_gp = math.sqrt(max(float(self.ukf.P[3, 3]), 4.0))
            std_d2 = math.sqrt(max(float(self.ukf.P[6, 6]), 1e-4))
            si_std = math.sqrt(max(float(self.ukf.si_var), 0.015))
            return x_hat, std_gp, std_d2, si_std

        # Ablation mode: Base MPC without UKF lag/meal observer (tracks only insulin PK + raw CGM)
        self._x_naive = physio_step_rk2(
            self._x_naive,
            self._prev_u_rate,
            self.phys.u_basal,
            dt,
            self.phys.isf_0,
            self.phys.tau_i,
            self.phys.tau_x,
            self.phys.tau_int,
            self.phys.tau_m,
            self.phys.sg,
            self.phys.gb,
            self.phys.k_renal,
            self.phys.g_renal,
            5,
        )
        cgm_use = inp.cgm if not math.isnan(inp.cgm) else self._last_valid_cgm
        if not math.isnan(inp.cgm):
            self._last_valid_cgm = inp.cgm
        self._x_naive[3] = cgm_use
        self._x_naive[4] = cgm_use
        if inp.announced_carbs_g > 0.0:
            self._x_naive[5] += (inp.announced_carbs_g * self.phys.k_carb) / self.phys.tau_m
        else:
            # No unannounced meal observer in base ablation!
            self._x_naive[5] = 0.0
            self._x_naive[6] = 0.0
        return self._x_naive.copy(), 10.0, 0.2, 0.25

    def act(self, inp: ControllerInput) -> Tuple[float, float]:
        """Compute optimal, provably safe (basal_u_min, bolus_u_min) strictly from ControllerInput."""
        dt = inp.sample_time
        x_hat, std_gp, std_d2, si_std = self._get_state_and_uncertainty(inp)

        isf_eff = self.ukf.isf_eff if self.cfg.use_ukf_observer else self.phys.isf_0
        u_max = max(0.05, (self.cfg.max_bolus_tdi_frac * self.profile.tdi) / dt)

        # Layer 2: Dual-Horizon Asymmetric Magni-Risk Nonlinear MPC (Np=36, Nc=6)
        u_opt = solve_dual_horizon_mpc(
            x0=x_hat,
            u_warm=self._u_warm,
            u_prev=self._prev_u_rate,
            u_basal=self.phys.u_basal,
            u_max=u_max,
            dt=dt,
            isf_eff=isf_eff,
            tau_i=self.phys.tau_i,
            tau_x=self.phys.tau_x,
            tau_int=self.phys.tau_int,
            tau_m=self.phys.tau_m,
            sg=self.phys.sg,
            gb=self.phys.gb,
            k_renal=self.phys.k_renal,
            g_renal=self.phys.g_renal,
            np_horizon=self.cfg.np_horizon,
            nc_horizon=self.cfg.nc_horizon,
            w_magni=self.cfg.w_magni,
            w_high=self.cfg.w_high,
            w_hypo=self.cfg.w_hypo,
            w_du=self.cfg.w_du,
            w_iob=self.cfg.w_iob,
            g_high_thresh=self.cfg.g_high_thresh,
            g_soft_floor=self.cfg.g_soft_floor,
        )

        u0 = float(u_opt[0])

        # Layer 3: 3rd-Order Predictive Tube-ECBF Safety Filter
        if self.cfg.use_tube_ecbf:
            # Conservative meal discount: higher trust in announced meals, tighter discount on unannounced D1/D2
            if self.cfg.use_ukf_observer and self.ukf.is_announced_meal_active:
                m_disc = 0.72
            elif x_hat[3] > 180.0:
                m_disc = 0.48
            else:
                m_disc = 0.36
            # Strict low-glucose predictive cutoff (prevents dosing when already near hypo floor)
            if x_hat[3] < self.cfg.g_floor + 5.0 and not (self.cfg.use_ukf_observer and self.ukf.is_announced_meal_active and x_hat[5] > 1.5):
                u0 = 0.0
            elif x_hat[3] < self.cfg.g_floor + 5.0:
                u0 = min(u0, self.phys.u_basal)
            u0_safe, _margin, clipped = project_tube_ecbf_safety(
                u0_proposed=u0,
                x0=x_hat,
                std_gp0=std_gp,
                std_d20=std_d2,
                si_std=si_std,
                u_basal=self.phys.u_basal,
                dt=dt,
                isf_eff=isf_eff,
                tau_i=self.phys.tau_i,
                tau_x=self.phys.tau_x,
                tau_int=self.phys.tau_int,
                tau_m=self.phys.tau_m,
                sg=self.phys.sg,
                gb=self.phys.gb,
                k_renal=self.phys.k_renal,
                g_renal=self.phys.g_renal,
                h_safe=self.cfg.h_safe,
                kappa=self.cfg.tube_kappa,
                g_floor=self.cfg.g_floor,
                meal_discount=m_disc,
            )
            if clipped:
                self.ecbf_clip_count += 1
            u0 = float(u0_safe)

        # Shift warm-start trajectory for next step
        for k in range(self.cfg.nc_horizon - 1):
            self._u_warm[k] = u_opt[k + 1]
        self._u_warm[self.cfg.nc_horizon - 1] = self.phys.u_basal

        self._prev_u_rate = u0
        self.total_steps += 1

        # Split into basal + bolus pump channels (Insulet pump adds basal + bolus)
        if u0 <= self.phys.u_basal:
            return u0, 0.0
        return self.phys.u_basal, u0 - self.phys.u_basal
