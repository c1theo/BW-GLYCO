"""Standard clinical Basal-Bolus (BB) and PID baselines matching Fox (MLHC 2020) & Emerson (JBI 2023)."""

from __future__ import annotations

from typing import Tuple
import math

from .sim_harness import ClinicalProfile, ControllerInput


class BasalBolusBaseline:
    """Standard clinical Basal-Bolus controller (exact Quest CR/CF + steady-state basal).

    Matches simglucose.controller.basal_bolus_ctrller.BBController.
    In No-MA mode (announced_carbs_g == 0), delivers constant clinical basal only.
    In MA mode, delivers meal carb bolus + correction bolus when CGM > 150 mg/dL.
    """

    def __init__(self, profile: ClinicalProfile, target: float = 140.0):
        self.profile = profile
        self.target = target
        self._last_valid_cgm = 140.0

    def reset(self) -> None:
        self._last_valid_cgm = 140.0

    def act(self, inp: ControllerInput) -> Tuple[float, float]:
        cgm = inp.cgm if not math.isnan(inp.cgm) else self._last_valid_cgm
        self._last_valid_cgm = cgm
        basal = self.profile.basal_rate
        if inp.announced_carbs_g > 0.0:
            carb_bolus = inp.announced_carbs_g / self.profile.cr
            corr_bolus = (cgm - self.target) / self.profile.cf if cgm > 150.0 else 0.0
            bolus_u = max(0.0, carb_bolus + corr_bolus)
            bolus_rate = bolus_u / inp.sample_time
        else:
            bolus_rate = 0.0
        return basal, bolus_rate


class ClinicalPIDBaseline:
    """Patient-scaled Clinical PID controller matching Fox et al. (MLHC 2020) & Emerson et al. (JBI 2023).

    Scales standard PID gains proportionally to patient TDI/basal (standard clinical Steil/Fox
    normalization) with optional meal-announcement feedforward bolus (PID-MA).
    """

    def __init__(
        self,
        profile: ClinicalProfile,
        target: float = 120.0,
        kp_scale: float = 1.0,
        ki_scale: float = 1.0,
        kd_scale: float = 1.0,
        use_ma_bolus: bool = False,
    ):
        self.profile = profile
        self.target = target
        self.use_ma_bolus = use_ma_bolus
        # Standard TDI-normalized PID gains (Steil 2013 / Fox 2020 tuning)
        # Reference adult TDI = 50 U/day: Kp ~ 2.0e-4 U/min/(mg/dL), Kd ~ 1.5e-2 U/(mg/dL), Ki ~ 1.5e-7
        scale = profile.tdi / 50.0
        self.kp = 2.4e-4 * scale * kp_scale
        self.ki = 1.2e-7 * scale * ki_scale
        self.kd = 1.8e-2 * scale * kd_scale
        self._prev_cgm: float | None = None
        self._integral: float = 0.0
        self._last_valid_cgm: float = target

    def reset(self) -> None:
        self._prev_cgm = None
        self._integral = 0.0
        self._last_valid_cgm = self.target

    def act(self, inp: ControllerInput) -> Tuple[float, float]:
        if math.isnan(inp.cgm):
            cgm = self._last_valid_cgm
            d_term = 0.0
        else:
            cgm = inp.cgm
            if self._prev_cgm is None:
                d_term = 0.0
            else:
                d_term = (cgm - self._prev_cgm) / inp.sample_time
            self._prev_cgm = cgm
            self._last_valid_cgm = cgm

        err = cgm - self.target
        # Bounded integral anti-windup
        self._integral = max(-25000.0, min(25000.0, self._integral + err * inp.sample_time))

        u_pid = self.profile.basal_rate + self.kp * err + self.ki * self._integral + self.kd * d_term
        # Low-glucose suspend safeguard (standard clinical PID)
        if cgm < 75.0:
            u_pid = 0.0
        basal = max(0.0, min(u_pid, 15.0 * self.profile.basal_rate))

        bolus_rate = 0.0
        if self.use_ma_bolus and inp.announced_carbs_g > 0.0:
            bolus_u = inp.announced_carbs_g / self.profile.cr
            bolus_rate = bolus_u / inp.sample_time

        return basal, bolus_rate
