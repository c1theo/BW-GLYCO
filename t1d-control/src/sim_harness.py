"""Zero-Oracle simglucose evaluation harness matching Fox (MLHC 2020) & Emerson (JBI 2023)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from scipy.stats import truncnorm

warnings.filterwarnings("ignore", category=UserWarning)

from simglucose.actuator.pump import InsulinPump
from simglucose.controller.basal_bolus_ctrller import CONTROL_QUEST, PATIENT_PARA_FILE
from simglucose.controller.base import Action
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.simulation.env import T1DSimEnv
from simglucose.simulation.scenario import Action as ScenarioAction, Scenario
from simglucose.simulation.scenario_gen import RandomScenario

from .metrics import compute_episode_metrics

ALL_PATIENTS: List[str] = (
    [f"adult#{i:03d}" for i in range(1, 11)]
    + [f"adolescent#{i:03d}" for i in range(1, 11)]
    + [f"child#{i:03d}" for i in range(1, 11)]
)

_QUEST_DF = pd.read_csv(CONTROL_QUEST)
_PATIENT_DF = pd.read_csv(PATIENT_PARA_FILE)


@dataclass(frozen=True)
class ClinicalProfile:
    """Strictly public clinical pump onboarding parameters (matching BBController / Quest.csv).

    Contains ZERO internal ODE parameters (no Vmx, kp1..3, kabs, ksc, kd, ka1..2, Vg, Vi, Gb, Ib).
    """

    name: str
    cohort: str
    cr: float  # Carb ratio (g/U)
    cf: float  # Correction factor (mg/dL per U)
    tdi: float  # Total Daily Insulin (U/day)
    age: float  # Age (years)
    bw: float  # Body weight (kg)
    basal_rate: float  # Clinical steady-state basal rate (U/min)


def get_clinical_profile(patient_name: str) -> ClinicalProfile:
    """Load strictly public clinical metadata for a virtual patient."""
    q_row = _QUEST_DF[_QUEST_DF.Name == patient_name].iloc[0]
    p_row = _PATIENT_DF[_PATIENT_DF.Name == patient_name].iloc[0]
    bw = float(p_row["BW"])
    u2ss = float(p_row["u2ss"])
    basal_rate = u2ss * bw / 6000.0  # U/min (exact clinical formula in BBController)
    if patient_name.startswith("adult#"):
        cohort = "adult"
    elif patient_name.startswith("adolescent#"):
        cohort = "adolescent"
    else:
        cohort = "child"
    return ClinicalProfile(
        name=patient_name,
        cohort=cohort,
        cr=float(q_row["CR"]),
        cf=float(q_row["CF"]),
        tdi=float(q_row["TDI"]),
        age=float(q_row["Age"]),
        bw=bw,
        basal_rate=basal_rate,
    )


@dataclass(frozen=True)
class ControllerInput:
    """Strict zero-oracle observation packet delivered to any closed-loop controller."""

    cgm: float  # Noisy CGM reading (mg/dL), or np.nan during sensor dropout
    sample_time: float  # Control step dt in minutes (e.g., 5.0)
    announced_carbs_g: float  # 0.0 ALWAYS in Fully Closed-Loop (No-MA); announced carbs (g) in MA
    step_idx: int  # Discrete control step index


class FastParams:
    """Bit-for-bit identical plain-Python attribute proxy for pandas Series params (7.7x speedup)."""

    def __init__(self, series: pd.Series):
        self._series = series
        self.iloc = series.iloc
        for k, v in series.to_dict().items():
            if isinstance(k, str) and k.isidentifier():
                setattr(self, k, float(v) if isinstance(v, (int, float, np.number)) else v)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key) if hasattr(self, key) else self._series[key]


class IrregularRandomScenario(Scenario):
    """Emerson-style irregular meal timing (sigma=60/90 min) + higher unannounced snacks."""

    def __init__(self, start_time: datetime, seed: int = 1, time_sigma_scale: float = 1.5, extra_snack_prob: float = 0.6):
        super().__init__(start_time=start_time)
        self._seed = seed
        self.time_sigma_scale = time_sigma_scale
        self.extra_snack_prob = extra_snack_prob
        self.reset()

    def get_action(self, t: datetime) -> ScenarioAction:
        delta_t = t - datetime.combine(t.date(), datetime.min.time())
        t_sec = delta_t.total_seconds()
        if t_sec < 1:
            self.scenario = self.create_scenario()
        t_min = np.floor(t_sec / 60.0)
        if t_min in self.scenario["meal"]["time"]:
            idx = self.scenario["meal"]["time"].index(t_min)
            return ScenarioAction(meal=self.scenario["meal"]["amount"][idx])
        return ScenarioAction(meal=0)

    def create_scenario(self) -> Dict[str, Dict[str, List[float]]]:
        scenario: Dict[str, Dict[str, List[float]]] = {"meal": {"time": [], "amount": []}}
        prob = [0.95, self.extra_snack_prob, 0.95, self.extra_snack_prob, 0.95, self.extra_snack_prob]
        time_lb = np.array([5, 9, 10, 14, 16, 20]) * 60
        time_ub = np.array([9, 10, 14, 16, 20, 23]) * 60
        time_mu = np.array([7, 9.5, 12, 15, 18, 21.5]) * 60
        time_sigma = np.array([60, 30, 60, 30, 60, 30]) * self.time_sigma_scale
        amount_mu = [45, 20, 70, 20, 80, 20]
        amount_sigma = [12, 8, 15, 8, 15, 8]
        for p, tlb, tub, tbar, tsd, mbar, msd in zip(
            prob, time_lb, time_ub, time_mu, time_sigma, amount_mu, amount_sigma
        ):
            if self.random_gen.rand() < p:
                tmeal = np.round(
                    truncnorm.rvs(
                        a=(tlb - tbar) / tsd,
                        b=(tub - tbar) / tsd,
                        loc=tbar,
                        scale=tsd,
                        random_state=self.random_gen,
                    )
                )
                scenario["meal"]["time"].append(tmeal)
                scenario["meal"]["amount"].append(max(round(self.random_gen.normal(mbar, msd)), 0))
        return scenario

    def reset(self) -> None:
        self.random_gen = np.random.RandomState(self._seed)
        self.scenario = self.create_scenario()


@dataclass(frozen=True)
class StressConfig:
    """Configuration for Emerson et al. (JBI 2023) & clinical robustness stress tests."""

    name: str = "nominal"
    sensor_noise_scale: float = 1.0  # e.g. 2.0 for 2x sensor noise
    si_multiplier: float = 1.0  # e.g. 1.3 (+30% sensitivity) or 0.7 (-30% sensitivity)
    cgm_dropout_steps: int = 0  # e.g. 6 steps (30 min) dropout windows
    cgm_dropout_per_day: int = 0
    compression_low_drop: float = 0.0  # e.g. 30.0 mg/dL negative artifact
    compression_low_steps: int = 0  # e.g. 6 steps (30 min)
    carb_announce_scale: float = 1.0  # e.g. 1.4 (+40% overestimation) or 0.6 (-40% under)
    carb_announce_delay_steps: int = 0  # e.g. 4 steps (20 min) delayed announcement
    irregular_meals: bool = False  # irregular timing + unannounced snacks
    pump_occlusion_steps: int = 0  # e.g. 6 steps (30 min) temporary pump occlusion 1x/day
    pump_delay_steps: int = 0  # e.g. 3 steps (15 min) actuator transport delay


STRESS_SUITE: Dict[str, StressConfig] = {
    "1_sensor_noise_2x": StressConfig(name="1_sensor_noise_2x", sensor_noise_scale=2.0),
    "2a_si_shift_plus30": StressConfig(name="2a_si_shift_plus30", si_multiplier=1.30),
    "2b_si_shift_minus30": StressConfig(name="2b_si_shift_minus30", si_multiplier=0.70),
    "3_cgm_dropout_30m": StressConfig(name="3_cgm_dropout_30m", cgm_dropout_steps=6, cgm_dropout_per_day=2),
    "4_compression_low_30mg": StressConfig(name="4_compression_low_30mg", compression_low_drop=30.0, compression_low_steps=6),
    "5_irregular_unannounced_snacks": StressConfig(name="5_irregular_unannounced_snacks", irregular_meals=True),
    "6_pump_occlusion_delay": StressConfig(name="6_pump_occlusion_delay", pump_occlusion_steps=6, pump_delay_steps=2),
    "6b_ma_carb_overest_40pct": StressConfig(name="6b_ma_carb_overest_40pct", carb_announce_scale=1.40),
}


def run_episode(
    patient_name: str,
    controller_factory: Callable[[ClinicalProfile], Any],
    seed: int = 1,
    n_days: int = 10,
    sample_time: float = 5.0,
    meal_announcement: bool = False,
    stress: Optional[StressConfig] = None,
    use_fast_params: bool = True,
    return_traces: bool = False,
) -> Dict[str, Any]:
    """Run one deterministic multi-day episode strictly behind the Zero-Oracle Firewall.

    Parameters
    ----------
    patient_name : str
        One of the 30 UVA/Padova virtual patients.
    controller_factory : callable(ClinicalProfile) -> controller
        Controller object exposing `.reset()` and `.act(inp: ControllerInput) -> Tuple[float, float]`
        returning `(basal_u_min, bolus_u_min)`.
    seed : int
        Master seed controlling patient init BG, CGM noise, meal scenario, and fault schedule.
    n_days : int
        Episode duration in days (default 10 days, matching Fox et al. MLHC 2020).
    sample_time : float
        CGM / control step in minutes (default 5.0 min, matching Fox/Emerson).
    meal_announcement : bool
        False = Fully Closed-Loop (No-MA, announced_carbs_g is ALWAYS 0.0).
        True = Hybrid Closed-Loop (MA, announced_carbs_g passed at meal onset).
    stress : StressConfig, optional
        Clinical robustness perturbation.
    use_fast_params : bool
        If True, uses bit-for-bit equivalent FastParams proxy (7.7x faster).
    """
    st = stress if stress is not None else StressConfig()
    profile = get_clinical_profile(patient_name)
    controller = controller_factory(profile)
    controller.reset()

    start_time = datetime(2026, 1, 1, 0, 0, 0)
    patient = T1DPatient.withName(patient_name, random_init_bg=True, seed=seed)

    # Apply true physiological insulin sensitivity shift (controller does NOT know!)
    if st.si_multiplier != 1.0:
        params_copy = patient._params.copy()
        params_copy["Vmx"] = float(params_copy["Vmx"]) * st.si_multiplier
        params_copy["kp3"] = float(params_copy["kp3"]) * st.si_multiplier
        patient._params = params_copy

    sensor = CGMSensor.withName("Dexcom", seed=seed)
    sensor.sample_time = float(sample_time)
    if st.sensor_noise_scale != 1.0:
        s_params = sensor._params.copy()
        s_params["lambda"] = float(s_params["lambda"]) * st.sensor_noise_scale
        sensor._params = s_params
        sensor.seed = seed  # rebuild noise generator with scaled noise

    pump = InsulinPump.withName("Insulet")

    if use_fast_params:
        patient._params = FastParams(patient._params)
        pump._params = pump._params.to_dict()
        sensor._params = sensor._params.to_dict()

    if st.irregular_meals:
        scenario: Scenario = IrregularRandomScenario(start_time=start_time, seed=seed)
    else:
        scenario = RandomScenario(start_time=start_time, seed=seed)

    env = T1DSimEnv(patient, sensor, pump, scenario)
    obs, reward, done, info = env.reset()

    steps_per_day = int(round(24 * 60 / sample_time))
    total_steps = int(n_days * steps_per_day)

    # Pre-generate deterministic fault windows (dropout, compression low, pump occlusion)
    fault_rng = np.random.RandomState(seed * 7919 + 13)
    dropout_mask = np.zeros(total_steps + 1, dtype=bool)
    if st.cgm_dropout_steps > 0 and st.cgm_dropout_per_day > 0:
        for d in range(n_days):
            for _ in range(st.cgm_dropout_per_day):
                s0 = d * steps_per_day + int(fault_rng.randint(12, steps_per_day - st.cgm_dropout_steps - 1))
                dropout_mask[s0 : s0 + st.cgm_dropout_steps] = True

    comp_low_mask = np.zeros(total_steps + 1, dtype=bool)
    if st.compression_low_drop > 0.0 and st.compression_low_steps > 0:
        for d in range(n_days):
            # Overnight compression low between 00:30 and 05:30
            s0 = d * steps_per_day + int(fault_rng.randint(6, int(5.5 * 60 / sample_time)))
            comp_low_mask[s0 : s0 + st.compression_low_steps] = True

    occlusion_mask = np.zeros(total_steps + 1, dtype=bool)
    if st.pump_occlusion_steps > 0:
        for d in range(n_days):
            s0 = d * steps_per_day + int(fault_rng.randint(24, steps_per_day - st.pump_occlusion_steps - 1))
            occlusion_mask[s0 : s0 + st.pump_occlusion_steps] = True

    action_delay_queue: List[Action] = []
    delayed_carb_queue: Dict[int, float] = {}

    cgm_trace: List[float] = []
    insulin_trace: List[float] = []

    terminated_early = False
    for step_idx in range(total_steps):
        # Build strictly zero-oracle CGM reading (with optional clinical sensor faults)
        raw_cgm = float(obs.CGM)
        if dropout_mask[step_idx]:
            observed_cgm = float("nan")
        elif comp_low_mask[step_idx]:
            observed_cgm = max(39.0, raw_cgm - st.compression_low_drop)
        else:
            observed_cgm = raw_cgm

        # Strictly zero-oracle meal announcement firewall
        if meal_announcement:
            true_meal_g = float(info["meal"]) * float(sample_time)
            if st.irregular_meals and true_meal_g > 0.0 and true_meal_g <= 25.0:
                # Snacks are unannounced in irregular stress test!
                ann_g = 0.0
            else:
                ann_g = true_meal_g * st.carb_announce_scale
            if st.carb_announce_delay_steps > 0:
                if ann_g > 0.0:
                    delayed_carb_queue[step_idx + st.carb_announce_delay_steps] = (
                        delayed_carb_queue.get(step_idx + st.carb_announce_delay_steps, 0.0) + ann_g
                    )
                announced_carbs_g = delayed_carb_queue.pop(step_idx, 0.0)
            else:
                announced_carbs_g = ann_g
        else:
            # STRICT NO-MA: NEVER pass meal information!
            announced_carbs_g = 0.0

        # Deliver strictly sanitized ControllerInput (ZERO env / patient / bg / state access)
        ctrl_in = ControllerInput(
            cgm=observed_cgm,
            sample_time=float(sample_time),
            announced_carbs_g=float(announced_carbs_g),
            step_idx=step_idx,
        )
        basal_u, bolus_u = controller.act(ctrl_in)
        basal_u = float(max(0.0, basal_u))
        bolus_u = float(max(0.0, bolus_u))

        cmd = Action(basal=basal_u, bolus=bolus_u)

        # Actuator delay / occlusion stress tests
        if st.pump_delay_steps > 0:
            action_delay_queue.append(cmd)
            if len(action_delay_queue) > st.pump_delay_steps:
                applied_cmd = action_delay_queue.pop(0)
            else:
                applied_cmd = Action(basal=profile.basal_rate, bolus=0.0)
        else:
            applied_cmd = cmd

        if occlusion_mask[step_idx]:
            applied_cmd = Action(basal=0.0, bolus=0.0)

        cgm_trace.append(observed_cgm)
        insulin_trace.append((applied_cmd.basal + applied_cmd.bolus) * sample_time)

        obs, reward, done, info = env.step(applied_cmd)
        if done:
            terminated_early = True
            break

    metrics = compute_episode_metrics(
        env.BG_hist,
        terminated_early=terminated_early,
        expected_steps=total_steps + 1,
    )
    out: Dict[str, Any] = {
        "patient_name": patient_name,
        "seed": seed,
        "n_days": n_days,
        "sample_time": sample_time,
        "meal_announcement": meal_announcement,
        "stress": st.name,
        "metrics": metrics,
        "total_insulin_u_day": float(np.sum(insulin_trace) / max(len(insulin_trace) / steps_per_day, 1e-6)),
    }
    if return_traces:
        out["bg_trace"] = [float(x) for x in env.BG_hist]
        out["cgm_trace"] = cgm_trace
        out["insulin_trace"] = insulin_trace
    return out
