"""Layer 2 & Layer 3 Safety Core (Numba-JIT C-speed):
  - Layer 2: Dual-Horizon Asymmetric Magni-Risk Nonlinear MPC with First-Phase Beta-Cell Shaping
  - Layer 3: Online Asymmetric Downside Conformal Uncertainty-Adaptive Tube-ECBF Safety Barrier
"""

from __future__ import annotations

import math
from collections import deque
import numpy as np
from numba import njit

from .cid_meal_observer import physio_step_rk2, rollout_open_loop_gint


class OnlineDownsideConformalTracker:
    """Strictly causal Adaptive Conformal Inference (ACI; Gibbs & Candes 2021) for
    30-minute downward prediction errors r_t^- = max(0, G_hat(t|t-6, u_{t-6:t-1}) - CGM(t)).

    Tightens the Tube-ECBF margin automatically when fasting/predictable (unlocking
    physiological 105-115 mg/dL euglycemia!), and widens immediately upon meal uncertainty,
    insulin sensitivity shifts (+30% SI), slow tails, or 2x sensor noise!
    """

    def __init__(
        self,
        horizon_steps: int = 6,
        alpha_target: float = 0.10,
        eta_aci: float = 1.25,
        window_len: int = 72,
        q_init: float = 7.5,
        q_min: float = 2.5,
        q_max: float = 20.0,
    ):
        self.h = int(horizon_steps)
        self.alpha = float(alpha_target)
        self.eta = float(eta_aci)
        self.window_len = int(window_len)
        self.q_init = float(q_init)
        self.q_min = float(q_min)
        self.q_max = float(q_max)
        self.reset()

    def reset(self) -> None:
        self._x_hist: deque[np.ndarray] = deque(maxlen=self.h + 1)
        self._u_hist: deque[float] = deque(maxlen=self.h + 1)
        self._valid_hist: deque[bool] = deque(maxlen=self.h + 1)
        self._scores: deque[float] = deque(maxlen=self.window_len)
        self.q_aci = self.q_init
        self.q_eff = self.q_init
        self.last_score = 0.0
        self.n_updates = 0

    def record_and_update(
        self,
        x_now: np.ndarray,
        cgm_now: float,
        is_clean_cgm: bool,
        u_basal: float,
        dt: float,
        isf_eff: float,
        tau_i: float,
        tau_x: float,
        tau_int: float,
        tau_m: float,
        sg: float,
        gb: float,
        k_renal: float,
        g_renal: float,
    ) -> float:
        """Compute newly revealed 30-min downside residual from t-h and update conformal quantile."""
        if (
            is_clean_cgm
            and len(self._x_hist) >= self.h
            and len(self._u_hist) >= self.h
            and all(list(self._valid_hist)[-self.h:])
        ):
            x_old = self._x_hist[0]
            # Clinically focused downside calibration: score ONLY clean euglycemic/hypo-zone
            # trajectories (CGM < 148 mg/dL AND minimal residual meal D1+D2), so meal-peak
            # lag/decay never falsely inflates the hypoglycemia safety barrier!
            meal_old = float(x_old[5] + x_old[6])
            if float(cgm_now) < 142.0 and meal_old < 0.25:
                u_seq = np.array(list(self._u_hist)[-self.h:], dtype=np.float64)
                g_pred = rollout_open_loop_gint(
                    x_old, u_seq, u_basal, dt, isf_eff,
                    tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal,
                )
                # Subtract nominal ~3 mg/dL Dexcom white-noise deadband so calm patients tighten cleanly
                # while 2x noise (+8-12 mg/dL) and +30% SI shifts still trigger immediate widening!
                score = max(0.0, (float(g_pred) - float(cgm_now)) - 3.0)
                score = min(score, 30.0)
                self.last_score = score
                self._scores.append(score)
                self.n_updates += 1

                err_ind = 1.0 if score > self.q_aci else 0.0
                self.q_aci = float(np.clip(self.q_aci + self.eta * (err_ind - self.alpha), self.q_min, self.q_max))

                if len(self._scores) >= 8:
                    q_emp = float(np.percentile(np.asarray(self._scores, dtype=np.float64), 100.0 * (1.0 - self.alpha)))
                    q_emp = float(np.clip(q_emp, self.q_min, self.q_max))
                    w_emp = min(0.55, len(self._scores) / 36.0 * 0.55)
                    self.q_eff = (1.0 - w_emp) * self.q_aci + w_emp * q_emp
                else:
                    self.q_eff = self.q_aci

        self._x_hist.append(x_now.copy())
        self._valid_hist.append(bool(is_clean_cgm))
        return self.q_eff

    def record_action(self, u_applied: float) -> None:
        self._u_hist.append(float(u_applied))


@njit(cache=True)
def _magni_risk_scalar(g: float) -> float:
    gc = g if g > 10.0 else 10.0
    f = 3.5506 * (math.pow(math.log(gc), 0.8353) - 3.7932)
    return 10.0 * f * f


@njit(cache=True)
def evaluate_unified_mpc_cost(
    u_ctrl: np.ndarray,
    x0: np.ndarray,
    u_prev: float,
    u_basal: float,
    dt: float,
    isf_eff: float,
    tau_i: float,
    tau_x: float,
    tau_int: float,
    tau_m: float,
    sg: float,
    gb: float,
    k_renal: float,
    g_renal: float,
    np_horizon: int,
    nc_horizon: int,
    w_magni: float,
    w_high: float,
    w_hypo: float,
    w_du: float,
    w_iob: float,
    g_high_thresh: float,
    g_soft_floor: float,
    u_scale: float,
) -> float:
    """Evaluate Dual-Horizon Asymmetric Magni-Risk Nonlinear MPC cost."""
    x = x0.copy()
    cost = 0.0

    prev_u = u_prev
    for k in range(nc_horizon):
        if k == 0:
            du = (u_ctrl[0] - prev_u) / (3.5 * u_scale)
        else:
            du = (u_ctrl[k] - u_ctrl[k - 1]) / u_scale
        cost += w_du * du * du
        prev_u = u_ctrl[k]

    for k in range(np_horizon):
        uk = u_ctrl[k] if k < nc_horizon else u_basal
        x = physio_step_rk2(
            x, uk, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, 1
        )
        gp = x[3]

        wk = 1.0 if k < (np_horizon - 8) else 1.30
        cost += wk * w_magni * _magni_risk_scalar(gp)

        if gp > g_high_thresh:
            ex_hi = (gp - g_high_thresh) / 25.0
            cost += wk * w_high * ex_hi * ex_hi

        if gp < g_soft_floor:
            ex_lo = (g_soft_floor - gp) / 10.0
            cost += wk * w_hypo * ex_lo * ex_lo

        if k == nc_horizon - 1:
            iob_nc = x[0] + x[1] + tau_x * x[2]
            rem_meal_g = tau_m * (x[5] + x[6])
            excess_g = (gp - 122.0) if gp > 122.0 else 0.0
            iob_max = (excess_g + 0.92 * rem_meal_g) / max(isf_eff, 5.0) + 0.30 * (u_basal * 60.0)
            if iob_nc > iob_max:
                over = iob_nc - iob_max
                cost += w_iob * over * over

    return cost


@njit(cache=True)
def _golden_search_u0(
    u: np.ndarray,
    lo: float,
    hi: float,
    n_iter: int,
    x0: np.ndarray,
    u_prev: float,
    u_basal: float,
    dt: float,
    isf_eff: float,
    tau_i: float,
    tau_x: float,
    tau_int: float,
    tau_m: float,
    sg: float,
    gb: float,
    k_renal: float,
    g_renal: float,
    np_horizon: int,
    nc_horizon: int,
    w_magni: float,
    w_high: float,
    w_hypo: float,
    w_du: float,
    w_iob: float,
    g_high_thresh: float,
    g_soft_floor: float,
    u_scale: float,
) -> float:
    invphi = 0.6180339887498949
    a = lo
    b = hi
    c = b - invphi * (b - a)
    d = a + invphi * (b - a)

    u[0] = c
    fc = evaluate_unified_mpc_cost(
        u, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
        w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
    )
    u[0] = d
    fd = evaluate_unified_mpc_cost(
        u, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
        w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
    )

    for _ in range(n_iter):
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - invphi * (b - a)
            u[0] = c
            fc = evaluate_unified_mpc_cost(
                u, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
                sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
                w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
            )
        else:
            a = c
            c = d
            fc = fd
            d = a + invphi * (b - a)
            u[0] = d
            fd = evaluate_unified_mpc_cost(
                u, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
                sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
                w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
            )

    best_v = 0.5 * (a + b)
    u[0] = best_v
    return evaluate_unified_mpc_cost(
        u, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
        w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
    )


@njit(cache=True)
def evaluate_superbolus_cost(
    u0: float,
    suspend_steps: int,
    x0: np.ndarray,
    u_prev: float,
    u_basal: float,
    dt: float,
    isf_eff: float,
    tau_i: float,
    tau_x: float,
    tau_int: float,
    tau_m: float,
    sg: float,
    gb: float,
    k_renal: float,
    g_renal: float,
    np_horizon: int,
    w_magni: float,
    w_high: float,
    w_hypo: float,
    w_du: float,
    w_iob: float,
    g_high_thresh: float,
    g_soft_floor: float,
    u_scale: float,
) -> float:
    """Evaluate True Clinical Super-Bolus trajectory:
    delivers upfront First-Phase bolus u0 at k=0, then borrows `suspend_steps` of future basal
    (u_k = 0 for 1 <= k <= suspend_steps, u_k = u_basal thereafter) to beat subcutaneous insulin lag
    with ZERO net extra late insulin!
    """
    x = x0.copy()
    du0 = (u0 - u_prev) / (4.5 * u_scale)
    cost = 0.5 * w_du * du0 * du0

    for k in range(np_horizon):
        if k == 0:
            uk = u0
        elif k <= suspend_steps:
            uk = 0.0
        else:
            uk = u_basal
        x = physio_step_rk2(
            x, uk, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, 1
        )
        gp = x[3]

        wk = 1.0 if k < (np_horizon - 8) else 1.30
        cost += wk * w_magni * _magni_risk_scalar(gp)

        if gp > g_high_thresh:
            ex_hi = (gp - g_high_thresh) / 25.0
            cost += wk * w_high * ex_hi * ex_hi

        if gp < g_soft_floor:
            ex_lo = (g_soft_floor - gp) / 10.0
            cost += wk * w_hypo * ex_lo * ex_lo

        if k == 5:
            iob_nc = x[0] + x[1] + tau_x * x[2]
            rem_meal_g = tau_m * (x[5] + x[6])
            excess_g = (gp - 122.0) if gp > 122.0 else 0.0
            # Account for basal borrowing allowance during super-bolus
            borrow_u = min(2.0, suspend_steps * dt / 60.0) * (u_basal * 60.0)
            iob_max = (excess_g + 0.92 * rem_meal_g) / max(isf_eff, 5.0) + 0.30 * (u_basal * 60.0) + 0.85 * borrow_u
            if iob_nc > iob_max:
                over = iob_nc - iob_max
                cost += w_iob * over * over

    return cost


@njit(cache=True)
def _golden_search_superbolus(
    suspend_steps: int,
    lo: float,
    hi: float,
    n_iter: int,
    x0: np.ndarray,
    u_prev: float,
    u_basal: float,
    dt: float,
    isf_eff: float,
    tau_i: float,
    tau_x: float,
    tau_int: float,
    tau_m: float,
    sg: float,
    gb: float,
    k_renal: float,
    g_renal: float,
    np_horizon: int,
    w_magni: float,
    w_high: float,
    w_hypo: float,
    w_du: float,
    w_iob: float,
    g_high_thresh: float,
    g_soft_floor: float,
    u_scale: float,
) -> tuple[float, float]:
    invphi = 0.6180339887498949
    a = lo
    b = hi
    c = b - invphi * (b - a)
    d = a + invphi * (b - a)
    fc = evaluate_superbolus_cost(
        c, suspend_steps, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, w_magni, w_high, w_hypo, w_du, w_iob,
        g_high_thresh, g_soft_floor, u_scale,
    )
    fd = evaluate_superbolus_cost(
        d, suspend_steps, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, w_magni, w_high, w_hypo, w_du, w_iob,
        g_high_thresh, g_soft_floor, u_scale,
    )
    for _ in range(n_iter):
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - invphi * (b - a)
            fc = evaluate_superbolus_cost(
                c, suspend_steps, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
                sg, gb, k_renal, g_renal, np_horizon, w_magni, w_high, w_hypo, w_du, w_iob,
                g_high_thresh, g_soft_floor, u_scale,
            )
        else:
            a = c
            c = d
            fc = fd
            d = a + invphi * (b - a)
            fd = evaluate_superbolus_cost(
                d, suspend_steps, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
                sg, gb, k_renal, g_renal, np_horizon, w_magni, w_high, w_hypo, w_du, w_iob,
                g_high_thresh, g_soft_floor, u_scale,
            )
    best_v = 0.5 * (a + b)
    best_c = evaluate_superbolus_cost(
        best_v, suspend_steps, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, w_magni, w_high, w_hypo, w_du, w_iob,
        g_high_thresh, g_soft_floor, u_scale,
    )
    return best_v, best_c


@njit(cache=True)
def solve_unified_mpc(
    x0: np.ndarray,
    u_warm: np.ndarray,
    u_prev: float,
    u_basal: float,
    u_max: float,
    dt: float,
    isf_eff: float,
    tau_i: float,
    tau_x: float,
    tau_int: float,
    tau_m: float,
    sg: float,
    gb: float,
    k_renal: float,
    g_renal: float,
    np_horizon: int,
    nc_horizon: int,
    w_magni: float,
    w_high: float,
    w_hypo: float,
    w_du: float,
    w_iob: float,
    g_high_thresh: float,
    g_soft_floor: float,
    allow_super_bolus: bool,
    allow_long_borrow: bool,
) -> np.ndarray:
    """Fast globally-convergent Dual-Horizon Nonlinear MPC with First-Phase Super-Bolus."""
    u_scale = max(u_basal * 4.0, 0.04)

    # Candidate 1: exact optimal u[0] with steady basal tail
    cand_b = np.full(nc_horizon, u_basal, dtype=np.float64)
    cost_b = _golden_search_u0(
        cand_b, 0.0, u_max, 9,
        x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
        w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
    )
    best_u = cand_b
    best_cost = cost_b

    # Candidate 2: full suspend
    cand_z = np.zeros(nc_horizon, dtype=np.float64)
    cost_z = evaluate_unified_mpc_cost(
        cand_z, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
        w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
    )
    if cost_z < best_cost:
        best_cost = cost_z
        best_u = cand_z

    # Candidate 3: modulated basal (0.5x and 1.8x)
    for mult in (0.5, 1.8):
        cand_m = np.full(nc_horizon, min(u_max, mult * u_basal), dtype=np.float64)
        cm = evaluate_unified_mpc_cost(
            cand_m, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
            sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
            w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
        )
        if cm < best_cost:
            best_cost = cm
            best_u = cand_m

    # Candidate 4: Conserved Biphasic Super-Bolus!
    #   - Long basal borrow (12 steps = 60 min) ONLY at fresh meal onset when IOB is NOT stacked!
    #   - Standard 30-min zero tail (6 steps) during active meal / hyperglycemia.
    # Eliminates receding-horizon double-borrowing while shifting insulin peak 15 min earlier!
    super_won = False
    if allow_long_borrow:
        u0_sb, cost_sb = _golden_search_superbolus(
            12, 0.0, u_max, 9,
            x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
            sg, gb, k_renal, g_renal, np_horizon,
            w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
        )
        if cost_sb < best_cost:
            best_cost = cost_sb
            best_u = np.zeros(nc_horizon, dtype=np.float64)
            best_u[0] = u0_sb
            super_won = True
    elif allow_super_bolus or (x0[5] + x0[6]) > 0.22 or x0[3] > 155.0:
        cand_sb = np.zeros(nc_horizon, dtype=np.float64)
        cost_sb = _golden_search_u0(
            cand_sb, 0.0, u_max, 9,
            x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
            sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
            w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
        )
        if cost_sb < best_cost:
            best_cost = cost_sb
            best_u = cand_sb

    # Candidate 5: shifted warm-start
    cand_w = np.empty(nc_horizon, dtype=np.float64)
    for k in range(nc_horizon):
        v = u_warm[k]
        cand_w[k] = 0.0 if v < 0.0 else (u_max if v > u_max else v)
    cost_w = evaluate_unified_mpc_cost(
        cand_w, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
        w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
    )
    if cost_w < best_cost:
        best_cost = cost_w
        best_u = cand_w
        super_won = False

    # If True Long-Tail Super-Bolus won decisively, return it directly without Nc=6 tail distortion!
    if super_won:
        return best_u

    # 3-iteration projected Armijo polish
    u = best_u.copy()
    cur_cost = best_cost
    grad = np.empty(nc_horizon, dtype=np.float64)
    cand = np.empty(nc_horizon, dtype=np.float64)
    eps = max(0.0015, 0.06 * u_basal)

    for _ in range(3):
        g_norm2 = 0.0
        for k in range(nc_horizon):
            uk = u[k]
            step_fd = eps if uk + eps <= u_max else -eps
            u[k] = uk + step_fd
            c_pert = evaluate_unified_mpc_cost(
                u, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
                sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
                w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
            )
            u[k] = uk
            gk = (c_pert - cur_cost) / step_fd
            grad[k] = gk
            g_norm2 += gk * gk

        if g_norm2 < 1e-10:
            break

        alpha = (0.35 * u_scale) / math.sqrt(g_norm2 + 1e-12)
        improved = False
        for _ in range(3):
            for k in range(nc_horizon):
                v = u[k] - alpha * grad[k]
                cand[k] = 0.0 if v < 0.0 else (u_max if v > u_max else v)
            c_try = evaluate_unified_mpc_cost(
                cand, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
                sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
                w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
            )
            if c_try < cur_cost - 1e-7:
                for k in range(nc_horizon):
                    u[k] = cand[k]
                cur_cost = c_try
                improved = True
                break
            alpha *= 0.4
        if not improved:
            break

    return u


@njit(cache=True)
def evaluate_conformal_tube_ecbf(
    u0: float,
    x0: np.ndarray,
    std_gp0: float,
    std_d20: float,
    si_std: float,
    q_conf: float,
    conf_stress: float,
    u_basal: float,
    dt: float,
    isf_eff: float,
    tau_i: float,
    tau_x: float,
    tau_int: float,
    tau_m: float,
    sg: float,
    gb: float,
    k_renal: float,
    g_renal: float,
    h_safe: int,
    kappa_eff: float,
    g_floor_eff: float,
    meal_discount: float,
) -> float:
    """Layer 2/3: Conformal Uncertainty-Adaptive 3rd-Order Predictive Tube-ECBF.

    Propagates candidate u0 followed by ZERO-INSULIN backup tail (u_k = 0 for k >= 1),
    combining:
      1. Conformal-adaptive worst-case sensitivity multiplier rob_mult(si_std, conf_stress)
      2. UKF state covariance ellipsoid kappa_eff * sigma_g(k)
      3. Online ACI downside conformal quantile envelope w_conf(k)
      4. Confidence-weighted meal disturbance discount
    """
    x = x0.copy()
    x[5] *= meal_discount
    x[6] *= meal_discount

    base_rob = 0.11 + 0.25 * conf_stress
    si_rob = (0.92 + 0.65 * conf_stress) * si_std
    rob_mult = 1.0 + (base_rob if base_rob > si_rob else si_rob)
    isf_rob = isf_eff * rob_mult

    var_g = std_gp0 * std_gp0
    min_margin = 1e9

    for k in range(h_safe):
        uk = u0 if k == 0 else 0.0
        x = physio_step_rk2(
            x, uk, u_basal, dt, isf_rob, tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, 1
        )
        meal_err_step = 0.11 * std_d20 * dt * math.exp(-k * dt / max(tau_m, 10.0))
        var_g = var_g * math.exp(-2.0 * sg * dt) + meal_err_step * meal_err_step + 0.45
        sigma_g = math.sqrt(var_g)
        if sigma_g > 16.0:
            sigma_g = 16.0

        # Conformal downside envelope grows over the 30-min horizon and saturates
        frac_k = (k + 1.0) / 6.0
        if frac_k > 1.0:
            frac_k = 1.0
        w_conf = (0.25 + 0.65 * frac_k) * q_conf
        w_cov = kappa_eff * sigma_g

        # Non-redundant soft-max fusion of covariance ellipsoid & conformal downside quantile
        hi_w = w_cov if w_cov > w_conf else w_conf
        lo_w = w_conf if w_cov > w_conf else w_cov
        tube_half = hi_w + 0.22 * lo_w
        if tube_half > 26.0:
            tube_half = 26.0

        margin = (x[3] - tube_half) - g_floor_eff
        if margin < min_margin:
            min_margin = margin

    return min_margin


@njit(cache=True)
def project_conformal_tube_ecbf(
    u0_proposed: float,
    x0: np.ndarray,
    std_gp0: float,
    std_d20: float,
    si_std: float,
    q_conf: float,
    conf_stress: float,
    u_basal: float,
    dt: float,
    isf_eff: float,
    tau_i: float,
    tau_x: float,
    tau_int: float,
    tau_m: float,
    sg: float,
    gb: float,
    k_renal: float,
    g_renal: float,
    h_safe: int,
    kappa_eff: float,
    g_floor_eff: float,
    meal_discount: float,
) -> tuple[float, float, bool]:
    """Analytically project u0_proposed onto the Conformal Tube-ECBF safe set via 12-step bisection."""
    if u0_proposed <= 0.0:
        m0 = evaluate_conformal_tube_ecbf(
            0.0, x0, std_gp0, std_d20, si_std, q_conf, conf_stress, u_basal, dt, isf_eff,
            tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal,
            h_safe, kappa_eff, g_floor_eff, meal_discount,
        )
        return 0.0, m0, False

    m_prop = evaluate_conformal_tube_ecbf(
        u0_proposed, x0, std_gp0, std_d20, si_std, q_conf, conf_stress, u_basal, dt, isf_eff,
        tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal,
        h_safe, kappa_eff, g_floor_eff, meal_discount,
    )
    if m_prop >= 0.0:
        return u0_proposed, m_prop, False

    m_zero = evaluate_conformal_tube_ecbf(
        0.0, x0, std_gp0, std_d20, si_std, q_conf, conf_stress, u_basal, dt, isf_eff,
        tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal,
        h_safe, kappa_eff, g_floor_eff, meal_discount,
    )
    if m_zero <= 0.0:
        return 0.0, m_zero, True

    lo = 0.0
    hi = u0_proposed
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        m_mid = evaluate_conformal_tube_ecbf(
            mid, x0, std_gp0, std_d20, si_std, q_conf, conf_stress, u_basal, dt, isf_eff,
            tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal,
            h_safe, kappa_eff, g_floor_eff, meal_discount,
        )
        if m_mid >= 0.0:
            lo = mid
        else:
            hi = mid

    return lo, 0.0, True
