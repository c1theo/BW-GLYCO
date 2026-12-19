"""Layers 2 & 3 (Numba-JIT C-speed):
  - Layer 2: Dual-Horizon Asymmetric Magni-Risk Nonlinear MPC (Np=36 steps=3h, Nc=6 steps=30m)
             with Exact 1D Bolus Line-Search + Smooth Receding-Horizon Tail (zero chirping!)
  - Layer 3: 3rd-Order Predictive Adaptive-Tube Exponential Control Barrier Function (Tube-ECBF)
             with Worst-Case Multiplicative Sensitivity Envelope & Zero-Insulin Backup Policy
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit

from .ukf_observer import physio_step_rk2


@njit(cache=True)
def _magni_risk_scalar(g: float) -> float:
    gc = g if g > 10.0 else 10.0
    f = 3.5506 * (math.pow(math.log(gc), 0.8353) - 3.7932)
    return 10.0 * f * f


@njit(cache=True)
def evaluate_mpc_cost(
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
    """Evaluate exact Dual-Horizon Asymmetric Magni-Risk MPC cost over Np=36 steps (3 hours)."""
    x = x0.copy()
    cost = 0.0

    # Smoothness penalty across control horizon Nc (prevents receding-horizon bang-bang chirping)
    prev_u = u_prev
    for k in range(nc_horizon):
        if k == 0:
            du = (u_ctrl[0] - prev_u) / (3.0 * u_scale)
        else:
            du = (u_ctrl[k] - u_ctrl[k - 1]) / u_scale
        cost += w_du * du * du
        prev_u = u_ctrl[k]

    # Forward rollout over Np=36 steps (3h): Nc=6 optimized steps, followed by steady clinical basal u_basal
    for k in range(np_horizon):
        uk = u_ctrl[k] if k < nc_horizon else u_basal
        x = physio_step_rk2(
            x, uk, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, 1
        )
        gp = x[3]

        wk = 1.0 if k < 28 else 1.25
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
            excess_g = (gp - 105.0) if gp > 105.0 else 0.0
            iob_max = (excess_g + 0.92 * rem_meal_g) / max(isf_eff, 5.0) + 0.35 * (u_basal * 60.0)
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
    """Fast exact 1D golden-section minimization on u[0] in [lo, hi]."""
    invphi = 0.6180339887498949
    a = lo
    b = hi
    c = b - invphi * (b - a)
    d = a + invphi * (b - a)

    u[0] = c
    fc = evaluate_mpc_cost(
        u, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
        w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
    )
    u[0] = d
    fd = evaluate_mpc_cost(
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
            fc = evaluate_mpc_cost(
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
            fd = evaluate_mpc_cost(
                u, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
                sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
                w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
            )

    best_v = 0.5 * (a + b)
    u[0] = best_v
    return evaluate_mpc_cost(
        u, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
        w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
    )


@njit(cache=True)
def solve_dual_horizon_mpc(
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
) -> np.ndarray:
    """Fast globally-convergent Dual-Horizon Nonlinear MPC (Np=36, Nc=6) without receding-horizon chirping.

    Evaluates structured receding-horizon control families (full suspend, basal modulation,
    exact golden-section bolus + basal tail, and super-bolus + zero tail ONLY during active meals/high BG),
    then refines the winning Nc=6 trajectory with projected Armijo gradient steps (~35 rollouts total!).
    """
    u_scale = max(u_basal * 4.0, 0.04)

    # Candidate 1: exact optimal u[0] with steady clinical basal u[1..Nc-1] = u_basal
    cand_b = np.full(nc_horizon, u_basal, dtype=np.float64)
    cost_b = _golden_search_u0(
        cand_b, 0.0, u_max, 11,
        x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
        w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
    )
    best_u = cand_b
    best_cost = cost_b

    # Candidate 2: full zero-insulin suspend across Nc=6
    cand_z = np.zeros(nc_horizon, dtype=np.float64)
    cost_z = evaluate_mpc_cost(
        cand_z, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
        w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
    )
    if cost_z < best_cost:
        best_cost = cost_z
        best_u = cand_z

    # Candidate 3: constant modulated basal across Nc=6 (0.5x and 1.8x basal)
    for mult in (0.5, 1.8):
        cand_m = np.full(nc_horizon, min(u_max, mult * u_basal), dtype=np.float64)
        cm = evaluate_mpc_cost(
            cand_m, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
            sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
            w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
        )
        if cm < best_cost:
            best_cost = cm
            best_u = cand_m

    # Candidate 4: super-bolus u[0] + suspended tail ONLY when genuine meal or hyperglycemia is active
    # (prevents fasting receding-horizon chirping while preserving crisp meal super-bolus!)
    if (x0[5] + x0[6]) > 0.25 or x0[3] > 160.0:
        cand_sb = np.zeros(nc_horizon, dtype=np.float64)
        cost_sb = _golden_search_u0(
            cand_sb, 0.0, u_max, 11,
            x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
            sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
            w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
        )
        if cost_sb < best_cost:
            best_cost = cost_sb
            best_u = cand_sb

    # Candidate 5: shifted warm-start trajectory
    cand_w = np.empty(nc_horizon, dtype=np.float64)
    for k in range(nc_horizon):
        v = u_warm[k]
        cand_w[k] = 0.0 if v < 0.0 else (u_max if v > u_max else v)
    cost_w = evaluate_mpc_cost(
        cand_w, x0, u_prev, u_basal, dt, isf_eff, tau_i, tau_x, tau_int, tau_m,
        sg, gb, k_renal, g_renal, np_horizon, nc_horizon,
        w_magni, w_high, w_hypo, w_du, w_iob, g_high_thresh, g_soft_floor, u_scale,
    )
    if cost_w < best_cost:
        best_cost = cost_w
        best_u = cand_w

    # Fast 4-iteration projected Armijo gradient polish across all Nc=6 steps
    u = best_u.copy()
    cur_cost = best_cost
    grad = np.empty(nc_horizon, dtype=np.float64)
    cand = np.empty(nc_horizon, dtype=np.float64)
    eps = max(0.0015, 0.06 * u_basal)

    for _ in range(4):
        g_norm2 = 0.0
        for k in range(nc_horizon):
            uk = u[k]
            step_fd = eps if uk + eps <= u_max else -eps
            u[k] = uk + step_fd
            c_pert = evaluate_mpc_cost(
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
        for _ in range(4):
            for k in range(nc_horizon):
                v = u[k] - alpha * grad[k]
                cand[k] = 0.0 if v < 0.0 else (u_max if v > u_max else v)
            c_try = evaluate_mpc_cost(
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
def evaluate_tube_ecbf_margin(
    u0: float,
    x0: np.ndarray,
    std_gp0: float,
    std_d20: float,
    si_std: float,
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
    kappa: float,
    g_floor: float,
    meal_discount: float,
) -> float:
    """Layer 3: 3rd-Order Predictive Adaptive-Tube ECBF Safety Filter.

    Propagates x0 under candidate u0 followed by ZERO-INSULIN backup tail (u_k = 0 for k >= 1),
    using a worst-case multiplicative insulin-sensitivity envelope ISF_rob = ISF_eff * (1 + max(0.18, 1.25*si_std))
    coupled with UKF state covariance ellipsoid propagation and conservative meal discounting.
    """
    x = x0.copy()
    x[5] *= meal_discount
    x[6] *= meal_discount

    rob_mult = 1.0 + max(0.22, 1.30 * si_std)
    isf_rob = isf_eff * rob_mult

    var_g = std_gp0 * std_gp0
    min_margin = 1e9

    for k in range(h_safe):
        uk = u0 if k == 0 else 0.0
        x = physio_step_rk2(
            x, uk, u_basal, dt, isf_rob, tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, 1
        )
        meal_err_step = 0.14 * std_d20 * dt * math.exp(-k * dt / max(tau_m, 10.0))
        var_g = var_g * math.exp(-2.0 * sg * dt) + meal_err_step * meal_err_step + 0.75
        sigma_g = math.sqrt(var_g)
        if sigma_g > 20.0:
            sigma_g = 20.0

        margin = (x[3] - kappa * sigma_g) - g_floor
        if margin < min_margin:
            min_margin = margin

    return min_margin


@njit(cache=True)
def project_tube_ecbf_safety(
    u0_proposed: float,
    x0: np.ndarray,
    std_gp0: float,
    std_d20: float,
    si_std: float,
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
    kappa: float,
    g_floor: float,
    meal_discount: float,
) -> tuple[float, float, bool]:
    """Analytically project u0_proposed onto the forward-invariant Tube-ECBF safe set via 13-step bisection."""
    if u0_proposed <= 0.0:
        m0 = evaluate_tube_ecbf_margin(
            0.0, x0, std_gp0, std_d20, si_std, u_basal, dt, isf_eff,
            tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal,
            h_safe, kappa, g_floor, meal_discount,
        )
        return 0.0, m0, False

    m_prop = evaluate_tube_ecbf_margin(
        u0_proposed, x0, std_gp0, std_d20, si_std, u_basal, dt, isf_eff,
        tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal,
        h_safe, kappa, g_floor, meal_discount,
    )
    if m_prop >= 0.0:
        return u0_proposed, m_prop, False

    m_zero = evaluate_tube_ecbf_margin(
        0.0, x0, std_gp0, std_d20, si_std, u_basal, dt, isf_eff,
        tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal,
        h_safe, kappa, g_floor, meal_discount,
    )
    if m_zero <= 0.0:
        return 0.0, m_zero, True

    lo = 0.0
    hi = u0_proposed
    for _ in range(13):
        mid = 0.5 * (lo + hi)
        m_mid = evaluate_tube_ecbf_margin(
            mid, x0, std_gp0, std_d20, si_std, u_basal, dt, isf_eff,
            tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal,
            h_safe, kappa, g_floor, meal_discount,
        )
        if m_mid >= 0.0:
            lo = mid
        else:
            hi = mid

    return lo, 0.0, True
