"""Layer 1: 7-State Identifiable Bergman-Hovorka + 2-Compartment Meal-Disturbance Adaptive UKF (UKF-DO).

State vector x (dim = 7):
    x[0] = I1   : Subcutaneous insulin compartment 1 (Units above/below steady basal)
    x[1] = I2   : Subcutaneous insulin compartment 2 (Units above/below steady basal)
    x[2] = X    : Remote insulin action (Units/min above/below steady basal)
    x[3] = Gp   : Latent plasma glucose (mg/dL) -- deconvolved from interstitial lag
    x[4] = Gint : Subcutaneous interstitial glucose (mg/dL) -- measured by CGM
    x[5] = D1   : Meal glucose absorption compartment 1 (mg/dL/min)
    x[6] = D2   : Meal glucose appearance rate into plasma (mg/dL/min)

100% Zero-Oracle: initialized ONLY from universal textbook human physiology (2-compartment
exchangeable glucose pool + clinical 1800-rule) and public clinical metadata (BW, CR, TDI, basal_rate).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from numba import njit


@njit(cache=True)
def physio_step_rk2(
    x: np.ndarray,
    u_rate: float,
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
    n_sub: int = 5,
) -> np.ndarray:
    """Integrate the 7-state identifiable Bergman-Hovorka + meal disturbance ODE over dt minutes."""
    h = dt / n_sub
    du = u_rate - u_basal
    inv_ti = 1.0 / tau_i
    inv_tx = 1.0 / tau_x
    inv_tint = 1.0 / tau_int
    inv_tm = 1.0 / tau_m

    I1 = x[0]
    I2 = x[1]
    X = x[2]
    Gp = x[3]
    Gint = x[4]
    D1 = x[5]
    D2 = x[6]

    for _ in range(n_sub):
        gp_c = Gp if Gp > 25.0 else 25.0
        phi = (gp_c / (gp_c + 120.0)) * (255.0 / 135.0)
        if phi < 0.45:
            phi = 0.45
        elif phi > 1.40:
            phi = 1.40
        renal = k_renal * (Gp - g_renal) if Gp > g_renal else 0.0

        dI1_1 = du - I1 * inv_ti
        dI2_1 = (I1 - I2) * inv_ti
        dX_1 = (I2 * inv_ti - X) * inv_tx
        dGp_1 = -sg * (Gp - gb) - isf_eff * phi * X + D2 - renal
        dGint_1 = (Gp - Gint) * inv_tint
        dD1_1 = -D1 * inv_tm
        dD2_1 = (D1 - D2) * inv_tm

        mI1 = I1 + 0.5 * h * dI1_1
        mI2 = I2 + 0.5 * h * dI2_1
        mX = X + 0.5 * h * dX_1
        mGp = Gp + 0.5 * h * dGp_1
        if mGp < 15.0:
            mGp = 15.0
        mGint = Gint + 0.5 * h * dGint_1
        if mGint < 15.0:
            mGint = 15.0
        mD1 = D1 + 0.5 * h * dD1_1
        if mD1 < 0.0:
            mD1 = 0.0
        mD2 = D2 + 0.5 * h * dD2_1
        if mD2 < 0.0:
            mD2 = 0.0

        mgp_c = mGp if mGp > 25.0 else 25.0
        phi2 = (mgp_c / (mgp_c + 120.0)) * (255.0 / 135.0)
        if phi2 < 0.45:
            phi2 = 0.45
        elif phi2 > 1.40:
            phi2 = 1.40
        renal2 = k_renal * (mGp - g_renal) if mGp > g_renal else 0.0

        dI1_2 = du - mI1 * inv_ti
        dI2_2 = (mI1 - mI2) * inv_ti
        dX_2 = (mI2 * inv_ti - mX) * inv_tx
        dGp_2 = -sg * (mGp - gb) - isf_eff * phi2 * mX + mD2 - renal2
        dGint_2 = (mGp - mGint) * inv_tint
        dD1_2 = -mD1 * inv_tm
        dD2_2 = (mD1 - mD2) * inv_tm

        I1 += h * dI1_2
        I2 += h * dI2_2
        X += h * dX_2
        Gp += h * dGp_2
        Gint += h * dGint_2
        D1 += h * dD1_2
        D2 += h * dD2_2

        if Gp < 15.0:
            Gp = 15.0
        elif Gp > 600.0:
            Gp = 600.0
        if Gint < 15.0:
            Gint = 15.0
        elif Gint > 600.0:
            Gint = 600.0
        if D1 < 0.0:
            D1 = 0.0
        if D2 < 0.0:
            D2 = 0.0

    out = np.empty(7, dtype=np.float64)
    out[0] = I1
    out[1] = I2
    out[2] = X
    out[3] = Gp
    out[4] = Gint
    out[5] = D1
    out[6] = D2
    return out


@njit(cache=True)
def propagate_sigmas_rk2(
    sigmas: np.ndarray,
    u_rate: float,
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
    n_sub: int = 5,
) -> np.ndarray:
    """Propagate all 2n+1 UKF sigma points in a single Numba call (eliminates Python loop overhead)."""
    m = sigmas.shape[0]
    prop = np.empty((m, 7), dtype=np.float64)
    for i in range(m):
        prop[i] = physio_step_rk2(
            sigmas[i], u_rate, u_basal, dt, isf_eff,
            tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, n_sub,
        )
    return prop


@dataclass
class PhysioModelParams:
    """Universal T1D physiological prior scaled ONLY from public clinical metadata (TDI, CR, BW, basal)."""

    u_basal: float  # U/min
    bw: float  # Body weight (kg)
    isf_0: float  # 2-compartment exchangeable-pool consistent ISF (mg/dL per U)
    k_carb: float  # Consistent net glucose load per gram carb (mg/dL/g)
    tau_i: float = 52.0  # Subcutaneous insulin transport time constant (min)
    tau_x: float = 24.0  # Remote insulin action lag (min)
    tau_int: float = 12.0  # Interstitial CGM lag + ZOH averaging lag (min)
    tau_m: float = 34.0  # 2-compartment meal absorption time constant (min)
    sg: float = 0.0014  # True T1D insulin-independent glucose effectiveness (1/min)
    gb: float = 128.0  # Fasting basal equilibrium target (mg/dL)
    k_renal: float = 0.0005  # Physiological renal glucose clearance above threshold (1/min)
    g_renal: float = 200.0  # Physiological renal threshold (mg/dL)

    @classmethod
    def from_clinical(cls, tdi: float, cr: float, cf: float, bw: float, basal_rate: float) -> "PhysioModelParams":
        # Two-compartment exchangeable glucose pool (V_eff ~ 2.6 dL/kg, gut bioavailability f ~ 0.90):
        #   k_carb_pool = 900 / (2.6 * BW) ~ 345 / BW mg/dL per g carb
        # Blended with clinical 1800/TDI rule; enforcing k_carb = 0.94 * isf_0 / CR guarantees
        # exact carb-ratio mass conservation across all body weights (23 kg children to 111 kg adults).
        bw_safe = max(bw, 15.0)
        cr_safe = max(cr, 3.0)
        isf_1800 = 1800.0 / max(tdi, 8.0)
        isf_pool = (345.0 / bw_safe) * cr_safe
        isf_0 = 0.28 * isf_1800 + 0.72 * isf_pool
        k_carb = 0.94 * (isf_0 / cr_safe)
        return cls(
            u_basal=basal_rate,
            bw=bw_safe,
            isf_0=isf_0,
            k_carb=k_carb,
        )


class AdaptivePhysioUKF:
    """7-State Unscented Kalman Filter with Meal-Disturbance Observer, Mahalanobis Gating, and Online S_I."""

    def __init__(
        self,
        params: PhysioModelParams,
        enable_online_si: bool = True,
        enable_meal_inflation: bool = True,
        enable_outlier_gating: bool = True,
    ):
        self.p = params
        self.enable_online_si = enable_online_si
        self.enable_meal_inflation = enable_meal_inflation
        self.enable_outlier_gating = enable_outlier_gating

        self.n = 7
        alpha = 0.25
        beta = 2.0
        kappa = 0.0
        lam = alpha * alpha * (self.n + kappa) - self.n
        self._gamma = math.sqrt(self.n + lam)
        self._wm = np.full(2 * self.n + 1, 0.5 / (self.n + lam), dtype=np.float64)
        self._wc = np.full(2 * self.n + 1, 0.5 / (self.n + lam), dtype=np.float64)
        self._wm[0] = lam / (self.n + lam)
        self._wc[0] = lam / (self.n + lam) + (1.0 - alpha * alpha + beta)

        self.r_meas = 50.0
        # Meal disturbance scale proportional to net carb sensitivity (ref ~ 4.0 mg/dL/g)
        self._meal_scale = max(0.7, min(2.6, self.p.k_carb / 4.0))
        self.reset()

    def reset(self, init_cgm: float = 135.0) -> None:
        self.x = np.array([0.0, 0.0, 0.0, init_cgm, init_cgm, 0.0, 0.0], dtype=np.float64)
        d_var0 = (0.08 * self._meal_scale) ** 2
        self.P = np.diag([0.03, 0.03, 1e-5, 90.0, 64.0, d_var0, d_var0]).astype(np.float64)
        self.si_hat = 1.0
        self.si_var = 0.065  # Higher initial uncertainty -> conservative Day-1 adaptive tube before RLS converges!
        self._psi_int = 0.0
        self._initialized = False
        self._prev_cgm = init_cgm
        self._prev_prev_cgm = init_cgm
        self._pos_innov_streak = 0
        self._neg_outlier_streak = 0
        self._meal_boost_steps = 0
        self._dropout_streak = 0
        self._announced_meal_cooldown = 0
        self.last_innovation = 0.0
        self.last_mahalanobis = 0.0
        self.last_outlier_gated = False
        self.is_announced_meal_active = False

    @property
    def isf_eff(self) -> float:
        return self.p.isf_0 * self.si_hat

    @property
    def iob_units(self) -> float:
        return float(self.x[0] + self.x[1] + self.p.tau_x * self.x[2])

    def inject_announced_meal(self, carbs_g: float) -> None:
        """Feedforward meal impulse in Hybrid Closed-Loop (MA) mode ONLY."""
        if carbs_g <= 0.0:
            return
        d_imp = (carbs_g * self.p.k_carb) / self.p.tau_m
        self.x[5] += d_imp
        self.P[5, 5] += (0.24 * d_imp) ** 2
        self._announced_meal_cooldown = 20
        self.is_announced_meal_active = True

    def _base_process_noise(self, meal_factor: float) -> np.ndarray:
        q_i = (0.025 * max(self.p.u_basal * 60.0, 0.20)) ** 2
        s_d1 = 0.065 * self._meal_scale
        s_d2 = 0.035 * self._meal_scale
        q_d1 = (s_d1 ** 2) * meal_factor
        q_d2 = (s_d2 ** 2) * max(1.0, 0.50 * meal_factor)
        return np.diag([q_i, q_i, (q_i / (self.p.tau_i * self.p.tau_i)) + 1e-7, 6.0, 2.0, q_d1, q_d2])

    def _sigma_points(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        P_sym = 0.5 * (P + P.T)
        jitter = 1e-9
        for _ in range(6):
            try:
                L = np.linalg.cholesky(P_sym + jitter * np.eye(self.n))
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        else:
            eigvals, eigvecs = np.linalg.eigh(P_sym)
            eigvals = np.maximum(eigvals, 1e-8)
            L = eigvecs @ np.diag(np.sqrt(eigvals))

        sigmas = np.empty((2 * self.n + 1, self.n), dtype=np.float64)
        sigmas[0] = x
        scaled = self._gamma * L
        for i in range(self.n):
            sigmas[1 + i] = x + scaled[:, i]
            sigmas[1 + self.n + i] = x - scaled[:, i]
        return sigmas

    def step(self, cgm: float, prev_u_rate: float, dt: float, announced_carbs_g: float = 0.0) -> np.ndarray:
        """Run one UKF predict + outlier-gated update + clean euglycemic online S_I adaptation."""
        is_valid_cgm = not math.isnan(cgm)

        if not self._initialized:
            if is_valid_cgm:
                self.x[3] = cgm
                self.x[4] = cgm
                self._prev_cgm = cgm
                self._prev_prev_cgm = cgm
                self._initialized = True
            if announced_carbs_g > 0.0:
                self.inject_announced_meal(announced_carbs_g)
            return self.x.copy()

        if announced_carbs_g > 0.0:
            self.inject_announced_meal(announced_carbs_g)
        if self._announced_meal_cooldown > 0:
            self._announced_meal_cooldown -= 1
        else:
            self.is_announced_meal_active = False

        # 1. Innovation-triggered 10-15 min unannounced meal disturbance detection
        meal_factor = 1.0
        if self.enable_meal_inflation and is_valid_cgm:
            raw_slope = (cgm - self._prev_cgm) / max(dt, 1.0)
            roc_10m = (cgm - self._prev_prev_cgm) / max(2.0 * dt, 1.0)
            x_quick = physio_step_rk2(
                self.x,
                prev_u_rate,
                self.p.u_basal,
                dt,
                self.isf_eff,
                self.p.tau_i,
                self.p.tau_x,
                self.p.tau_int,
                self.p.tau_m,
                self.p.sg,
                self.p.gb,
                self.p.k_renal,
                self.p.g_renal,
                5,
            )
            quick_innov = cgm - x_quick[4]

            meal_eligible = (cgm > 112.0) or (roc_10m > 1.1 and raw_slope > 1.1)
            innov_req = 10.5 if self._announced_meal_cooldown > 0 else 2.8
            slope_req = 1.25 if self._announced_meal_cooldown > 0 else 0.45

            if meal_eligible and quick_innov > innov_req and roc_10m > slope_req and raw_slope > 0.35:
                self._pos_innov_streak += 1
            else:
                self._pos_innov_streak = max(0, self._pos_innov_streak - 1)

            if (
                self._pos_innov_streak >= 2
                or (meal_eligible and quick_innov > (innov_req + 1.8) and raw_slope > 0.80 and roc_10m > 0.60)
            ):
                self._meal_boost_steps = 5
                meal_factor = 300.0
            elif self._meal_boost_steps > 0 and raw_slope > 0.05:
                self._meal_boost_steps -= 1
                meal_factor = 75.0
            elif quick_innov < -3.0 and (self.x[5] > 0.08 * self._meal_scale or self.x[6] > 0.08 * self._meal_scale):
                meal_factor = 60.0
                self._meal_boost_steps = 0

        # 2. UKF Sigma-Point Prediction (single Numba C-speed call)
        sigmas = self._sigma_points(self.x, self.P)
        isf_e = self.isf_eff
        prop = propagate_sigmas_rk2(
            sigmas,
            prev_u_rate,
            self.p.u_basal,
            dt,
            isf_e,
            self.p.tau_i,
            self.p.tau_x,
            self.p.tau_int,
            self.p.tau_m,
            self.p.sg,
            self.p.gb,
            self.p.k_renal,
            self.p.g_renal,
            5,
        )

        x_pred = np.dot(self._wm, prop)
        Q = self._base_process_noise(meal_factor)
        diff = prop - x_pred
        P_pred = (diff.T * self._wc) @ diff + Q
        P_pred = 0.5 * (P_pred + P_pred.T)

        gp_c = max(float(x_pred[3]), 35.0)
        phi = float(np.clip((gp_c / (gp_c + 120.0)) * (255.0 / 135.0), 0.45, 1.40))
        x_pos = max(0.0, float(x_pred[2]))
        psi_raw = -self.p.isf_0 * phi * x_pos * dt
        alpha_lag = dt / (self.p.tau_int + dt)
        self._psi_int = (1.0 - alpha_lag) * self._psi_int + alpha_lag * psi_raw

        # 3. Measurement Update (dropout handling + Mahalanobis compression-low gating)
        self.last_outlier_gated = False
        if not is_valid_cgm:
            self._dropout_streak += 1
            self.x = x_pred
            self.P = P_pred
            self.last_innovation = 0.0
            self.last_mahalanobis = 0.0
            return self.x.copy()

        self._dropout_streak = 0
        y_pred = float(x_pred[4])
        innov = cgm - y_pred
        s_nom = float(P_pred[4, 4]) + self.r_meas
        z_maha = innov / math.sqrt(max(s_nom, 1e-6))
        self.last_innovation = innov
        self.last_mahalanobis = z_maha

        r_eff = self.r_meas
        if self.enable_outlier_gating:
            expected_drop_rate = max(0.0, isf_e * max(float(x_pred[2]), 0.0))
            if innov < -16.0 and z_maha < -2.2 and expected_drop_rate < 2.2:
                self._neg_outlier_streak += 1
                if self._neg_outlier_streak <= 7:
                    r_eff = self.r_meas * (1.0 + 14.0 * z_maha * z_maha)
                    self.last_outlier_gated = True
            else:
                self._neg_outlier_streak = 0
                if abs(z_maha) > 4.5:
                    r_eff = self.r_meas * (abs(z_maha) / 3.0) ** 2

        S = float(P_pred[4, 4]) + r_eff
        K = P_pred[:, 4] / S
        x_upd = x_pred + K * innov
        P_upd = P_pred - np.outer(K, K) * S
        P_upd = 0.5 * (P_upd + P_upd.T)

        d1_max = 12.0 * self._meal_scale
        d2_max = 9.0 * self._meal_scale
        x_upd[3] = float(np.clip(x_upd[3], 25.0, 580.0))
        x_upd[4] = float(np.clip(x_upd[4], 25.0, 580.0))
        x_upd[5] = float(np.clip(x_upd[5], 0.0, d1_max))
        x_upd[6] = float(np.clip(x_upd[6], 0.0, d2_max))

        if not self.is_announced_meal_active and cgm < 118.0 and (cgm - self._prev_cgm) <= 1.2:
            x_upd[5] *= 0.65
            x_upd[6] *= 0.80

        for idx in range(self.n):
            if P_upd[idx, idx] < 1e-8:
                P_upd[idx, idx] = 1e-8

        self.x = x_upd
        self.P = P_upd

        # 4. Bounded Phase-Aligned Online Insulin Sensitivity Adaptation (Forgetting-Factor RLS)
        #    Clean euglycemic window (78-190 mg/dL) with positive active bolus (X > 0.0025),
        #    plus asymmetric hypo-safety upward correction (never fooled by post-meal spikes!).
        d_thresh = 0.20 * self._meal_scale
        if self.enable_online_si and not self.last_outlier_gated and abs(z_maha) < 3.2:
            if (
                float(x_pred[2]) > 0.0025
                and self._psi_int < -1.0
                and 78.0 <= self.x[3] <= 190.0
                and self.x[5] < d_thresh
                and self.x[6] < d_thresh
            ):
                psi = self._psi_int
                lam_rls = 0.993
                r_rls = 165.0
                p_rls = self.si_var / lam_rls
                denom = r_rls + p_rls * psi * psi
                k_rls = (p_rls * psi) / denom
                d_si = float(np.clip(k_rls * innov, -0.025, 0.025))
                if self.x[3] < 102.0 and d_si < 0.0:
                    d_si = 0.0
                self.si_hat = float(np.clip(self.si_hat + d_si, 0.62, 1.95))
                self.si_var = float(np.clip((1.0 - k_rls * psi) * p_rls, 0.008, 0.10))
            elif self.x[3] < 76.0 and self.iob_units > 0.20 and innov < -0.5:
                self.si_hat = float(np.clip(self.si_hat + 0.025, 0.62, 1.95))

        self._prev_prev_cgm = self._prev_cgm
        self._prev_cgm = cgm
        return self.x.copy()
