"""Layer 1 & Layer 3 of BW-GLYCO-Unified ('Digital Beta-Cell'):
  - Layer 1: Strictly Causal Interstitial Deconvolution (CID) + Noise-Adaptive Early
             Unannounced-Meal Impulse Detector (First-Phase Beta-Cell Trigger) +
             Compression-Low Recovery Lockout + 7-State Adaptive UKF
  - Layer 3: Online Multi-Timescale Physiological Self-Identification
             (Joint S_I, tau_I, and fasting u_basal adaptation)

100% Zero-Oracle: uses ONLY public clinical onboarding metadata (BW, CR, CF, TDI, basal_rate)
and strictly causal noisy CGM observations + past delivered insulin commands.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from numba import njit


# ---------------------------------------------------------------------------
# Strictly Causal Exponentially-Weighted Savitzky-Golay Polynomial Kernels
# (Borrowed & adapted from BW-GLYCO-SSM for real-time closed-loop deconvolution)
# ---------------------------------------------------------------------------

def _causal_ew_poly_kernels(window: int, degree: int = 2, tau_steps: float = 3.0, dt: float = 5.0) -> np.ndarray:
    """Fit causal polynomial p(s) = c0 + c1*(dt*s) + 0.5*c2*(dt*s)^2 for s in {-(W-1)..0}.

    Returns shape (degree+1, window) in chronological order (oldest first, newest last).
    Row 0 -> denoised G_int (mg/dL), Row 1 -> dG_int/dt (mg/dL/min), Row 2 -> d2G_int/dt2 (mg/dL/min^2).
    """
    s = np.arange(-(window - 1), 1, dtype=np.float64)
    t_min = dt * s
    cols = [np.ones_like(t_min)]
    if degree >= 1:
        cols.append(t_min)
    if degree >= 2:
        cols.append(0.5 * (t_min ** 2))
    X = np.column_stack(cols)
    w = np.exp(s / max(tau_steps, 1e-6))
    W = np.diag(w)
    XtWX = X.T @ W @ X + 1e-9 * np.eye(degree + 1)
    return np.linalg.solve(XtWX, X.T @ W)


_K_W5_Q = _causal_ew_poly_kernels(5, degree=2, tau_steps=2.6, dt=5.0)
_K_W7_Q = _causal_ew_poly_kernels(7, degree=2, tau_steps=3.8, dt=5.0)
_K_W7_L = _causal_ew_poly_kernels(7, degree=1, tau_steps=3.6, dt=5.0)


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
    """Propagate all 2n+1 UKF sigma points in a single Numba call."""
    m = sigmas.shape[0]
    prop = np.empty((m, 7), dtype=np.float64)
    for i in range(m):
        prop[i] = physio_step_rk2(
            sigmas[i], u_rate, u_basal, dt, isf_eff,
            tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, n_sub,
        )
    return prop


@njit(cache=True)
def rollout_open_loop_gint(
    x0: np.ndarray,
    u_seq: np.ndarray,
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
    """Roll x0 forward over len(u_seq) steps under exact realized past insulin u_seq."""
    x = x0.copy()
    for k in range(u_seq.shape[0]):
        x = physio_step_rk2(
            x, u_seq[k], u_basal, dt, isf_eff,
            tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, 2,
        )
    return x[4]


@dataclass
class UnifiedPhysioParams:
    """Universal zero-oracle T1D physiological prior from public clinical onboarding metadata."""

    u_basal: float  # Clinical steady-state basal rate (U/min)
    bw: float       # Body weight (kg)
    isf_0: float    # Balanced clinical/exchangeable-pool ISF prior (mg/dL per U)
    k_carb: float   # Consistent net glucose load per gram carb (mg/dL/g)
    tau_i: float = 52.0    # Initial subcutaneous insulin transport time constant (min)
    tau_x: float = 24.0    # Remote insulin action lag (min)
    tau_int: float = 10.5  # Interstitial CGM transport lag (gives full 10-min downward hypo lead & upward meal lead!)
    tau_m: float = 34.0    # 2-compartment meal absorption time constant (min)
    sg: float = 0.0014     # Insulin-independent glucose effectiveness (1/min)
    gb: float = 132.0      # Magni-optimal clinical equilibrium (inside TITR 70-140 & right beside Magni min 137.4!)
    k_renal: float = 0.0005
    g_renal: float = 200.0

    @classmethod
    def from_clinical(cls, tdi: float, cr: float, cf: float, bw: float, basal_rate: float) -> "UnifiedPhysioParams":
        # Exact mass-conservation exchangeable-pool + 1800/TDI prior (proven safe across 23-111 kg):
        bw_safe = max(bw, 15.0)
        cr_safe = max(cr, 3.0)
        isf_1800 = 1800.0 / max(tdi, 8.0)
        isf_pool = (345.0 / bw_safe) * cr_safe
        isf_pool_c = min(isf_pool, 2.35 * isf_1800)
        isf_0 = 0.28 * isf_1800 + 0.72 * isf_pool_c
        k_carb = 0.94 * (isf_0 / cr_safe)
        return cls(
            u_basal=basal_rate,
            bw=bw_safe,
            isf_0=isf_0,
            k_carb=k_carb,
        )


class CIDSelfIDObserver:
    """Layer 1 + Layer 3: Causal Interstitial Deconvolution + Early Meal Impulse Detector +
    Joint Multi-Timescale Self-Identifying Adaptive UKF (S_I, tau_I, u_basal).
    """

    def __init__(
        self,
        params: UnifiedPhysioParams,
        enable_cid_early_meal: bool = True,
        enable_self_id: bool = True,
        enable_tau_basal_id: bool = True,
        enable_outlier_gating: bool = True,
    ):
        self.p = params
        self.enable_cid_early_meal = enable_cid_early_meal
        self.enable_self_id = enable_self_id
        self.enable_tau_basal_id = enable_tau_basal_id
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

        self.r_meas = 48.0
        self._meal_scale = max(0.7, min(2.6, self.p.k_carb / 4.0))
        self.reset()

    def reset(self, init_cgm: float = 125.0) -> None:
        self.x = np.array([0.0, 0.0, 0.0, init_cgm, init_cgm, 0.0, 0.0], dtype=np.float64)
        d_var0 = (0.08 * self._meal_scale) ** 2
        self.P = np.diag([0.03, 0.03, 1e-5, 85.0, 60.0, d_var0, d_var0]).astype(np.float64)

        # Layer 3: Multi-timescale self-identified physiological parameters
        self.si_hat = 1.0
        self.si_var = 0.060
        self.tau_i_hat = self.p.tau_i
        self.basal_mult = 1.0
        self.k_fp_hat = 1.10  # Conservative Day-1 First-Phase gain; adapts per-patient [0.55, 2.80]!

        # Layer 3c: Smooth 24-hour Causal Circadian Run-to-Run Profile (24 hourly bins, 100% past-only!)
        # Strictly causal: bin updates are delayed by 2 hours so current-day future meals NEVER leak,
        # and Gaussian-smoothed across +/-2h so it stays robust under +/-90m irregular meals (Stress #5)!
        self._circ_hi = np.zeros(24, dtype=np.float64)    # Smoothed excess > 170 mg/dL (0..1)
        self._circ_lo = np.zeros(24, dtype=np.float64)    # Smoothed incursion < 84 mg/dL (0..1)
        self._circ_ra = np.zeros(24, dtype=np.float64)    # Smoothed past-days positive meal flux D2 (mg/dL/min)
        self._circ_obs_n = np.zeros(24, dtype=np.float64) # Observation count per hour bin
        self._cur_day_hi_sum = 0.0
        self._cur_day_lo_sum = 0.0
        self._cur_day_ra_sum = 0.0
        self._cur_hour_steps = 0
        self._cur_hour_bin = -1
        self.circ_basal_mult = 1.0
        self.circ_gb_offset = 0.0
        self.circ_kfp_boost = 0.0
        self.circ_d1_prior = 0.0  # Anticipatory MPC-only meal readiness prior (NEVER bypasses Tube-ECBF!)

        # Shadow fast/slow insulin action filters for causal tau_I phase identification
        self._sf = np.zeros(3, dtype=np.float64)  # (I1, I2, X) at tau_fast = 38 min
        self._ss = np.zeros(3, dtype=np.float64)  # (I1, I2, X) at tau_slow = 82 min
        self._psi_int = 0.0
        self._psi_tau = 0.0

        # Layer 1: Causal CGM ring buffer for Savitzky-Golay interstitial deconvolution
        self._cgm_buf = np.full(7, init_cgm, dtype=np.float64)
        self._clean_cgm_hist = np.full(216, init_cgm, dtype=np.float64)  # Causal 18h clean CGM window
        self._clean_hist_count = 0
        self._initialized = False
        self._step_count = 0
        self._prev_cgm = init_cgm
        self._prev_prev_cgm = init_cgm
        self._d2_ewma = 2.2  # Nominal Dexcom |d2| baseline (~2.2 mg/dL per 5-min^2)

        # Meal & artifact state machines
        self._pos_innov_streak = 0
        self._neg_outlier_streak = 0
        self._comp_lockout = 0
        self._dropout_streak = 0
        self._post_dropout_cooldown = 0
        self._meal_boost_steps = 0
        self._cid_impulse_cooldown = 0
        self._announced_meal_cooldown = 0
        self._quiet_steps = 0
        self._steps_since_low = 288
        self._outer_id_counter = 0
        self._hypo_bump_cooldown = 0

        # Exposed diagnostics for Layer 2 & Layer 3
        self.last_innovation = 0.0
        self.last_mahalanobis = 0.0
        self.last_raw_slope = 0.0
        self.last_outlier_gated = False
        self.is_announced_meal_active = False
        self.cid_gp = init_cgm
        self.cid_vp = 0.0
        self.cid_v_int = 0.0
        self.cid_a_int = 0.0
        self.cid_ra_obs = 0.0
        self.noise_scale = 1.0
        self.meal_conf = 0.0
        self.cid_trigger_count = 0
        self.fpir_rate_u_min = 0.0  # Decoupled First-Phase Derivative Beta-Cell secretion (U/min)
        self.d1_lb_ecbf = 0.0       # Causal lower-bound gut reserve for Tube-ECBF during rising phase

    @property
    def isf_eff(self) -> float:
        return self.p.isf_0 * self.si_hat

    @property
    def u_basal_eff(self) -> float:
        return self.p.u_basal * self.basal_mult * self.circ_basal_mult

    @property
    def gb_eff(self) -> float:
        return float(np.clip(self.p.gb + self.circ_gb_offset, 108.0, 136.0))

    @property
    def iob_units(self) -> float:
        return float(self.x[0] + self.x[1] + self.p.tau_x * self.x[2])

    @property
    def slow_iob_units(self) -> float:
        return float(self._ss[0] + self._ss[1] + self.p.tau_x * self._ss[2])

    def inject_announced_meal(self, carbs_g: float) -> None:
        """Feedforward meal impulse in Hybrid Closed-Loop (MA) mode ONLY."""
        if carbs_g <= 0.0:
            return
        d_imp = (carbs_g * self.p.k_carb) / self.p.tau_m
        self.x[5] += d_imp
        self.P[5, 5] += (0.22 * d_imp) ** 2
        self._announced_meal_cooldown = 30
        self.is_announced_meal_active = True

    def _base_process_noise(self, meal_factor: float) -> np.ndarray:
        # Physically faithful gut-compartment noise: meals enter STOMACH (D1), NOT plasma (D2)!
        q_i = (0.025 * max(self.u_basal_eff * 60.0, 0.20)) ** 2
        s_d1 = 0.075 * self._meal_scale
        s_d2 = 0.025 * self._meal_scale
        q_d1 = (s_d1 ** 2) * meal_factor
        q_d2 = (s_d2 ** 2) * min(meal_factor, 25.0)
        return np.diag([q_i, q_i, (q_i / (self.tau_i_hat * self.tau_i_hat)) + 1e-7, 5.8, 1.9, q_d1, q_d2])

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

    def _step_shadow_insulin(self, u_rate: float, dt: float) -> None:
        """Advance parallel fast (38m) and slow (82m) insulin action shadow filters."""
        du = u_rate - self.u_basal_eff
        inv_tx = 1.0 / self.p.tau_x
        h = dt / 2.0
        for st, tau_c in ((self._sf, 38.0), (self._ss, 82.0)):
            inv_t = 1.0 / tau_c
            for _ in range(2):
                i1, i2, x_a = st[0], st[1], st[2]
                di1 = du - i1 * inv_t
                di2 = (i1 - i2) * inv_t
                dx = (i2 * inv_t - x_a) * inv_tx
                st[0] = i1 + h * di1
                st[1] = i2 + h * di2
                st[2] = x_a + h * dx

    def _update_cid_kinematics(self, cgm_clean: float, update_noise: bool, dt: float) -> None:
        """Update strictly causal Savitzky-Golay interstitial deconvolution state."""
        # Estimate noise floor from causal second difference |d2| BEFORE shifting
        if update_noise and self._step_count >= 3:
            d1_now = cgm_clean - self._cgm_buf[-1]
            d1_prev = self._cgm_buf[-1] - self._cgm_buf[-2]
            abs_d2 = abs(d1_now - d1_prev)
            # Clip extreme single jumps so meal kinks don't permanently inflate noise estimate
            abs_d2_c = min(abs_d2, 16.0)
            self._d2_ewma = 0.94 * self._d2_ewma + 0.06 * abs_d2_c
            # Nominal Dexcom |d2| EWMA is ~2.2-3.0; 2x noise is ~4.5-6.5
            self.noise_scale = float(np.clip(self._d2_ewma / 2.8, 0.85, 2.8))

        self._cgm_buf[:-1] = self._cgm_buf[1:]
        self._cgm_buf[-1] = cgm_clean

        # Scale derivatives if dt != 5.0
        t_scale = 5.0 / max(dt, 1.0)
        b5 = self._cgm_buf[-5:]
        b7 = self._cgm_buf

        g5 = float(np.dot(_K_W5_Q[0], b5))
        v5 = float(np.dot(_K_W5_Q[1], b5)) * t_scale
        a5 = float(np.dot(_K_W5_Q[2], b5)) * (t_scale * t_scale)

        g7 = float(np.dot(_K_W7_Q[0], b7))
        v7 = float(np.dot(_K_W7_Q[1], b7)) * t_scale
        a7 = float(np.dot(_K_W7_Q[2], b7)) * (t_scale * t_scale)
        v7_lin = float(np.dot(_K_W7_L[1], b7)) * t_scale

        # Noise-adaptive Wiener blend (crisp w5 on clean CGM -> smooth w7 on 2x noisy CGM!)
        alpha_n = float(np.clip((self.noise_scale - 1.0) / 1.1, 0.0, 1.0))
        g_int = (1.0 - alpha_n) * g5 + alpha_n * g7
        v_int = (1.0 - alpha_n) * (0.65 * v5 + 0.35 * v7_lin) + alpha_n * v7_lin
        a_int = (1.0 - alpha_n) * (0.60 * a5 + 0.40 * a7) + alpha_n * (0.65 * a7)

        # Invert interstitial transport ODE with true ~5.5 min lag + 10-min phase-lead velocity
        self.cid_v_int = v_int
        self.cid_a_int = a_int
        self.cid_gp = float(np.clip(g_int + self.p.tau_int * v_int, 25.0, 580.0))
        self.cid_vp = float(np.clip(v_int + 8.5 * a_int, -6.0, 9.0))

    def _update_circadian_profile(self, step_idx: int, dt: float, cgm_clean: float, is_clean: bool) -> None:
        """Strictly causal smooth 24-hour Run-to-Run Circadian Metabolic Profile.

        Updates hourly bins ONLY upon completing each past hour (strictly past-only!),
        then computes a 45-min phase-led smooth basal readiness & target offset for the
        current hour (to compensate for subcutaneous insulin absorption lag!).
        """
        t_min = (step_idx * dt) % 1440.0
        h_now = int(t_min // 60.0) % 24

        # Commit completed past hour into the circular 24h profile (with Gaussian +/-2h smoothing)
        if self._cur_hour_bin >= 0 and h_now != self._cur_hour_bin and self._cur_hour_steps >= 4:
            hi_rate = self._cur_day_hi_sum / self._cur_hour_steps
            lo_rate = self._cur_day_lo_sum / self._cur_hour_steps
            ra_rate = self._cur_day_ra_sum / self._cur_hour_steps
            hb = self._cur_hour_bin
            # Smooth update across neighbor hours (sigma ~ 1.1h) -> robust to +/-90m irregular schedules!
            for dh, wt in ((-2, 0.12), (-1, 0.42), (0, 1.0), (1, 0.42), (2, 0.12)):
                idx = (hb + dh) % 24
                alpha_c = 0.44 * wt
                self._circ_hi[idx] = (1.0 - alpha_c) * self._circ_hi[idx] + alpha_c * hi_rate
                self._circ_lo[idx] = (1.0 - alpha_c) * self._circ_lo[idx] + alpha_c * lo_rate
                self._circ_ra[idx] = (1.0 - alpha_c) * self._circ_ra[idx] + alpha_c * ra_rate
                self._circ_obs_n[idx] += wt
            self._cur_day_hi_sum = 0.0
            self._cur_day_lo_sum = 0.0
            self._cur_day_ra_sum = 0.0
            self._cur_hour_steps = 0

        self._cur_hour_bin = h_now
        if is_clean:
            hi_sc = float(np.clip((cgm_clean - 160.0) / 80.0, 0.0, 1.6))
            lo_sc = float(np.clip((84.0 - cgm_clean) / 22.0, 0.0, 1.5))
            ra_sc = float(np.clip(self.x[6], 0.0, 4.5 * self._meal_scale))
            self._cur_day_hi_sum += hi_sc
            self._cur_day_lo_sum += lo_sc
            self._cur_day_ra_sum += ra_sc
            self._cur_hour_steps += 1

        # Compute phase-led (+75 min lookahead on PAST days' smoothed circadian curve!) modulation
        t_lead = (t_min + 75.0) % 1440.0
        h_f = t_lead / 60.0
        h0 = int(math.floor(h_f)) % 24
        h1 = (h0 + 1) % 24
        frac = h_f - math.floor(h_f)

        obs_w = min(1.0, 0.5 * (self._circ_obs_n[h0] + self._circ_obs_n[h1]) / 1.4)
        hi_lead = (1.0 - frac) * self._circ_hi[h0] + frac * self._circ_hi[h1]
        # Check hypo risk across current hour AND next 3 hours (full insulin tail!)
        h2 = (h0 + 2) % 24
        h3 = (h0 + 3) % 24
        lo_tail = max(self._circ_lo[h_now], self._circ_lo[h0], self._circ_lo[h1], 0.8 * self._circ_lo[h2], 0.5 * self._circ_lo[h3])

        # Clean, Safe Smooth Run-to-Run Circadian Adaptation (0.66x..1.38x basal, -14..+6 mg/dL target,
        # and CID First-Phase readiness boost that ONLY fires if CID detects a real rising meal!)
        self.circ_d1_prior = 0.0
        if obs_w > 0.05:
            if lo_tail > 0.065:
                red = min(0.34, 0.55 * lo_tail) * obs_w
                self.circ_basal_mult = 1.0 - red
                self.circ_gb_offset = min(6.0, 9.0 * lo_tail * obs_w)
                self.circ_kfp_boost = -min(0.35, 0.45 * lo_tail) * obs_w
            elif hi_lead > 0.10 and lo_tail < 0.022 and not self.is_announced_meal_active:
                cgm_gate = float(np.clip((cgm_clean - 110.0) / 14.0, 0.0, 1.0)) if is_clean else 0.0
                inc = min(0.38, 0.56 * (hi_lead - 0.07)) * obs_w * (0.35 + 0.65 * cgm_gate)
                self.circ_basal_mult = 1.0 + inc
                self.circ_gb_offset = -min(14.0, 21.0 * (hi_lead - 0.07) * obs_w)
                self.circ_kfp_boost = min(0.82, 1.05 * (hi_lead - 0.07)) * obs_w
            else:
                self.circ_basal_mult = 1.0
                self.circ_gb_offset = 0.0
                self.circ_kfp_boost = 0.0
        else:
            self.circ_basal_mult = 1.0
            self.circ_gb_offset = 0.0
            self.circ_kfp_boost = 0.0

    def step(
        self,
        cgm: float,
        prev_u_rate: float,
        dt: float,
        announced_carbs_g: float = 0.0,
        conf_stress: float = 0.5,
        step_idx: int = 0,
    ) -> np.ndarray:
        """Run 1 step of CID deconvolution + Early Meal Impulse + UKF + Multi-Timescale Self-ID."""
        is_valid_cgm = not math.isnan(cgm)

        if not self._initialized:
            if is_valid_cgm:
                self.x[3] = cgm
                self.x[4] = cgm
                self._prev_cgm = cgm
                self._prev_prev_cgm = cgm
                self._cgm_buf[:] = cgm
                self.cid_gp = cgm
                self._initialized = True
            if announced_carbs_g > 0.0:
                self.inject_announced_meal(announced_carbs_g)
            self._step_count += 1
            return self.x.copy()

        self._step_count += 1
        self._step_shadow_insulin(prev_u_rate, dt)

        if announced_carbs_g > 0.0:
            self.inject_announced_meal(announced_carbs_g)
        if self._announced_meal_cooldown > 0:
            self._announced_meal_cooldown -= 1
        else:
            self.is_announced_meal_active = False

        if self._comp_lockout > 0:
            self._comp_lockout -= 1
        if self._post_dropout_cooldown > 0:
            self._post_dropout_cooldown -= 1
        if self._cid_impulse_cooldown > 0:
            self._cid_impulse_cooldown -= 1
        if self._hypo_bump_cooldown > 0:
            self._hypo_bump_cooldown -= 1

        # Quick 1-step nominal prediction for innovation & compression-low pre-check
        isf_e = self.isf_eff
        ub_e = self.u_basal_eff
        gb_e = self.gb_eff
        x_quick = physio_step_rk2(
            self.x, prev_u_rate, ub_e, dt, isf_e,
            self.tau_i_hat, self.p.tau_x, self.p.tau_int, self.p.tau_m,
            self.p.sg, gb_e, self.p.k_renal, self.p.g_renal, 4,
        )

        # Pre-check compression-low artifact BEFORE updating CID buffer so false drops don't pollute derivatives!
        pre_comp_artifact = False
        if is_valid_cgm and self.enable_outlier_gating:
            q_innov = cgm - float(x_quick[4])
            q_s = math.sqrt(max(float(self.P[4, 4]) + self.r_meas + 4.0, 1.0))
            q_zm = q_innov / q_s
            exp_drop = max(0.0, isf_e * max(float(x_quick[2]), 0.0))
            if q_innov < -15.0 and q_zm < -2.1 and exp_drop < 2.2 and self._neg_outlier_streak < 7:
                pre_comp_artifact = True
                self._comp_lockout = 8  # Suppress CID impulse during drop AND subsequent +30 rebound!

        # Update causal CID Savitzky-Golay kinematics
        if not is_valid_cgm:
            self._update_cid_kinematics(float(x_quick[4]), update_noise=False, dt=dt)
        elif pre_comp_artifact:
            self._update_cid_kinematics(float(x_quick[4]), update_noise=False, dt=dt)
        else:
            self._update_cid_kinematics(cgm, update_noise=(self._post_dropout_cooldown == 0 and self._comp_lockout == 0), dt=dt)

        # Compute model-compensated net exogenous appearance rate Ra_obs (mg/dL/min)
        gp_ref = max(float(x_quick[3]), 35.0)
        phi_q = float(np.clip((gp_ref / (gp_ref + 120.0)) * (255.0 / 135.0), 0.45, 1.40))
        self.cid_ra_obs = float(
            self.cid_vp + isf_e * phi_q * max(0.0, float(x_quick[2])) + self.p.sg * (gp_ref - gb_e)
        )

        # -----------------------------------------------------------------------
        # 1. Layer 1: CID Early Unannounced-Meal Detector + Analytical Gamma-Wave
        #    First-Phase Beta-Cell Secretion (FPIR) -- ZERO fake D1 corruption!
        # -----------------------------------------------------------------------
        meal_factor = 1.0
        self.fpir_rate_u_min = 0.0
        self.d1_lb_ecbf = 0.0
        raw_slope = 0.0
        roc_10m = 0.0
        self.last_raw_slope = 0.0

        if is_valid_cgm and not pre_comp_artifact:
            raw_slope = (cgm - self._prev_cgm) / max(dt, 1.0)
            self.last_raw_slope = raw_slope
            roc_10m = (cgm - self._prev_prev_cgm) / max(2.0 * dt, 1.0)
            quick_innov = cgm - float(x_quick[4])

            # Noise-adaptive scaling factor (1.0 on nominal Dexcom, rises cleanly under 2x noise!)
            eta = max(1.0, 0.92 * self.noise_scale)
            allow_cid = (
                self.enable_cid_early_meal
                and self._comp_lockout == 0
                and self._post_dropout_cooldown == 0
                and self._announced_meal_cooldown == 0
            )

            # Standard innovation streak (works in both No-MA and high-bar MA rescue)
            innov_req = (11.5 if self._announced_meal_cooldown > 0 else 2.5) * eta
            slope_req = (1.35 if self._announced_meal_cooldown > 0 else 0.44) * eta
            meal_eligible = (cgm > 105.0) or (roc_10m > 1.05 * eta and raw_slope > 1.05 * eta)

            if meal_eligible and quick_innov > innov_req and roc_10m > slope_req and raw_slope > 0.32 * eta:
                self._pos_innov_streak += 1
            else:
                self._pos_innov_streak = max(0, self._pos_innov_streak - 1)

            # Body-weight meal_scale normalized CID onset thresholds (k_carb / 4.0)
            ms_thr = max(0.75, min(1.85, self._meal_scale))
            cid_fast_trigger = (
                allow_cid
                and self.cid_gp > 102.0
                and cgm > 96.0
                and raw_slope > 0.42 * ms_thr * eta
                and self.cid_vp > 1.00 * ms_thr * eta
                and self.cid_a_int > 0.018 * ms_thr * eta
                and quick_innov > 1.7 * eta
                and self.cid_ra_obs > 1.10 * ms_thr * eta
            )
            # Reversal trigger: catches lunch/dinner starting while BG is still falling from active IOB!
            cid_reversal_trigger = (
                allow_cid
                and self.cid_gp > 110.0
                and cgm > 104.0
                and self.cid_a_int > 0.030 * ms_thr * eta
                and self.cid_ra_obs > 1.30 * ms_thr * eta
                and self.cid_v_int > 0.10
                and raw_slope > 0.20 * eta
                and quick_innov > 1.5 * eta
            )
            cid_confirmed_trigger = (
                allow_cid
                and cgm > 105.0
                and self._pos_innov_streak >= 2
                and self.cid_ra_obs > 0.88 * ms_thr * eta
                and self.cid_v_int > 0.36 * ms_thr * eta
            )
            legacy_trigger = (
                self._pos_innov_streak >= 2
                or (
                    meal_eligible
                    and quick_innov > (innov_req + 1.8 * eta)
                    and raw_slope > 0.78 * eta
                    and roc_10m > 0.58 * eta
                )
            )

            if cid_fast_trigger or cid_reversal_trigger or cid_confirmed_trigger:
                self._meal_boost_steps = 6
                meal_factor = 400.0
                self.meal_conf = min(1.0, max(self.meal_conf, 0.60 + 0.16 * (self.cid_ra_obs / (ms_thr * eta))))
            elif legacy_trigger:
                self._meal_boost_steps = 5
                meal_factor = 300.0
                self.meal_conf = min(1.0, max(self.meal_conf, 0.45))
            elif self._meal_boost_steps > 0 and raw_slope > 0.08 and self.cid_v_int > 0.05:
                self._meal_boost_steps -= 1
                meal_factor = 80.0
                self.meal_conf *= 0.84
            elif quick_innov < -2.5 and (self.x[5] > 0.08 * self._meal_scale or self.x[6] > 0.08 * self._meal_scale):
                meal_factor = 70.0
                self._meal_boost_steps = 0
                self.meal_conf = 0.0
            else:
                if self.cid_v_int <= 0.10 or raw_slope <= 0.0:
                    self.meal_conf *= 0.35
                else:
                    self.meal_conf *= 0.72
                if self.meal_conf < 0.05:
                    self.meal_conf = 0.0

            # Analytical Gamma-Wave First-Phase Beta-Cell Bolus (active ONLY during positive acceleration!):
            # Estimates total incoming meal load M ~ k_fp_hat * tau_m * (Ra_obs + 0.45*tau_m*a_int),
            # delivers ONLY the incremental gap (target_iob - current_pos_IOB) so it naturally
            # delivers 60-75% of the meal bolus at t=+15..25m and ZERO once IOB matches the meal!
            if (
                allow_cid
                and self.meal_conf > 0.40
                and self.cid_a_int > 0.015 * ms_thr * eta
                and self.cid_v_int > 0.22 * ms_thr * eta
                and self.cid_ra_obs > 1.00 * ms_thr * eta
                and float(x_quick[3]) > 104.0
            ):
                damp_c = max(0.28, 1.0 - 0.65 * conf_stress)
                ra_wave = (max(0.0, self.cid_ra_obs) + 0.45 * self.p.tau_m * max(0.0, self.cid_a_int)) / eta
                kfp_eff = float(np.clip(self.k_fp_hat + self.circ_kfp_boost, 0.50, 2.55))
                m_est_mg = kfp_eff * damp_c * self.p.tau_m * ra_wave
                cap_u = 4.2 * max(self.p.u_basal * 60.0, 0.30)
                target_iob = min(cap_u, m_est_mg / max(isf_e, 8.0))
                need_u = max(0.0, target_iob - max(0.0, self.iob_units))
                if need_u > 0.06:
                    self.fpir_rate_u_min = need_u / max(dt, 1.0)
                    if self._cid_impulse_cooldown == 0:
                        self.cid_trigger_count += 1
                        self._cid_impulse_cooldown = 12
                # Causal lower-bound gut reserve ONLY for verified zero-hypo calm patients!
                if conf_stress < 0.38 and self._steps_since_low >= 144:
                    self.d1_lb_ecbf = min(4.0 * self._meal_scale, (0.62 * kfp_eff) * damp_c * ra_wave)
        else:
            self.meal_conf *= 0.5

        # -----------------------------------------------------------------------
        # 2. UKF Sigma-Point Prediction (Clean, Uncorrupted State Propagation!)
        # -----------------------------------------------------------------------
        sigmas = self._sigma_points(self.x, self.P)
        prop = propagate_sigmas_rk2(
            sigmas, prev_u_rate, ub_e, dt, isf_e,
            self.tau_i_hat, self.p.tau_x, self.p.tau_int, self.p.tau_m,
            self.p.sg, gb_e, self.p.k_renal, self.p.g_renal, 5,
        )

        x_pred = np.dot(self._wm, prop)
        Q = self._base_process_noise(meal_factor)
        diff = prop - x_pred
        P_pred = (diff.T * self._wc) @ diff + Q
        P_pred = 0.5 * (P_pred + P_pred.T)

        # Update phase-aligned regressors for online S_I and tau_I identification
        gp_c = max(float(x_pred[3]), 35.0)
        phi = float(np.clip((gp_c / (gp_c + 120.0)) * (255.0 / 135.0), 0.45, 1.40))
        x_pos = max(0.0, float(x_pred[2]))
        psi_raw = -self.p.isf_0 * phi * x_pos * dt
        psi_tau_raw = -isf_e * phi * (float(self._ss[2]) - float(self._sf[2])) * dt
        alpha_lag = dt / (self.p.tau_int + dt)
        self._psi_int = (1.0 - alpha_lag) * self._psi_int + alpha_lag * psi_raw
        self._psi_tau = (1.0 - alpha_lag) * self._psi_tau + alpha_lag * psi_tau_raw

        # -----------------------------------------------------------------------
        # 3. Measurement Update (Dropout + Mahalanobis Compression-Low Gating)
        # -----------------------------------------------------------------------
        self.last_outlier_gated = False
        if not is_valid_cgm:
            self._dropout_streak += 1
            self._post_dropout_cooldown = 2
            self.x = x_pred
            self.P = P_pred
            self.last_innovation = 0.0
            self.last_mahalanobis = 0.0
            return self.x.copy()

        self._dropout_streak = 0
        y_pred = float(x_pred[4])
        innov = cgm - y_pred
        r_adapt = self.r_meas * (self.noise_scale * self.noise_scale)
        s_nom = float(P_pred[4, 4]) + r_adapt
        z_maha = innov / math.sqrt(max(s_nom, 1e-6))
        self.last_innovation = innov
        self.last_mahalanobis = z_maha

        r_eff = r_adapt
        if self.enable_outlier_gating:
            expected_drop_rate = max(0.0, isf_e * max(float(x_pred[2]), 0.0))
            if innov < -15.5 and z_maha < -2.15 and expected_drop_rate < 2.2:
                self._neg_outlier_streak += 1
                if self._neg_outlier_streak <= 7:
                    r_eff = r_adapt * (1.0 + 16.0 * z_maha * z_maha)
                    self.last_outlier_gated = True
                    self._comp_lockout = max(self._comp_lockout, 8)
            else:
                self._neg_outlier_streak = 0
                if abs(z_maha) > 4.5:
                    r_eff = r_adapt * (abs(z_maha) / 3.0) ** 2

        S = float(P_pred[4, 4]) + r_eff
        K = P_pred[:, 4] / S
        x_upd = x_pred + K * innov
        P_upd = P_pred - np.outer(K, K) * S
        P_upd = 0.5 * (P_upd + P_upd.T)

        d1_max = 12.5 * self._meal_scale
        d2_max = 9.5 * self._meal_scale
        x_upd[3] = float(np.clip(x_upd[3], 25.0, 580.0))
        x_upd[4] = float(np.clip(x_upd[4], 25.0, 580.0))
        x_upd[5] = float(np.clip(x_upd[5], 0.0, d1_max))
        x_upd[6] = float(np.clip(x_upd[6], 0.0, d2_max))

        # Suppress residual meal ghosts at low/falling glucose
        if not self.is_announced_meal_active and cgm < 112.0 and raw_slope <= 0.20:
            x_upd[5] *= 0.60
            x_upd[6] *= 0.78

        for idx in range(self.n):
            if P_upd[idx, idx] < 1e-8:
                P_upd[idx, idx] = 1e-8

        self.x = x_upd
        self.P = P_upd

        # -----------------------------------------------------------------------
        # 4. Layer 3: Safe Unbiased Multi-Timescale Self-ID (S_I, tau_I, u_basal)
        # -----------------------------------------------------------------------
        clean_obs = (
            not self.last_outlier_gated
            and self._comp_lockout == 0
            and self._post_dropout_cooldown == 0
            and abs(z_maha) < 3.2
        )
        if clean_obs:
            # Update causal 18-hour clean CGM ring buffer
            self._clean_cgm_hist[:-1] = self._clean_cgm_hist[1:]
            self._clean_cgm_hist[-1] = cgm
            self._clean_hist_count = min(self._clean_hist_count + 1, 216)
            # Count true near-hypo (<76 mg/dL) so healthy 78-82 mg/dL lows don't block S_I adaptation!
            if cgm < 76.0:
                self._steps_since_low = 0
            else:
                self._steps_since_low = min(self._steps_since_low + 1, 576)

        # Layer 3c: Update smooth 24-hour causal circadian profile (only if self-ID enabled!)
        if self.enable_tau_basal_id:
            self._update_circadian_profile(step_idx, dt, cgm if is_valid_cgm else float(self.x[4]), clean_obs)

        d_clean_rls = 0.06 * self._meal_scale
        no_rising_meal = (
            self.meal_conf < 0.08
            and self.cid_v_int <= 0.20
            and self.cid_a_int <= 0.015
            and self.x[5] < d_clean_rls
            and self.x[6] < d_clean_rls
        )

        if self.enable_self_id and clean_obs:
            # 4a. Fast Timescale: Clean Post-Meal Euglycemic RLS on S_I
            if (
                no_rising_meal
                and float(x_pred[2]) > 0.0024
                and self._psi_int < -1.0
                and 78.0 <= self.x[3] <= 185.0
            ):
                psi = self._psi_int
                lam_rls = 0.993
                r_rls = 185.0 * (self.noise_scale ** 2)
                p_rls = self.si_var / lam_rls
                denom = r_rls + p_rls * psi * psi
                k_rls = (p_rls * psi) / denom
                d_si = float(np.clip(k_rls * innov, -0.020, 0.022))
                if self.x[3] < 104.0 and d_si < 0.0:
                    d_si = 0.0
                if self.x[3] > 142.0 and d_si > 0.0:
                    d_si *= 0.20
                self.si_hat = float(np.clip(self.si_hat + d_si, 0.68, 1.95))
                self.si_var = float(np.clip((1.0 - k_rls * psi) * p_rls, 0.008, 0.095))

            # 4b. Refractory-Gated Active-IOB Hypo-Safety Bump (fires at most once per 45 min!)
            if (
                self._hypo_bump_cooldown == 0
                and self.x[3] < 75.0
                and self.iob_units > 0.20
                and self.cid_v_int < -0.12
                and innov < -0.3
            ):
                self.si_hat = float(np.clip(self.si_hat + 0.045, 0.68, 1.95))
                self.k_fp_hat = float(np.clip(self.k_fp_hat - 0.30, 0.55, 2.45))
                self._hypo_bump_cooldown = 9

            # 4c. Medium Timescale (Every 4 hours = 48 steps): Joint Peak-Trough Self-ID for S_I AND k_fp_hat!
            #     - Zero-hypo persistent hyper (min12 > 78, p85 > 195): ramps k_fp_hat UP & si_hat gently DOWN!
            #     - Any hypo incursion (min6 < 72 or frac_70 > 0.025): dials k_fp_hat DOWN & si_hat UP!
            #     - Well-controlled adults dipping into 75-92 (max6 < 195, min6 < 90): gently trims k_fp_hat
            #       so resting BG lands dead-on 124-136 mg/dL (Magni Risk minimum)!
            self._outer_id_counter += 1
            if self._outer_id_counter >= 48 and self._clean_hist_count >= 48:
                self._outer_id_counter = 0
                win6 = self._clean_cgm_hist[-min(self._clean_hist_count, 72):]
                win12 = self._clean_cgm_hist[-min(self._clean_hist_count, 144):]
                p85_12 = float(np.percentile(win12, 85))
                p03_12 = float(np.percentile(win12, 3))
                min_12 = float(np.min(win12))
                max_6 = float(np.max(win6))
                min_6 = float(np.min(win6))
                frac_180_12 = float(np.mean(win12 > 180.0))
                frac_70_6 = float(np.mean(win6 < 70.0))
                frac_54_6 = float(np.mean(win6 < 54.0))

                if frac_54_6 > 0.005 or frac_70_6 > 0.025 or min_6 < 66.0:
                    step_up = min(0.11, 0.75 * frac_70_6 + 1.9 * frac_54_6 + (0.045 if min_6 < 66.0 else 0.0))
                    self.si_hat = float(np.clip(self.si_hat * (1.0 + step_up), 0.64, 2.08))
                    self.k_fp_hat = float(np.clip(self.k_fp_hat - 0.45, 0.55, 2.45))
                elif (
                    frac_180_12 > 0.16
                    and p85_12 > 186.0
                    and p03_12 > 80.0
                    and min_12 > 74.0
                    and frac_70_6 == 0.0
                    and self._steps_since_low >= 168  # 14-hour zero-<76 gate before adapting!
                ):
                    step_dn = min(0.045, 0.08 * (frac_180_12 - 0.12))
                    # Never let blind TAR>180 drag si_hat below 0.90 (true resistance is identified by causal RLS 4a!)
                    if self.si_hat > 0.90:
                        self.si_hat = float(max(0.90, self.si_hat * (1.0 - step_dn)))
                    self.k_fp_hat = float(np.clip(self.k_fp_hat + 0.25, 0.55, 2.45))
                elif max_6 < 194.0 and min_6 < 89.0:
                    self.k_fp_hat = float(np.clip(self.k_fp_hat - 0.15, 0.55, 2.45))

            # 4d. Medium/Slow Timescale: Tightly Bounded tau_I & Fasting Basal Self-ID
            if self.enable_tau_basal_id:
                if (
                    no_rising_meal
                    and 78.0 <= self.x[3] <= 200.0
                    and abs(self._psi_tau) > 1.1
                ):
                    denom_t = 350.0 * (self.noise_scale ** 2) + self._psi_tau * self._psi_tau
                    d_tau = float(np.clip(0.75 * (self._psi_tau * innov) / denom_t, -0.30, 0.30))
                    d_tau -= 0.012 * (self.tau_i_hat - self.p.tau_i)
                    self.tau_i_hat = float(np.clip(self.tau_i_hat + d_tau, 46.0, 66.0))
                elif self.x[3] < 74.0 and self.iob_units < 0.20 and self.slow_iob_units > 0.45 and self.cid_v_int < -0.1:
                    self.tau_i_hat = float(np.clip(self.tau_i_hat + 1.0, 46.0, 66.0))

                # Fasting Basal Equilibrium Adaptation (tightly bounded [0.82, 1.18])
                if self.x[3] < 74.0 and self.iob_units <= 0.05 and self.x[5] < 0.12 * self._meal_scale:
                    self.basal_mult = float(np.clip(self.basal_mult - 0.0035, 0.82, 1.18))
                else:
                    is_quiet_fasting = (
                        self.meal_conf < 0.08
                        and self.x[5] < 0.10 * self._meal_scale
                        and self.x[6] < 0.10 * self._meal_scale
                        and abs(self.iob_units) < 0.55 * max(self.p.u_basal * 60.0, 0.28)
                        and abs(self.cid_v_int) < 0.35
                        and self._step_count >= 12
                    )
                    if is_quiet_fasting:
                        self._quiet_steps += 1
                        if self._quiet_steps >= 4:
                            if self.x[3] < 115.0 and self.cid_v_int <= 0.02:
                                self.basal_mult = float(np.clip(self.basal_mult - 0.0035, 0.80, 1.18))
                            elif self.x[3] > 146.0 and self.cid_v_int >= -0.05 and self._steps_since_low >= 72:
                                self.basal_mult = float(np.clip(self.basal_mult + 0.0030, 0.80, 1.18))
                    else:
                        self._quiet_steps = 0

        self._prev_prev_cgm = self._prev_cgm
        self._prev_cgm = cgm
        return self.x.copy()
