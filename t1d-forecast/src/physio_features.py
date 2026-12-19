"""
BW-GLYCO-SSM / PhysioKalman-SSM: Strictly Causal Physiological Signal Processing Engine.

Every single feature, interstitial deconvolution filter, mechanistic Bergman/Hovorka ODE prior,
blind MOB/IOB impulse convolution, circadian harmonic, and online Kalman/RLS test-time adapter
at time t is 100% STRICTLY CAUSAL (depends ONLY on observations <= t).

Provides:
  1. Causal Multi-Tau Interstitial Deconvolution & Kinematics Bank (CID-Bank)
  2. Bounded Mechanistic Plasma-Interstitial Damped ODE Extrapolator
  3. Blind Deconvolution Meal-on-Board (MOB) & Insulin-on-Board (IOB) Gamma Filter Bank
  4. Circadian 24h/12h/8h Harmonics & Causal Glycemic-Regime / Sensor-Cadence Fingerprints
  5. Zero-Gradient Strictly Causal Online RLS / Kalman Test-Time Adapter + Online Conformal Scale
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter


# ---------------------------------------------------------------------------
# 1. Precomputed Strictly Causal Exponentially-Weighted Savitzky-Golay Kernels
# ---------------------------------------------------------------------------

def _causal_ew_poly_kernels(window: int, degree: int = 2, tau_steps: float = 4.0) -> np.ndarray:
    """
    Fit p(s) = c0 + c1 * (5*s) + 0.5 * c2 * (5*s)^2 for s in {-(window-1), ..., 0}
    with exponential causal weights w(s) = exp(s / tau_steps).
    Returns array of shape (degree+1, window) where row k applied to g[t-window+1 : t+1]
    yields exact causal derivative k at time t (in mg/dL, mg/dL/min, mg/dL/min^2).
    """
    s = np.arange(-(window - 1), 1, dtype=np.float64)  # length = window, ends at 0
    dt_min = 5.0 * s
    cols = [np.ones_like(dt_min)]
    if degree >= 1:
        cols.append(dt_min)
    if degree >= 2:
        cols.append(0.5 * (dt_min ** 2))
    X = np.column_stack(cols)  # (window, degree+1)
    w = np.exp(s / max(tau_steps, 1e-6))
    W = np.diag(w)
    XtWX = X.T @ W @ X + 1e-9 * np.eye(degree + 1)
    K = np.linalg.solve(XtWX, X.T @ W)  # (degree+1, window)
    return K


def _causal_fir(x: np.ndarray, kernel_chronological: np.ndarray) -> np.ndarray:
    """
    Strictly causal 1D FIR filter:
      out[t] = sum_{j=0}^{W-1} kernel_chronological[j] * x_pad[t - W + 1 + j]
    where x_pad is left-padded with x[0] (constant causal boundary extension).
    Guarantees out[t] depends ONLY on x[0..t]!
    """
    w = len(kernel_chronological)
    if x.size == 0:
        return np.empty(0, dtype=np.float64)
    padded = np.concatenate([np.full(w - 1, x[0], dtype=np.float64), x.astype(np.float64)])
    # np.convolve flips the second argument; reversing kernel_chronological aligns kernel[-1] with x[t]
    return np.convolve(padded, kernel_chronological[::-1], mode="valid")


def _causal_ewma(x: np.ndarray, alpha: float) -> np.ndarray:
    """Strictly causal exponential moving average: y[t] = (1-a)*y[t-1] + a*x[t], y[0]=x[0]."""
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    cur = float(x[0])
    out[0] = cur
    oma = 1.0 - alpha
    for i in range(1, n):
        cur = oma * cur + alpha * float(x[i])
        out[i] = cur
    return out


def _causal_rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal rolling mean over x[max(0, t-window+1) : t+1]."""
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    cs = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    idx = np.arange(n, dtype=np.int64)
    starts = np.maximum(0, idx - window + 1)
    counts = (idx - starts + 1).astype(np.float64)
    return (cs[idx + 1] - cs[starts]) / counts


def _causal_rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal rolling std over x[max(0, t-window+1) : t+1]."""
    m1 = _causal_rolling_mean(x, window)
    m2 = _causal_rolling_mean(x * x, window)
    return np.sqrt(np.maximum(m2 - m1 * m1, 0.0))


def _causal_rolling_minmax(x: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling min & max using monotonic-free fast sliding strides for moderate windows."""
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    pad_min = np.concatenate([np.full(window - 1, x[0], dtype=np.float64), x])
    from numpy.lib.stride_tricks import sliding_window_view
    sw = sliding_window_view(pad_min, window)
    return np.min(sw, axis=1), np.max(sw, axis=1)


def _hovorka_gamma_kernel(tau_min: float, max_len: int = 48) -> np.ndarray:
    """
    Causal two-compartment Hovorka gamma impulse kernel k(s) = (s / tau^2) * exp(-s / tau)
    evaluated at lags s = 5, 10, ..., 5*max_len minutes, returned in chronological order
    (oldest lag first, most recent lag last) normalized to sum to 1.
    """
    lags_min = 5.0 * np.arange(1, max_len + 1, dtype=np.float64)
    k = (lags_min / (tau_min ** 2)) * np.exp(-lags_min / tau_min)
    k = k / np.sum(k)
    return k[::-1]  # chronological order: oldest first, lag-1 last


# Precompute kernels once at module import
_SG_KERNELS = {
    "w5":  _causal_ew_poly_kernels(5,  degree=2, tau_steps=3.0),
    "w7":  _causal_ew_poly_kernels(7,  degree=2, tau_steps=4.0),
    "w11": _causal_ew_poly_kernels(11, degree=2, tau_steps=6.0),
    "w17": _causal_ew_poly_kernels(17, degree=2, tau_steps=9.0),
    "w25": _causal_ew_poly_kernels(25, degree=2, tau_steps=14.0),
    "w5_lin":  _causal_ew_poly_kernels(5,  degree=1, tau_steps=3.0),
    "w9_lin":  _causal_ew_poly_kernels(9,  degree=1, tau_steps=5.0),
    "w15_lin": _causal_ew_poly_kernels(15, degree=1, tau_steps=8.0),
}
_GAMMA_KERNELS = {
    "mob25":  _hovorka_gamma_kernel(25.0, max_len=30),
    "mob45":  _hovorka_gamma_kernel(45.0, max_len=48),
    "iob45":  _hovorka_gamma_kernel(45.0, max_len=48),
    "iob75":  _hovorka_gamma_kernel(75.0, max_len=60),
    "iob110": _hovorka_gamma_kernel(110.0, max_len=72),
}


# ---------------------------------------------------------------------------
# 2. Bounded Mechanistic Plasma-Interstitial Damped ODE Extrapolator
# ---------------------------------------------------------------------------

def mechanistic_ode_forecast(
    g_int: np.ndarray,
    g_p: np.ndarray,
    v_p: np.ndarray,
    a_p: np.ndarray,
    g_eq: np.ndarray,
    horizons_min: Sequence[float],
    tau_int: float = 10.0,
    gamma_rev: float = 1.0 / 180.0,
    lam_pos: float = 1.0 / 32.0,
    lam_neg: float = 1.0 / 42.0,
    mu_acc: float = 1.0 / 18.0,
) -> np.ndarray:
    """
    Strictly causal closed-form sub-stepped integration (dt=1 min) of the bounded
    asymmetric plasma-interstitial physiological ODE:
      dG_p/dt   = -gamma_rev * (G_p - g_eq) + v_p
      dv_p/dt   = -lam(v_p) * v_p + a_p
      da_p/dt   = -mu_acc * a_p
      dG_int/dt = (G_p - G_int) / tau_int
    with physiological velocity/acceleration saturation so it NEVER blows up.
    Returns array of shape (N, len(horizons_min)) with predicted G_int(t + h).
    """
    n = len(g_int)
    h_list = [int(round(h)) for h in horizons_min]
    max_m = max(h_list)
    out = np.empty((n, len(h_list)), dtype=np.float64)

    # Smooth physiological saturation of initial derivatives
    gp = np.clip(g_p.astype(np.float64), 35.0, 450.0)
    gi = np.clip(g_int.astype(np.float64), 35.0, 450.0)
    vp = 4.5 * np.tanh(v_p.astype(np.float64) / 4.5)
    ap = 0.25 * np.tanh(a_p.astype(np.float64) / 0.25)
    eq = np.clip(g_eq.astype(np.float64), 70.0, 260.0)

    # Exact 1-min semi-implicit integration
    dt = 1.0
    decay_a = np.exp(-mu_acc * dt)
    decay_gi = np.exp(-dt / tau_int)
    h_map = {m: idx for idx, m in enumerate(h_list)}

    for step in range(1, max_m + 1):
        lam = np.where(vp >= 0.0, lam_pos, lam_neg)
        decay_v = np.exp(-lam * dt)
        # Update a, v, gp, gi
        vp = vp * decay_v + ap * (1.0 - decay_v) / np.maximum(lam, 1e-6)
        ap = ap * decay_a
        # Mild extra damping near extreme hypo/hyper boundaries
        gp_next = eq + (gp - eq) * np.exp(-gamma_rev * dt) + vp * dt
        gp = np.clip(gp_next, 38.0, 420.0)
        gi = gp + (gi - gp) * decay_gi
        if step in h_map:
            out[:, h_map[step]] = gi

    return out


# ---------------------------------------------------------------------------
# 3. Full Causal Feature Extractor (Supports Clean Ablation Stages!)
# ---------------------------------------------------------------------------

def extract_causal_physio_features(
    bg: np.ndarray,
    ts: np.ndarray,
    horizons_min: Sequence[float] = (15.0, 30.0, 60.0, 90.0),
    stage: str = "full",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Given a contiguous 5-min CGM segment (bg[0..N-1], ts[0..N-1]), compute strictly causal
    features for every time index t = 0..N-1.

    Stages (for clean ablation study):
      - 'base'        : Raw causal lags + simple finite diffs only
      - 'cid'         : base + Causal Interstitial Deconvolution, Multi-Scale SG Kinematics,
                        Asymmetric +/- Kinematics, & Sensor Regime / Cadence Fingerprints
      - 'full'        : cid + Mechanistic Damped ODE Prior + Blind MOB/IOB Gamma Impulse Bank
                        + Circadian 24h/12h/8h Harmonics & Causal Glycemic Context

    Returns:
      X_feat    : float32 array (N, D)
      mech_prior: float64 array (N, len(horizons_min))  (bounded mechanistic baseline forecast)
      feat_names: list of feature names
    """
    g = np.asarray(bg, dtype=np.float64)
    t_sec = np.asarray(ts, dtype=np.float64)
    n = len(g)

    feats: List[np.ndarray] = []
    names: List[str] = []

    def add(arr: np.ndarray, name: str):
        feats.append(arr)
        names.append(name)

    def lag(k: int) -> np.ndarray:
        if k == 0:
            return g
        out = np.empty(n, dtype=np.float64)
        if k >= n:
            out[:] = g[0]
        else:
            out[:k] = g[0]
            out[k:] = g[:-k]
        return out

    # --- STAGE 0: BASE (Raw causal lags + simple differences) ---
    g0 = g
    add(g0, "g_t")
    # Fine-grained lags over last 2h, coarser lags out to 12h
    lag_steps = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 36, 48, 72, 96, 120, 143]
    lag_cache: Dict[int, np.ndarray] = {0: g0}
    for k in lag_steps:
        lk = lag(k)
        lag_cache[k] = lk
        add(g0 - lk, f"diff_lag{k}")

    # Local first & second finite differences at recent lags
    d1_raw = g0 - lag_cache[1]
    d1_prev = lag_cache[1] - lag_cache[2]
    d1_prev2 = lag_cache[2] - lag_cache[3]
    d2_raw = d1_raw - d1_prev
    d2_prev = d1_prev - d1_prev2
    add(d1_prev, "d1_prev1")
    add(d1_prev2, "d1_prev2")
    add(d2_raw, "d2_raw")
    add(d2_prev, "d2_prev1")
    add(d2_raw - d2_prev, "d3_raw")

    # Simple causal baseline prior if stage == 'base'
    g_eq_12h = _causal_ewma(g0, alpha=1.0 / 72.0)  # ~6h causal EWMA setpoint
    g_eq_3h = _causal_ewma(g0, alpha=1.0 / 24.0)

    if stage == "base":
        # Persistence prior for base stage
        mech_prior = np.repeat(g0[:, None], len(horizons_min), axis=1)
        X = np.column_stack(feats).astype(np.float32)
        return X, mech_prior, names

    # --- STAGE 1: +CID (Causal Interstitial Deconvolution & Multi-Scale Kinematics) ---
    sg_vals: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key in ["w5", "w7", "w11", "w17", "w25"]:
        K = _SG_KERNELS[key]
        c0 = _causal_fir(g0, K[0])
        c1 = _causal_fir(g0, K[1])  # mg/dL / min
        c2 = _causal_fir(g0, K[2])  # mg/dL / min^2
        sg_vals[key] = (c0, c1, c2)
        add(c0 - g0, f"sg_{key}_c0_rel")
        add(c1, f"sg_{key}_v")
        add(c2, f"sg_{key}_a")

    # Linear-trend causal Kalman filters (lower variance velocity on noisy sensors!)
    v_lin = {}
    for key in ["w5_lin", "w9_lin", "w15_lin"]:
        K = _SG_KERNELS[key]
        c0 = _causal_fir(g0, K[0])
        c1 = _causal_fir(g0, K[1])
        v_lin[key] = c1
        add(c0 - g0, f"sglin_{key}_c0_rel")
        add(c1, f"sglin_{key}_v")

    # Causal Interstitial Transport ODE Inversion across tau in {6, 10, 15} min
    # Using both responsive (w7) and smooth (w11) kinematics
    c0_7, v_7, a_7 = sg_vals["w7"]
    c0_11, v_11, a_11 = sg_vals["w11"]
    for tau in (6.0, 10.0, 15.0):
        gp_fast = c0_7 + tau * v_7
        vp_fast = v_7 + tau * a_7
        gp_med = c0_11 + tau * v_11
        vp_med = v_11 + tau * a_11
        add(gp_fast - g0, f"cid_gp_fast_t{int(tau)}_rel")
        add(vp_fast, f"cid_vp_fast_t{int(tau)}")
        add(gp_med - g0, f"cid_gp_med_t{int(tau)}_rel")
        add(vp_med, f"cid_vp_med_t{int(tau)}")

    # Sensor-Regime & Cadence Fingerprinting (100% strictly causal over past 3h = 36 steps!)
    is_zero_d2 = (np.abs(d2_raw) < 0.05).astype(np.float64)
    zero_d2_frac_3h = _causal_rolling_mean(is_zero_d2, 36)
    zero_d2_frac_1h = _causal_rolling_mean(is_zero_d2, 12)
    std_d1_3h = _causal_rolling_std(d1_raw, 36)
    std_d2_3h = _causal_rolling_std(d2_raw, 36)
    noise_ratio_3h = std_d2_3h / (std_d1_3h + 0.5)

    # Exact causal knot phase: steps since last non-zero curvature kink (|d2| >= 0.05)
    steps_since_kink = np.empty(n, dtype=np.float64)
    cnt = 0.0
    for i in range(n):
        if abs(d2_raw[i]) >= 0.05:
            cnt = 0.0
        else:
            cnt = min(cnt + 1.0, 6.0)
        steps_since_kink[i] = cnt

    # Causal local volatility & AR(1) velocity persistence
    vol_30m = _causal_rolling_std(d1_raw, 6)
    vol_2h = _causal_rolling_std(d1_raw, 24)
    add(zero_d2_frac_3h, "regime_zero_d2_3h")
    add(zero_d2_frac_1h, "regime_zero_d2_1h")
    add(noise_ratio_3h, "regime_noise_ratio_3h")
    add(steps_since_kink, "regime_steps_since_kink")
    add(vol_30m, "regime_vol_30m")
    add(vol_2h, "regime_vol_2h")
    add(std_d1_3h, "regime_std_d1_3h")
    add(std_d2_3h, "regime_std_d2_3h")

    # Sensor-Adaptive Wiener-Blended Interstitial/Plasma State (trusts fast on clean Libre, smooth on noisy Dexcom)
    alpha_noise = np.clip((noise_ratio_3h - 0.45) / 0.85, 0.0, 1.0)
    g_int_ad = (1.0 - alpha_noise) * sg_vals["w5"][0] + alpha_noise * sg_vals["w11"][0]
    v_int_ad = (1.0 - alpha_noise) * v_lin["w5_lin"] + alpha_noise * v_lin["w9_lin"]
    a_int_ad = (1.0 - alpha_noise) * sg_vals["w7"][2] + alpha_noise * sg_vals["w17"][2]
    gp_ad = g_int_ad + 10.0 * v_int_ad
    vp_ad = v_int_ad + 8.0 * a_int_ad
    add(gp_ad - g0, "ad_gp_rel")
    add(vp_ad, "ad_vp")
    add(a_int_ad, "ad_ap")
    # Interaction of knot phase & velocity (captures exact 15-min interpolation phase!)
    add(v_int_ad * steps_since_kink, "kink_x_v")
    add(d1_raw * (steps_since_kink == 0.0).astype(np.float64), "kink_at0_d1")
    add(d1_raw * (steps_since_kink == 1.0).astype(np.float64), "kink_at1_d1")
    add(d1_raw * (steps_since_kink == 2.0).astype(np.float64), "kink_at2_d1")

    # Asymmetric Rising vs. Falling Plasma Kinematics (Meal Rise vs. Insulin Clearance!)
    vp_pos = np.maximum(vp_ad, 0.0)
    vp_neg = np.minimum(vp_ad, 0.0)
    ap_pos = np.maximum(a_int_ad, 0.0)
    ap_neg = np.minimum(a_int_ad, 0.0)
    add(vp_pos, "asym_vp_pos")
    add(vp_neg, "asym_vp_neg")
    add(ap_pos, "asym_ap_pos")
    add(ap_neg, "asym_ap_neg")
    add(np.tanh(vp_ad / 2.0), "tanh_vp_2")
    add(np.tanh(vp_ad / 4.0), "tanh_vp_4")
    # Glycemic-state x kinematics nonlinear interactions (hypo counter-regulation & hyper saturation)
    g_norm = (g0 - 130.0) / 60.0
    add(g_norm * vp_ad, "g_x_vp")
    add(np.maximum(85.0 - g0, 0.0) * vp_neg, "hypo_x_vp_neg")
    add(np.maximum(g0 - 180.0, 0.0) * vp_pos, "hyper_x_vp_pos")
    add(np.maximum(g0 - 180.0, 0.0) * vp_neg, "hyper_x_vp_neg")
    add(vp_ad * a_int_ad, "vp_x_ap")  # positive = accelerating trend; negative = turning point/inflection!

    # Bounded mechanistic prior (used as base prior in stage='cid' and 'full')
    mech_prior = mechanistic_ode_forecast(
        g_int=g_int_ad,
        g_p=gp_ad,
        v_p=vp_ad,
        a_p=a_int_ad,
        g_eq=g_eq_12h,
        horizons_min=horizons_min,
        tau_int=10.0,
        gamma_rev=1.0 / 180.0,
        lam_pos=1.0 / 32.0,
        lam_neg=1.0 / 42.0,
        mu_acc=1.0 / 18.0,
    )

    if stage == "cid":
        X = np.column_stack(feats).astype(np.float32)
        return X, mech_prior, names

    # --- STAGE 2: +MechCircImp (Mechanistic ODE Rollout + Blind MOB/IOB Impulse + Circadian) ---
    # Add mechanistic prior deltas + a second fast-damped mechanistic prior for curvature contrast
    mech_fast = mechanistic_ode_forecast(
        g_int=g_int_ad,
        g_p=g_int_ad + 6.0 * v_int_ad,
        v_p=v_int_ad + 5.0 * a_int_ad,
        a_p=a_int_ad,
        g_eq=g_eq_3h,
        horizons_min=horizons_min,
        tau_int=6.0,
        gamma_rev=1.0 / 120.0,
        lam_pos=1.0 / 22.0,
        lam_neg=1.0 / 28.0,
        mu_acc=1.0 / 12.0,
    )
    for j, hm in enumerate(horizons_min):
        add(mech_prior[:, j] - g0, f"mech_delta_h{int(hm)}")
        add(mech_fast[:, j] - mech_prior[:, j], f"mech_contrast_h{int(hm)}")

    # Blind Deconvolution Latent Meal & Insulin Impulse Bank (100% CGM-Only!)
    # Net physiological flux u_net = v_p + gamma * (G_p - G_eq)
    u_net = vp_ad + (gp_ad - g_eq_12h) / 180.0
    u_pos = np.maximum(u_net, 0.0)   # inferred meal carb absorption impulse
    u_neg = np.maximum(-u_net, 0.0)  # inferred active insulin action impulse

    mob25 = _causal_fir(u_pos, _GAMMA_KERNELS["mob25"])
    mob45 = _causal_fir(u_pos, _GAMMA_KERNELS["mob45"])
    iob45 = _causal_fir(u_neg, _GAMMA_KERNELS["iob45"])
    iob75 = _causal_fir(u_neg, _GAMMA_KERNELS["iob75"])
    iob110 = _causal_fir(u_neg, _GAMMA_KERNELS["iob110"])
    add(mob25, "blind_mob_25")
    add(mob45, "blind_mob_45")
    add(iob45, "blind_iob_45")
    add(iob75, "blind_iob_75")
    add(iob110, "blind_iob_110")
    add(mob25 - mob45, "blind_mob_slope")   # >0 early meal rise; <0 post-prandial tail!
    add(iob45 - iob110, "blind_iob_slope")  # >0 fresh bolus; <0 late insulin tail!
    add(mob45 - iob75, "blind_net_flux_balance")

    # Causal glycemic context statistics (1h, 3h, 6h, 12h)
    for w_steps, lbl in [(12, "1h"), (36, "3h"), (72, "6h"), (144, "12h")]:
        rm = _causal_rolling_mean(g0, w_steps)
        rs = _causal_rolling_std(g0, w_steps)
        rmin, rmax = _causal_rolling_minmax(g0, w_steps)
        add(g0 - rm, f"rel_mean_{lbl}")
        add(rs, f"std_{lbl}")
        add(g0 - rmin, f"above_min_{lbl}")
        add(rmax - g0, f"below_max_{lbl}")
        add((g0 - rm) / (rs + 5.0), f"zscore_{lbl}")

    # Causal EWMA baselines & time-in-range history
    add(g0 - g_eq_12h, "rel_ewma_6h")
    add(g0 - g_eq_3h, "rel_ewma_2h")
    add(_causal_rolling_mean((g0 < 70.0).astype(np.float64), 72), "frac_hypo_6h")
    add(_causal_rolling_mean((g0 > 180.0).astype(np.float64), 72), "frac_hyper_6h")

    # Circadian 24h / 12h / 8h Harmonic Basis (strictly deterministic from clock time ts[t]!)
    tod_hours = (t_sec % 86400.0) / 3600.0
    for k in (1, 2, 3):
        ang = 2.0 * np.pi * k * tod_hours / 24.0
        add(np.sin(ang), f"circ_sin_k{k}")
        add(np.cos(ang), f"circ_cos_k{k}")

    X = np.column_stack(feats).astype(np.float32)
    return X, mech_prior, names


# ---------------------------------------------------------------------------
# 4. Strictly Causal Zero-Gradient Online Kalman / RLS Test-Time Adapter
# ---------------------------------------------------------------------------

def apply_online_causal_rls(
    bg: np.ndarray,
    base_pred: np.ndarray,
    horizon_steps: int,
    vp_causal: np.ndarray,
    g_eq_causal: np.ndarray,
    lam: float = 0.992,
    ridge_prior: float = 250.0,
    max_corr: float = 25.0,
    init_state: Optional[Tuple[np.ndarray, np.ndarray, float]] = None,
    return_state: bool = False,
    circ_sin_cos: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray] | Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray, float]]:
    """
    Strictly causal Online Recursive Least Squares (RLS) / Kalman residual tracker
    along a single contiguous 5-min patient segment `bg[0..N-1]`.

    At time t:
      - We have base_pred[t] = forecast of bg[t + horizon_steps] made using ONLY info <= t.
      - Before predicting at time t, we ONLY incorporate the newly revealed residual from
        time s = t - horizon_steps (whose target bg[s + horizon_steps] = bg[t] JUST arrived at time t!).
      - Therefore prediction at time t NEVER touches bg[t+1..N-1] or base_pred[t+1..N-1]!

    Basis phi(t) = [1.0, (bg[t] - g_eq[t])/60.0, tanh(vp[t]/3.0), (base_pred[t] - bg[t])/30.0]
    (optionally augmented with causal [sin(2pi*tod/24), cos(2pi*tod/24)] for per-patient dawn/diurnal drift).
    """
    n = len(bg)
    h = int(horizon_steps)
    use_circ = circ_sin_cos is not None
    d = 6 if use_circ else 4

    # Construct strictly causal basis phi[t] (depends ONLY on values at t)
    phi = np.empty((n, d), dtype=np.float64)
    phi[:, 0] = 1.0
    phi[:, 1] = np.clip((bg - g_eq_causal) / 60.0, -3.5, 3.5)
    phi[:, 2] = np.tanh(vp_causal / 3.0)
    phi[:, 3] = np.clip((base_pred - bg) / 30.0, -3.5, 3.5)
    if use_circ:
        phi[:, 4] = circ_sin_cos[0]
        phi[:, 5] = circ_sin_cos[1]

    # Regularized RLS with prior precision A_0 = ridge_prior * I, b_0 = 0
    # Maintains exact discounted normal equations: A_t = lam * A_{t-1} + (1-lam)*A_0 + phi_s phi_s^T
    # Wait: discounted shrinkage toward prior A_0 guarantees A_t is ALWAYS well-conditioned
    # and never drifts to infinity or zero even over 50,000 steps!
    A0 = ridge_prior * np.eye(d, dtype=np.float64)
    if init_state is not None:
        A_init = init_state[0].copy()
        b_init = init_state[1].copy()
        ewma_init = float(init_state[2])
    else:
        A_init = A0.copy()
        b_init = np.zeros(d, dtype=np.float64)
        ewma_init = 12.0 * np.sqrt(h / 6.0)

    # Vectorized exact causal discounted normal equations via compiled-C lfilter + batched LAPACK solve
    A_all = np.empty((n, d, d), dtype=np.float64)
    b_all = np.empty((n, d), dtype=np.float64)

    n_pre = min(n, h)
    if n_pre > 0:
        A_all[:n_pre] = A_init[None, :, :]
        b_all[:n_pre] = b_init[None, :]

    if n > h:
        m = n - h
        # Observed strictly causal errors at times t = h .. n-1 from forecasts made at s = 0 .. n-h-1
        err_s = bg[h:] - base_pred[:m]
        err_clip = np.clip(err_s, -60.0, 60.0)
        phi_s = phi[:m]  # (m, d)

        # Input sequences for exact causal IIR: y[k] = lam * y[k-1] + u[k]
        u_A = (1.0 - lam) * A0[None, :, :] + phi_s[:, :, None] * phi_s[:, None, :]  # (m, d, d)
        u_b = phi_s * err_clip[:, None]  # (m, d)

        # Reshape u_A to (m, d*d) for single compiled-C lfilter call
        zi_A = (lam * A_init).reshape(1, d * d)
        A_post, _ = lfilter([1.0], [1.0, -lam], u_A.reshape(m, d * d), axis=0, zi=zi_A)
        A_all[h:] = A_post.reshape(m, d, d)

        zi_b = (lam * b_init).reshape(1, d)
        b_post, _ = lfilter([1.0], [1.0, -lam], u_b, axis=0, zi=zi_b)
        b_all[h:] = b_post

    # Batched 3D LAPACK solve: solves all n (d x d) systems in < 5ms!
    theta_all = np.linalg.solve(A_all, b_all[:, :, None])[:, :, 0]  # (n, d)
    corr_all = np.clip(np.sum(theta_all * phi, axis=1), -max_corr, max_corr)
    adapted = np.clip(base_pred + corr_all, 35.0, 450.0)

    # Strictly causal online EWMA of realized |bg[t] - adapted[t - h]| for calibrated PI80 scale
    alpha_scale = 0.03
    ewma_abs = np.empty(n, dtype=np.float64)
    if n_pre > 0:
        ewma_abs[:n_pre] = ewma_init
    if n > h:
        realized_abs = np.abs(bg[h:] - adapted[: n - h])
        zi_e = np.array([(1.0 - alpha_scale) * ewma_init], dtype=np.float64)
        ewma_post, _ = lfilter([alpha_scale], [1.0, -(1.0 - alpha_scale)], realized_abs, zi=zi_e)
        ewma_abs[h:] = ewma_post

    sigma_hat = np.maximum(3.0, 1.253314 * ewma_abs)

    if return_state:
        return adapted, sigma_hat, (A_all[-1].copy(), b_all[-1].copy(), float(ewma_abs[-1]))
    return adapted, sigma_hat
