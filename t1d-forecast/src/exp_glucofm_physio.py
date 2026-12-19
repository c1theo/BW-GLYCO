"""
BW-GLYCO-SSM (PhysioKalman-SSM) — GlucoFM-Bench (June 2026) Full Multi-Horizon Benchmark & Ablation.

Evaluates strictly causally on the exact canonical HuggingFace GlucoFM-Bench chronological 80/20 split
(train.parquet / test.parquet), 12-hour context (144 steps @ 5-min), horizons 15 / 30 / 60 / 90 min
(3 / 6 / 12 / 18 steps), stride=1 evaluation across ALL OpenAccess cohorts including all 6 T1D cohorts:
  ShanghaiT1DM, HUPA-UCM, AZT1D, Bris-T1D Open, T1DM-UOM, D1NAMO.

Ablation stages:
  S0_Base_Ridge                 : Raw causal lags + Ridge
  S1_CID_Ridge                  : + Causal Interstitial Deconvolution, SG Kinematics & Sensor Regime
  S2_MechCircImp_Huber          : + Bounded Mechanistic ODE Prior + Blind MOB/IOB + Circadian Harmonics
  S3_PhysioResidual_LGBM        : + Multi-Scale Nonlinear Residual LightGBM (clinically weighted)
  S4_OnlineRLS_ZeroInit         : + Strictly Causal Online Kalman/RLS TTA (zero prior, test-only)
  S5_OnlineRLS_FullShot         : + Train-Warm-Started Strictly Causal Online Kalman/RLS TTA
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

from benchmarks import (
    T1D_GLUCOFM_DATASETS,
    ceg_zone_a_pct,
    find_valid_window_starts,
    glycemic_range_rmse,
    hypo_f1,
    load_glucofm_parquet,
    seg_metrics,
    split_contiguous_5min_segments,
)
from physio_features import (
    apply_online_causal_rls,
    extract_causal_physio_features,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CTX_STEPS = 144
HORIZONS_STEPS = (3, 6, 12, 18)
HORIZONS_MIN = (15.0, 30.0, 60.0, 90.0)


def fit_ridge_multi(
    X: np.ndarray,
    Y: np.ndarray,
    alpha: float = 500.0,
    sample_weight: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    X_aug = np.empty((n, d + 1), dtype=np.float64)
    X_aug[:, :d] = X
    X_aug[:, d] = 1.0
    reg = np.zeros((d + 1, d + 1), dtype=np.float64)
    np.fill_diagonal(reg[:d, :d], alpha)
    if sample_weight is not None:
        w = sample_weight.astype(np.float64)
        Xw = X_aug * w[:, None]
        coef = np.linalg.solve(Xw.T @ X_aug + reg, Xw.T @ Y)
    else:
        coef = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Y)
    return coef[:d, :], coef[d, :]


def build_train_val_matrices(
    train_subjs: List[dict],
    stage: str,
    stride_tr: int = 4,
    val_frac: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Build strictly chronological intra-train 90% train / 10% val design matrices from train.parquet.
    Never touches test.parquet!
    """
    X_tr_l, Y_tr_l, P_tr_l = [], [], []
    X_va_l, Y_va_l, P_va_l = [], [], []
    max_h = max(HORIZONS_STEPS)
    feat_names: List[str] = []

    for s in train_subjs:
        segs = split_contiguous_5min_segments(s["ts"], s["bg"], min_len=CTX_STEPS + max_h)
        if not segs:
            continue
        subj_X, subj_Y, subj_P = [], [], []
        for seg_ts, seg_bg in segs:
            X, mech, names = extract_causal_physio_features(seg_bg, seg_ts, horizons_min=HORIZONS_MIN, stage=stage)
            if not feat_names:
                feat_names = names
            n = len(seg_bg)
            # Causal endpoint c = i + CTX_STEPS - 1 predicts seg_bg[c + h]
            c_idx = np.arange(CTX_STEPS - 1, n - max_h, stride_tr, dtype=np.int64)
            if c_idx.size == 0:
                continue
            Y_seg = np.column_stack([seg_bg[c_idx + h] for h in HORIZONS_STEPS])
            subj_X.append(X[c_idx])
            subj_Y.append(Y_seg)
            subj_P.append(mech[c_idx])
        if not subj_X:
            continue
        SX = np.vstack(subj_X)
        SY = np.vstack(subj_Y)
        SP = np.vstack(subj_P)
        m = len(SX)
        # Strict chronological 90/10 split within each subject's training partition
        split_pt = max(1, int(round((1.0 - val_frac) * m)))
        X_tr_l.append(SX[:split_pt])
        Y_tr_l.append(SY[:split_pt])
        P_tr_l.append(SP[:split_pt])
        if split_pt < m:
            X_va_l.append(SX[split_pt:])
            Y_va_l.append(SY[split_pt:])
            P_va_l.append(SP[split_pt:])

    return (
        np.vstack(X_tr_l),
        np.vstack(Y_tr_l),
        np.vstack(P_tr_l),
        np.vstack(X_va_l),
        np.vstack(Y_va_l),
        np.vstack(P_va_l),
        feat_names,
    )


def evaluate_glucofm_model(
    test_subjs: List[dict],
    train_subjs_map: Dict[Tuple[str, str], dict],
    stage: str,
    predict_fn,
    rls_mode: str = "none",  # 'none', 'zero_init', 'fullshot_warm'
    rls_lam: float = 0.992,
    rls_prior: float = 180.0,
    pi80_q: Optional[np.ndarray] = None,
) -> Dict[str, dict]:
    """
    Evaluate strictly causally on test.parquet (stride=1) across all 4 horizons (15, 30, 60, 90 min).
    Computes exact participant-level Mean & STD of RMSE, MAE, CEG Zone A %, SEG No-Risk %,
    SEG Mean Risk, Hypo <70 F1, Glycemic-Range RMSE, and PI80 Conformal Coverage %.
    """
    if pi80_q is None:
        pi80_q = np.array([1.2816, 1.2816, 1.2816, 1.2816], dtype=np.float64)

    # Storage per horizon -> per dataset -> list of per-participant metric dicts
    records: Dict[int, Dict[str, List[dict]]] = {int(hm): {} for hm in HORIZONS_MIN}
    # Also store pooled arrays for Hypo F1 & glycemic-range stratified RMSE per horizon
    pooled_true: Dict[int, List[np.ndarray]] = {int(hm): [] for hm in HORIZONS_MIN}
    pooled_pred: Dict[int, List[np.ndarray]] = {int(hm): [] for hm in HORIZONS_MIN}

    for s in test_subjs:
        ds = s["dataset"]
        sid = s["subject_id"]
        ts, bg = s["ts"], s["bg"]
        segs = split_contiguous_5min_segments(ts, bg, min_len=CTX_STEPS + min(HORIZONS_STEPS))
        if not segs:
            continue

        # Optional strictly causal train warm-start for RLS (uses ONLY train.parquet < test start!)
        init_states: Optional[List[Optional[tuple]]] = None
        if rls_mode == "fullshot_warm":
            tr_s = train_subjs_map.get((ds, sid))
            init_states = [None] * len(HORIZONS_STEPS)
            if tr_s is not None:
                tr_segs = split_contiguous_5min_segments(tr_s["ts"], tr_s["bg"], min_len=CTX_STEPS + max(HORIZONS_STEPS))
                for tr_ts, tr_bg in tr_segs:
                    X_tr, P_tr, names_tr = extract_causal_physio_features(tr_bg, tr_ts, horizons_min=HORIZONS_MIN, stage=stage)
                    base_tr = np.clip(predict_fn(X_tr, P_tr), 35.0, 450.0)
                    vp_tr = X_tr[:, names_tr.index("ad_vp")].astype(np.float64)
                    geq_tr = tr_bg - X_tr[:, names_tr.index("rel_ewma_6h")].astype(np.float64)
                    for hi, h_step in enumerate(HORIZONS_STEPS):
                        prior_h = rls_prior * (0.7 + 0.06 * h_step)
                        _, _, st_h = apply_online_causal_rls(
                            bg=tr_bg,
                            base_pred=base_tr[:, hi],
                            horizon_steps=h_step,
                            vp_causal=vp_tr,
                            g_eq_causal=geq_tr,
                            lam=rls_lam,
                            ridge_prior=prior_h,
                            max_corr=22.0,
                            init_state=init_states[hi],
                            return_state=True,
                        )
                        init_states[hi] = st_h

        # Collect predictions across all contiguous test segments for this participant
        subj_y_true = {hi: [] for hi in range(len(HORIZONS_STEPS))}
        subj_y_pred = {hi: [] for hi in range(len(HORIZONS_STEPS))}
        subj_sigma = {hi: [] for hi in range(len(HORIZONS_STEPS))}

        # Keep running RLS state across segments of the same test participant (strictly chronological!)
        cur_states = [None if init_states is None else init_states[hi] for hi in range(len(HORIZONS_STEPS))]

        for seg_ts, seg_bg in segs:
            n = len(seg_bg)
            X_seg, P_seg, names_seg = extract_causal_physio_features(seg_bg, seg_ts, horizons_min=HORIZONS_MIN, stage=stage)
            base_seg = np.clip(predict_fn(X_seg, P_seg), 35.0, 450.0)

            if rls_mode in ("zero_init", "fullshot_warm"):
                vp_seg = X_seg[:, names_seg.index("ad_vp")].astype(np.float64)
                geq_seg = seg_bg - X_seg[:, names_seg.index("rel_ewma_6h")].astype(np.float64)

            for hi, h_step in enumerate(HORIZONS_STEPS):
                if n < CTX_STEPS + h_step:
                    continue
                c_idx = np.arange(CTX_STEPS - 1, n - h_step, dtype=np.int64)
                if c_idx.size == 0:
                    continue

                if rls_mode == "none":
                    pred_all = base_seg[:, hi]
                    # Simple causal volatility-based scale for PI80 when RLS is off
                    sig_all = np.full(n, 10.0 * np.sqrt(h_step / 6.0), dtype=np.float64)
                else:
                    prior_h = rls_prior * (0.7 + 0.06 * h_step)
                    pred_all, sig_all, st_new = apply_online_causal_rls(
                        bg=seg_bg,
                        base_pred=base_seg[:, hi],
                        horizon_steps=h_step,
                        vp_causal=vp_seg,
                        g_eq_causal=geq_seg,
                        lam=rls_lam,
                        ridge_prior=prior_h,
                        max_corr=22.0,
                        init_state=cur_states[hi],
                        return_state=True,
                    )
                    cur_states[hi] = st_new

                subj_y_true[hi].append(seg_bg[c_idx + h_step])
                subj_y_pred[hi].append(pred_all[c_idx])
                subj_sigma[hi].append(sig_all[c_idx])

        for hi, hm in enumerate(HORIZONS_MIN):
            hm_i = int(hm)
            if not subj_y_true[hi]:
                continue
            yt = np.concatenate(subj_y_true[hi])
            yp = np.concatenate(subj_y_pred[hi])
            sg = np.concatenate(subj_sigma[hi])
            err = yp - yt
            rmse = float(np.sqrt(np.mean(err ** 2)))
            mae = float(np.mean(np.abs(err)))
            ceg_a = ceg_zone_a_pct(yt, yp)
            seg_risk, seg_a = seg_metrics(yt, yp)
            half_w = pi80_q[hi] * sg
            pi80_cov = float(np.mean((yt >= yp - half_w) & (yt <= yp + half_w)) * 100.0)

            records[hm_i].setdefault(ds, []).append({
                "subject_id": sid,
                "n_win": int(len(yt)),
                "rmse": rmse,
                "mae": mae,
                "ceg_a": ceg_a,
                "seg_risk": seg_risk,
                "seg_norisk": seg_a,
                "pi80_cov": pi80_cov,
            })
            pooled_true[hm_i].append(yt)
            pooled_pred[hm_i].append(yp)

    # Aggregate participant-level metrics per dataset and overall
    summary = {}
    for hm in HORIZONS_MIN:
        hm_i = int(hm)
        per_ds_out = {}
        all_rows = []
        t1d_rows = []
        for ds, rows in sorted(records[hm_i].items()):
            rmses = [r["rmse"] for r in rows]
            maes = [r["mae"] for r in rows]
            cegs = [r["ceg_a"] for r in rows]
            segs = [r["seg_norisk"] for r in rows]
            srisks = [r["seg_risk"] for r in rows]
            pi80s = [r["pi80_cov"] for r in rows]
            per_ds_out[ds] = {
                "n_subj": len(rows),
                "n_windows": int(sum(r["n_win"] for r in rows)),
                "rmse": round(float(np.mean(rmses)), 2),
                "rmse_std": round(float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0, 2),
                "mae": round(float(np.mean(maes)), 2),
                "ceg_a": round(float(np.mean(cegs)), 2),
                "seg_norisk": round(float(np.mean(segs)), 2),
                "seg_risk": round(float(np.mean(srisks)), 4),
                "pi80_cov": round(float(np.mean(pi80s)), 2),
            }
            all_rows.extend(rows)
            if ds in T1D_GLUCOFM_DATASETS:
                t1d_rows.extend(rows)

        yt_all = np.concatenate(pooled_true[hm_i])
        yp_all = np.concatenate(pooled_pred[hm_i])
        hf1, hprec, hrec = hypo_f1(yt_all, yp_all, threshold=70.0)
        gr_rmse = glycemic_range_rmse(yt_all, yp_all)

        summary[f"{hm_i}m"] = {
            "overall_open_n_subj": len(all_rows),
            "overall_open_n_win": int(len(yt_all)),
            "overall_open_rmse": round(float(np.mean([r["rmse"] for r in all_rows])), 2),
            "overall_open_rmse_std": round(float(np.std([r["rmse"] for r in all_rows], ddof=1)), 2),
            "overall_open_mae": round(float(np.mean([r["mae"] for r in all_rows])), 2),
            "overall_open_ceg_a": round(float(np.mean([r["ceg_a"] for r in all_rows])), 2),
            "overall_open_seg_norisk": round(float(np.mean([r["seg_norisk"] for r in all_rows])), 2),
            "overall_open_seg_risk": round(float(np.mean([r["seg_risk"] for r in all_rows])), 4),
            "overall_open_pi80_cov": round(float(np.mean([r["pi80_cov"] for r in all_rows])), 2),
            "t1d_6set_subj_mean_rmse": round(float(np.mean([r["rmse"] for r in t1d_rows])), 2),
            "t1d_6set_dataset_mean_rmse": round(float(np.mean([per_ds_out[d]["rmse"] for d in T1D_GLUCOFM_DATASETS if d in per_ds_out])), 2),
            "hypo_lt70_f1": round(hf1, 4),
            "hypo_lt70_prec": round(hprec, 4),
            "hypo_lt70_rec": round(hrec, 4),
            "glycemic_range_rmse": {k: round(v, 2) for k, v in gr_rmse.items()},
            "per_dataset": per_ds_out,
        }
    return summary


def calibrate_pi80_quantiles(
    train_subjs: List[dict],
    stage: str,
    predict_fn,
    rls_lam: float = 0.992,
    rls_prior: float = 180.0,
) -> np.ndarray:
    """
    Strictly calibrate 80% Conformal Prediction Interval multipliers q_h on the held-out
    last 10% chronological tail of train.parquet (ZERO test leakage!).
    """
    scores_by_h = [[] for _ in HORIZONS_STEPS]
    max_h = max(HORIZONS_STEPS)
    for s in train_subjs[::2]:  # fast representative 50% stride over train subjects
        segs = split_contiguous_5min_segments(s["ts"], s["bg"], min_len=CTX_STEPS + max_h + 60)
        if not segs:
            continue
        seg_ts, seg_bg = segs[-1]
        X_seg, P_seg, names_seg = extract_causal_physio_features(seg_bg, seg_ts, horizons_min=HORIZONS_MIN, stage=stage)
        base_seg = np.clip(predict_fn(X_seg, P_seg), 35.0, 450.0)
        vp_seg = X_seg[:, names_seg.index("ad_vp")].astype(np.float64)
        geq_seg = seg_bg - X_seg[:, names_seg.index("rel_ewma_6h")].astype(np.float64)
        n = len(seg_bg)
        val_start = max(CTX_STEPS - 1, int(0.90 * n))
        for hi, h_step in enumerate(HORIZONS_STEPS):
            if val_start >= n - h_step:
                continue
            prior_h = rls_prior * (0.7 + 0.06 * h_step)
            pred_all, sig_all = apply_online_causal_rls(
                bg=seg_bg,
                base_pred=base_seg[:, hi],
                horizon_steps=h_step,
                vp_causal=vp_seg,
                g_eq_causal=geq_seg,
                lam=rls_lam,
                ridge_prior=prior_h,
                max_corr=22.0,
            )
            c_idx = np.arange(val_start, n - h_step, dtype=np.int64)
            z = np.abs(seg_bg[c_idx + h_step] - pred_all[c_idx]) / np.maximum(sig_all[c_idx], 1.0)
            scores_by_h[hi].append(z)
    qs = []
    for hi in range(len(HORIZONS_STEPS)):
        z_all = np.concatenate(scores_by_h[hi])
        qs.append(float(np.quantile(z_all, 0.80)))
    return np.array(qs, dtype=np.float64)


def run_glucofm_ablation():
    t0 = time.time()
    print("=" * 82)
    print("GLUCOFM-BENCH FULL MULTI-HORIZON ABLATION & SOTA BENCHMARK (15/30/60/90m)")
    print("=" * 82)
    train_subjs = load_glucofm_parquet("train")
    test_subjs = load_glucofm_parquet("test")
    train_map = {(s["dataset"], s["subject_id"]): s for s in train_subjs}

    all_results = {}

    # --- S0: Base Ridge (stage='base') ---
    print("\n[Stage 0] S0_Base_Ridge (raw causal lags)...")
    X_tr0, Y_tr0, P_tr0, X_va0, Y_va0, P_va0, _ = build_train_val_matrices(train_subjs, stage="base", stride_tr=4)
    sc0 = StandardScaler()
    X_tr0_s = sc0.fit_transform(X_tr0)
    W0, b0 = fit_ridge_multi(X_tr0_s, Y_tr0 - P_tr0, alpha=500.0)
    pred0 = lambda X, P, W=W0, b=b0, sc=sc0: P + sc.transform(X) @ W + b
    all_results["S0_Base_Ridge"] = evaluate_glucofm_model(test_subjs, train_map, "base", pred0, rls_mode="none")
    _print_row("S0_Base_Ridge", all_results["S0_Base_Ridge"])

    # --- S1: +CID Ridge (stage='cid') ---
    print("\n[Stage 1] S1_CID_Ridge (+Causal Interstitial Deconvolution & Sensor Regime)...")
    X_tr1, Y_tr1, P_tr1, X_va1, Y_va1, P_va1, _ = build_train_val_matrices(train_subjs, stage="cid", stride_tr=4)
    sc1 = StandardScaler()
    X_tr1_s = sc1.fit_transform(X_tr1)
    W1, b1 = fit_ridge_multi(X_tr1_s, Y_tr1 - P_tr1, alpha=500.0)
    pred1 = lambda X, P, W=W1, b=b1, sc=sc1: P + sc.transform(X) @ W + b
    all_results["S1_CID_Ridge"] = evaluate_glucofm_model(test_subjs, train_map, "cid", pred1, rls_mode="none")
    _print_row("S1_CID_Ridge", all_results["S1_CID_Ridge"])

    # --- S2: +MechCircImp Ridge (stage='full') ---
    print("\n[Stage 2] S2_MechCircImp (+Mechanistic ODE Prior + Blind MOB/IOB + Circadian)...")
    X_tr2, Y_tr2, P_tr2, X_va2, Y_va2, P_va2, feat_names = build_train_val_matrices(train_subjs, stage="full", stride_tr=3)
    print(f"  Full-stage train={X_tr2.shape[0]:,}, intra-train val={X_va2.shape[0]:,}, D={X_tr2.shape[1]}")
    sc2 = StandardScaler()
    X_tr2_s = sc2.fit_transform(X_tr2)
    W2, b2 = fit_ridge_multi(X_tr2_s, Y_tr2 - P_tr2, alpha=1000.0)
    pred2 = lambda X, P, W=W2, b=b2, sc=sc2: P + sc.transform(X) @ W + b
    all_results["S2_MechCircImp"] = evaluate_glucofm_model(test_subjs, train_map, "full", pred2, rls_mode="none")
    _print_row("S2_MechCircImp", all_results["S2_MechCircImp"])

    # --- S3: +Multi-Scale Nonlinear Residual LightGBM (Clinically Weighted) ---
    print("\n[Stage 3] S3_PhysioResidual_LGBM (+Clinically-Weighted Multi-Scale Residual GBDT)...")
    Y_tr_lin = pred2(X_tr2, P_tr2)
    Y_va_lin = pred2(X_va2, P_va2)
    Res_tr = Y_tr2 - Y_tr_lin
    Res_va = Y_va2 - Y_va_lin

    lgb_models = []
    for hi, hm in enumerate(HORIZONS_MIN):
        # Gentle clinical risk weighting (extra focus on hypo <75 and severe hyper >230)
        y_h = Y_tr2[:, hi]
        sw = 1.0 + 0.30 * (y_h < 75.0).astype(np.float64) + 0.10 * (y_h > 230.0).astype(np.float64)
        m = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=700,
            learning_rate=0.04,
            num_leaves=63,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=5.0,
            reg_lambda=25.0,
            n_jobs=4,
            random_state=42 + hi,
            verbose=-1,
        )
        m.fit(
            X_tr2, Res_tr[:, hi],
            sample_weight=sw,
            eval_set=[(X_va2, Res_va[:, hi])],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        va_pred_h = Y_va_lin[:, hi] + m.predict(X_va2)
        va_rmse_h = float(np.sqrt(np.mean((va_pred_h - Y_va2[:, hi]) ** 2)))
        print(f"    Horizon {int(hm):2d}m: best_iter={m.best_iteration_:3d}, intra-train val RMSE={va_rmse_h:.2f}")
        lgb_models.append(m)

    def pred3(X, P):
        base = pred2(X, P)
        res_nl = np.column_stack([m.predict(X) for m in lgb_models])
        return base + res_nl

    all_results["S3_PhysioResidual_LGBM"] = evaluate_glucofm_model(test_subjs, train_map, "full", pred3, rls_mode="none")
    _print_row("S3_PhysioResidual_LGBM", all_results["S3_PhysioResidual_LGBM"])

    # Calibrate PI80 conformal quantiles strictly on train.parquet 10% validation tail
    pi80_q = calibrate_pi80_quantiles(train_subjs, "full", pred3, rls_lam=0.992, rls_prior=180.0)
    print(f"\nCalibrated Conformal PI80 multipliers (15/30/60/90m): {np.round(pi80_q, 3).tolist()}")

    # --- S4: +Online Causal RLS (Zero-Init, Test-Only) ---
    print("\n[Stage 4a] S4_OnlineRLS_ZeroInit (+Zero-Gradient Causal RLS, zero prior)...")
    all_results["S4_OnlineRLS_ZeroInit"] = evaluate_glucofm_model(
        test_subjs, train_map, "full", pred3,
        rls_mode="zero_init", rls_lam=0.990, rls_prior=220.0, pi80_q=pi80_q,
    )
    _print_row("S4_OnlineRLS_ZeroInit", all_results["S4_OnlineRLS_ZeroInit"])

    # --- S5: +Online Causal RLS (Full-Shot Train-Warm-Started) ---
    print("\n[Stage 4b] S5_OnlineRLS_FullShot (+Train-Warm-Started Causal RLS TTA)...")
    all_results["S5_OnlineRLS_FullShot"] = evaluate_glucofm_model(
        test_subjs, train_map, "full", pred3,
        rls_mode="fullshot_warm", rls_lam=0.994, rls_prior=160.0, pi80_q=pi80_q,
    )
    _print_row("S5_OnlineRLS_FullShot", all_results["S5_OnlineRLS_FullShot"])

    with open(RESULTS_DIR / "glucofm_ablation_lgbm.json", "w") as f:
        json.dump({"pi80_q": pi80_q.tolist(), "models": all_results}, f, indent=2)
    print(f"\nCompleted GlucoFM-Bench LGBM-Physio ablation in {time.time()-t0:.1f}s -> results/glucofm_ablation_lgbm.json")


def _print_row(label: str, res: dict):
    r15 = res["15m"]
    r30 = res["30m"]
    r60 = res["60m"]
    r90 = res["90m"]
    print(f"  {label:24s} | 15m:{r15['overall_open_rmse']:5.2f} | 30m:{r30['overall_open_rmse']:5.2f} (MAE {r30['overall_open_mae']:5.2f}, CEG-A {r30['overall_open_ceg_a']:5.2f}%, SEG {r30['overall_open_seg_norisk']:5.2f}%, PI80 {r30['overall_open_pi80_cov']:5.1f}%) | 60m:{r60['overall_open_rmse']:5.2f} | 90m:{r90['overall_open_rmse']:5.2f}")
    p30 = r30["per_dataset"]
    t1d_str = " | ".join(f"{k}:{p30[k]['rmse']:.2f}" for k in T1D_GLUCOFM_DATASETS if k in p30)
    print(f"    30m T1D 6-cohorts -> {t1d_str}")


if __name__ == "__main__":
    run_glucofm_ablation()
