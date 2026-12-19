"""
BW-GLYCO-SSM (PhysioKalman-SSM) — GlucoBench (ICLR 2025) 10-Seed Benchmark & Ablation.
Evaluates exact canonical GlucoBench splits (seeds 10..19, 60-min trajectory T=12, stride=6, start=192)
on BOTH Weinstock (200 T1D) and Dubosson/D1NAMO (T1D), ID & OD (cold-start 10% unseen subjects).

Strict zero-leakage protocol:
  - Every scaler, feature, mechanistic ODE prior, nonlinear residual model, and online RLS adapter
    is 100% strictly causal and computed independently per split segment.
  - Regularization, blend weights, and RLS priors are selected ONLY on `val`, NEVER on `test`/`test_ood`.
"""
from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

from benchmarks import (
    load_glucobench_interpolated,
    score_glucobench_predictions,
    split_glucobench_seed,
)
from physio_features import (
    apply_online_causal_rls,
    extract_causal_physio_features,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
HORIZONS_MIN_12 = tuple(float(5 * k) for k in range(1, 13))


def fit_huber_ridge_multi(
    X: np.ndarray,
    Y: np.ndarray,
    alpha: float = 500.0,
    delta: float = 20.0,
    n_iter: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast multi-output Huber-IRLS Ridge regression (convex, closed-form normal equations)."""
    n, d = X.shape
    X_aug = np.empty((n, d + 1), dtype=np.float64)
    X_aug[:, :d] = X
    X_aug[:, d] = 1.0
    reg = np.zeros((d + 1, d + 1), dtype=np.float64)
    np.fill_diagonal(reg[:d, :d], alpha)

    coef = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Y)
    for _ in range(n_iter):
        res = Y - X_aug @ coef
        rms = np.sqrt(np.mean(res ** 2, axis=1) + 1e-8)
        w = np.where(rms <= delta, 1.0, delta / rms)
        Xw = X_aug * w[:, None]
        coef = np.linalg.solve(Xw.T @ X_aug + reg, Xw.T @ Y)
    return coef[:d, :], coef[d, :]


def precompute_segment_features(
    df_segments: List[Tuple[int, np.ndarray, np.ndarray]],
    stage: str,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]]:
    cache = {}
    for sid, ts, gl in df_segments:
        X, mech, names = extract_causal_physio_features(gl, ts, horizons_min=HORIZONS_MIN_12, stage=stage)
        cache[sid] = (X, mech, gl, ts, names)
    return cache


def gather_training_matrix(
    segments: List[Tuple[int, np.ndarray, np.ndarray]],
    feat_cache: dict,
    min_ctx: int = 84,
    out_len: int = 12,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, rs, ps = [], [], []
    for sid, ts, gl in segments:
        X, mech, _, _, _ = feat_cache[sid]
        n = len(gl)
        t_indices = np.arange(min_ctx, n - out_len + 1, stride, dtype=np.int64)
        if t_indices.size == 0:
            continue
        c_idx = t_indices - 1
        Y_true = np.column_stack([gl[t_indices + k] for k in range(out_len)])
        P = mech[c_idx]
        xs.append(X[c_idx])
        rs.append(Y_true - P)
        ps.append(P)
    return np.vstack(xs), np.vstack(rs), np.vstack(ps)


def precompute_base_preds(
    segments: List[Tuple[int, np.ndarray, np.ndarray]],
    feat_cache: dict,
    predict_fn,
    start: int = 192,
    out_len: int = 12,
    stride: int = 6,
) -> List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Compute causal base predictions ONCE per segment up to c_max.
    Returns list of (sid, gl[:c_max], vp[:c_max], geq[:c_max], base_all[:c_max], c_eval, Y_true).
    """
    items = []
    for sid, ts, gl in segments:
        X, mech, _, _, names = feat_cache[sid]
        n = len(gl)
        if n < start + out_len:
            continue
        t_eval = np.arange(start, n - out_len + 1, stride, dtype=np.int64)
        c_eval = t_eval - 1
        c_max = int(c_eval[-1]) + 1
        base_all = np.clip(predict_fn(X[:c_max], mech[:c_max]), 35.0, 450.0)
        Y_true = np.column_stack([gl[t_eval + k] for k in range(out_len)])
        if "ad_vp" in names and "rel_ewma_6h" in names:
            vp = X[:c_max, names.index("ad_vp")].astype(np.float64)
            geq = gl[:c_max] - X[:c_max, names.index("rel_ewma_6h")].astype(np.float64)
        else:
            vp = np.zeros(c_max, dtype=np.float64)
            geq = np.full(c_max, float(np.mean(gl[:start])), dtype=np.float64)
        items.append((sid, gl[:c_max], vp, geq, base_all, c_eval, Y_true))
    return items


def eval_from_base_items(
    items: List[tuple],
    out_len: int = 12,
    use_rls: bool = False,
    rls_lam: float = 0.985,
    rls_prior: float = 350.0,
) -> Tuple[np.ndarray, np.ndarray]:
    y_trues, y_preds = [], []
    for sid, gl_sub, vp, geq, base_all, c_eval, Y_true in items:
        if not use_rls:
            Y_hat = base_all[c_eval]
        else:
            adapted = np.empty_like(base_all)
            for k in range(out_len):
                h_step = k + 1
                prior_k = rls_prior * (0.7 + 0.08 * h_step)
                ad_k, _ = apply_online_causal_rls(
                    bg=gl_sub,
                    base_pred=base_all[:, k],
                    horizon_steps=h_step,
                    vp_causal=vp,
                    g_eq_causal=geq,
                    lam=rls_lam,
                    ridge_prior=prior_k,
                    max_corr=20.0,
                )
                adapted[:, k] = ad_k
            Y_hat = adapted[c_eval]
        y_trues.append(Y_true)
        y_preds.append(Y_hat)
    return np.vstack(y_trues), np.vstack(y_preds)


def run_dataset_ablation(ds_name: str, train_stride_gbdt: int = 6) -> dict:
    print("\n" + "=" * 82, flush=True)
    print(f"GLUCOBENCH 10-SEED ABLATION & SOTA RUN: {ds_name.upper()}", flush=True)
    print("=" * 82, flush=True)
    t0 = time.time()
    df, cfg = load_glucobench_interpolated(ds_name)
    out_len = int(cfg["length_pred"])
    start = int(cfg["max_length_input"])
    stride = out_len // 2

    stages = [
        ("S0_Base_Ridge",        "base", False, False, False),
        ("S1_CID_Ridge",         "cid",  False, False, False),
        ("S2_Full_HuberPhysio",  "full", True,  False, False),
        ("S3_Full_Hybrid_GBDT",  "full", True,  True,  False),
        ("S4_BW_GLYCO_SSM_RLS",  "full", True,  True,  True),
    ]

    agg = {name: {"id_med_mse": [], "id_med_mae": [], "id_mean_mse": [], "id_mean_mae": [],
                  "od_med_mse": [], "od_med_mae": [], "od_mean_mse": [], "od_mean_mae": [],
                  "id_ceg_a_60m": [], "id_seg_60m": [], "od_ceg_a_60m": [], "od_seg_60m": [],
                  "val_med_rmse": []}
           for name, *_ in stages}

    is_small = (ds_name == "dubosson")
    tr_stride_lin = 1 if is_small else 2
    tr_stride_lgb = 1 if is_small else train_stride_gbdt
    alpha_candidates = [800.0, 2500.0, 8000.0] if is_small else [300.0, 1200.0, 4000.0]

    for seed in range(10, 20):
        t_seed = time.time()
        splits = split_glucobench_seed(df, cfg, seed)

        cache_by_stage = {}
        for st in ["base", "cid", "full"]:
            cache_by_stage[st] = {
                sp: precompute_segment_features(splits[sp], st)
                for sp in ["train", "val", "test", "test_ood"]
            }

        full_artifacts = {}

        for name, st, use_huber, use_gbdt, use_rls in stages:
            sc_dict = cache_by_stage[st]
            if name in ("S3_Full_Hybrid_GBDT", "S4_BW_GLYCO_SSM_RLS") and "lin_predict" in full_artifacts:
                lin_predict = full_artifacts["lin_predict"]
            else:
                X_tr, R_tr, _ = gather_training_matrix(splits["train"], sc_dict["train"], min_ctx=84, out_len=out_len, stride=tr_stride_lin)
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_tr)

                # Fast validation check for alpha (only evaluate at c_eval, not full prefix!)
                X_va_ev, R_va_ev, P_va_ev = gather_training_matrix(splits["val"], sc_dict["val"], min_ctx=start, out_len=out_len, stride=stride)
                Y_va_true_ev = P_va_ev + R_va_ev
                X_va_s = scaler.transform(X_va_ev)

                best_val = float("inf")
                best_wb = None
                for alpha in alpha_candidates:
                    if use_huber:
                        W, b = fit_huber_ridge_multi(X_tr_s, R_tr, alpha=alpha, delta=18.0, n_iter=3)
                    else:
                        W, b = fit_huber_ridge_multi(X_tr_s, R_tr, alpha=alpha, delta=1e9, n_iter=0)
                    Yv_hat = np.clip(P_va_ev + X_va_s @ W + b, 35.0, 450.0)
                    v_rmse = score_glucobench_predictions(Y_va_true_ev, Yv_hat)["median_rmse"]
                    if v_rmse < best_val:
                        best_val = v_rmse
                        best_wb = (W, b)

                W_best, b_best = best_wb

                def lin_predict(X_in, P_in, W_=W_best, b_=b_best, sc_=scaler):
                    return P_in + sc_.transform(X_in) @ W_ + b_

                if st == "full" and use_huber:
                    full_artifacts["lin_predict"] = lin_predict

            if not use_gbdt:
                pred_fn = lin_predict
            else:
                if "hybrid_predict" not in full_artifacts:
                    X_tr_g, R_tr_g, P_tr_g = gather_training_matrix(splits["train"], sc_dict["train"], min_ctx=84, out_len=out_len, stride=tr_stride_lgb)
                    Y_tr_true = P_tr_g + R_tr_g
                    Y_tr_lin = lin_predict(X_tr_g, P_tr_g)
                    Res_tr = Y_tr_true - Y_tr_lin

                    X_va_g, R_va_g, P_va_g = gather_training_matrix(splits["val"], sc_dict["val"], min_ctx=start, out_len=out_len, stride=stride)
                    Y_va_true = P_va_g + R_va_g
                    Y_va_lin = lin_predict(X_va_g, P_va_g)
                    Res_va = Y_va_true - Y_va_lin

                    lgb_models = []
                    for k in range(out_len):
                        params = dict(
                            objective="huber",
                            alpha=18.0,
                            n_estimators=180 if not is_small else 70,
                            learning_rate=0.05,
                            num_leaves=31 if not is_small else 10,
                            max_bin=127,
                            min_child_samples=100 if not is_small else 40,
                            subsample=0.8,
                            subsample_freq=1,
                            colsample_bytree=0.7,
                            reg_alpha=5.0,
                            reg_lambda=25.0,
                            n_jobs=4,
                            random_state=seed * 100 + k,
                            verbose=-1,
                        )
                        m = lgb.LGBMRegressor(**params)
                        m.fit(
                            X_tr_g, Res_tr[:, k],
                            eval_set=[(X_va_g, Res_va[:, k])],
                            callbacks=[lgb.early_stopping(20, verbose=False)],
                        )
                        lgb_models.append(m)

                    va_res_hat = np.column_stack([m.predict(X_va_g) for m in lgb_models])
                    best_w = 0.0
                    best_va_rmse = score_glucobench_predictions(Y_va_true, Y_va_lin)["median_rmse"]
                    for w_cand in [0.0, 0.25, 0.45, 0.65, 0.85, 1.0]:
                        sc_v = score_glucobench_predictions(Y_va_true, Y_va_lin + w_cand * va_res_hat)
                        if sc_v["median_rmse"] < best_va_rmse:
                            best_va_rmse = sc_v["median_rmse"]
                            best_w = w_cand

                    def hybrid_predict(X_in, P_in, lp_=lin_predict, ms_=lgb_models, w_=best_w):
                        base = lp_(X_in, P_in)
                        if w_ <= 0.0:
                            return base
                        res_nl = np.column_stack([m.predict(X_in) for m in ms_])
                        return base + w_ * res_nl

                    full_artifacts["hybrid_predict"] = hybrid_predict
                    full_artifacts["best_w_nl"] = best_w

                pred_fn = full_artifacts["hybrid_predict"]

            # Precompute base_items ONCE per split (reused between S3 and S4!)
            if name == "S4_BW_GLYCO_SSM_RLS" and "s3_items" in full_artifacts:
                val_items, id_items, od_items = full_artifacts["s3_items"]
            else:
                val_items = precompute_base_preds(splits["val"], sc_dict["val"], pred_fn, start=start, out_len=out_len, stride=stride)
                id_items = precompute_base_preds(splits["test"], sc_dict["test"], pred_fn, start=start, out_len=out_len, stride=stride)
                od_items = precompute_base_preds(splits["test_ood"], sc_dict["test_ood"], pred_fn, start=start, out_len=out_len, stride=stride)
                if name == "S3_Full_Hybrid_GBDT":
                    full_artifacts["s3_items"] = (val_items, id_items, od_items)

            rls_lam, rls_prior = 0.985, 450.0
            if use_rls:
                best_rls_val = float("inf")
                for lam_c, pri_c in [(0.985, 800.0), (0.985, 350.0), (0.992, 180.0)]:
                    Yv, Yv_hat = eval_from_base_items(val_items, out_len=out_len, use_rls=True, rls_lam=lam_c, rls_prior=pri_c)
                    vr = score_glucobench_predictions(Yv, Yv_hat)["median_rmse"]
                    if vr < best_rls_val:
                        best_rls_val = vr
                        rls_lam, rls_prior = lam_c, pri_c

            Yv, Yv_hat = eval_from_base_items(val_items, out_len=out_len, use_rls=use_rls, rls_lam=rls_lam, rls_prior=rls_prior)
            Yid, Yid_hat = eval_from_base_items(id_items, out_len=out_len, use_rls=use_rls, rls_lam=rls_lam, rls_prior=rls_prior)
            Yod, Yod_hat = eval_from_base_items(od_items, out_len=out_len, use_rls=use_rls, rls_lam=rls_lam, rls_prior=rls_prior)

            sv = score_glucobench_predictions(Yv, Yv_hat)
            sid_sc = score_glucobench_predictions(Yid, Yid_hat)
            sod_sc = score_glucobench_predictions(Yod, Yod_hat)

            agg[name]["val_med_rmse"].append(sv["median_rmse"])
            agg[name]["id_med_mse"].append(sid_sc["median_mse"])
            agg[name]["id_med_mae"].append(sid_sc["median_mae"])
            agg[name]["id_mean_mse"].append(sid_sc["mean_mse"])
            agg[name]["id_mean_mae"].append(sid_sc["mean_mae"])
            agg[name]["id_ceg_a_60m"].append(sid_sc["ceg_a_60m"])
            agg[name]["id_seg_60m"].append(sid_sc["seg_norisk_60m"])

            agg[name]["od_med_mse"].append(sod_sc["median_mse"])
            agg[name]["od_med_mae"].append(sod_sc["median_mae"])
            agg[name]["od_mean_mse"].append(sod_sc["mean_mse"])
            agg[name]["od_mean_mae"].append(sod_sc["mean_mae"])
            agg[name]["od_ceg_a_60m"].append(sod_sc["ceg_a_60m"])
            agg[name]["od_seg_60m"].append(sod_sc["seg_norisk_60m"])

        s4_id = math.sqrt(agg["S4_BW_GLYCO_SSM_RLS"]["id_med_mse"][-1])
        s4_od = math.sqrt(agg["S4_BW_GLYCO_SSM_RLS"]["od_med_mse"][-1])
        print(f"  Seed {seed} done ({time.time()-t_seed:.1f}s) | w_nl={full_artifacts.get('best_w_nl',0):.2f} | S4 ID RMSE={s4_id:.2f}, OD RMSE={s4_od:.2f}", flush=True)

    summary = {}
    print(f"\n--- {ds_name.upper()} 10-SEED SUMMARY ({time.time()-t0:.1f}s) ---", flush=True)
    print(f"{'Model':24s} | {'ID RMSE':>8s} {'ID MAE':>7s} {'ID MeanR':>8s} | {'OD RMSE':>8s} {'OD MAE':>7s} {'OD MeanR':>8s} | {'ID SEG60':>8s} {'OD SEG60':>8s}", flush=True)
    for name, *_ in stages:
        d = agg[name]
        id_rmse = math.sqrt(float(np.mean(d["id_med_mse"])))
        id_mae = float(np.mean(d["id_med_mae"]))
        id_mean_r = math.sqrt(float(np.mean(d["id_mean_mse"])))
        od_rmse = math.sqrt(float(np.mean(d["od_med_mse"])))
        od_mae = float(np.mean(d["od_med_mae"]))
        od_mean_r = math.sqrt(float(np.mean(d["od_mean_mse"])))
        id_seg = float(np.mean(d["id_seg_60m"]))
        od_seg = float(np.mean(d["od_seg_60m"]))
        print(f"{name:24s} | {id_rmse:8.2f} {id_mae:7.2f} {id_mean_r:8.2f} | {od_rmse:8.2f} {od_mae:7.2f} {od_mean_r:8.2f} | {id_seg:7.2f}% {od_seg:7.2f}%", flush=True)
        summary[name] = {
            "id_median_rmse": round(id_rmse, 4),
            "id_median_mae": round(id_mae, 4),
            "id_mean_rmse": round(id_mean_r, 4),
            "id_mean_mae": round(float(np.mean(d["id_mean_mae"])), 4),
            "id_ceg_a_60m": round(float(np.mean(d["id_ceg_a_60m"])), 2),
            "id_seg_norisk_60m": round(id_seg, 2),
            "od_median_rmse": round(od_rmse, 4),
            "od_median_mae": round(od_mae, 4),
            "od_mean_rmse": round(od_mean_r, 4),
            "od_mean_mae": round(float(np.mean(d["od_mean_mae"])), 4),
            "od_ceg_a_60m": round(float(np.mean(d["od_ceg_a_60m"])), 2),
            "od_seg_norisk_60m": round(od_seg, 2),
            "val_median_rmse": round(float(np.mean(d["val_med_rmse"])), 4),
        }
    return summary


if __name__ == "__main__":
    res_dub = run_dataset_ablation("dubosson", train_stride_gbdt=1)
    res_wei = run_dataset_ablation("weinstock", train_stride_gbdt=6)
    out = {"dubosson": res_dub, "weinstock": res_wei}
    with open(RESULTS_DIR / "glucobench_ablation.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/glucobench_ablation.json", flush=True)
