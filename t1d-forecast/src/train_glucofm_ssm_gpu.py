"""
BW-GLYCO-SSM / PhysioKalman-SSM — Full GPU Training, Ablation & Evaluation on GlucoFM-Bench (Jun 2026).

100% Strictly Causal Evaluation (Zero Future Leakage):
  - Trains strictly on HuggingFace `glucofmbench/GlucoFM-Bench` train.parquet (first 80% chronological),
    using an intra-train chronological 90/10 train/val split for early stopping, blend weights, and
    conformal PI80 quantile calibration.
  - Evaluates strictly on test.parquet (final 20% chronological), 12h context (144 steps @ 5-min),
    stride=1 evaluation across ALL 4 horizons: 15, 30, 60, 90 min (3, 6, 12, 18 steps).
  - Full ablation across ALL 10 valid OpenAccess cohorts (314 subjects) including ALL 6 T1D cohorts:
    ShanghaiT1DM, HUPA-UCM, AZT1D, Bris-T1D Open, T1DM-UOM, D1NAMO.
"""
from __future__ import annotations

import json
import math
import pickle
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

from benchmarks import (
    T1D_GLUCOFM_DATASETS,
    ceg_zone_a_pct,
    glycemic_range_rmse,
    hypo_f1,
    load_glucofm_parquet,
    seg_metrics,
    split_contiguous_5min_segments,
)
from physio_features import (
    apply_online_causal_rls,
    extract_causal_physio_features,
    mechanistic_ode_forecast,
)
from physio_kalman_ssm import (
    PhysioKalmanSSMNet,
    clinical_seg_heteroscedastic_loss,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CTX_STEPS = 144
ALL_18_MIN = tuple(float(5 * k) for k in range(1, 19))  # 5, 10, ..., 90 min
EVAL_H_STEPS = (3, 6, 12, 18)   # 15, 30, 60, 90 min
EVAL_H_IDX = (2, 5, 11, 17)     # 0-based indices into 18-step trajectory
EVAL_H_MIN = (15, 30, 60, 90)


class ContiguousSegmentWindowDataset(Dataset):
    """Zero-copy indexed dataset over precomputed strictly causal segments."""

    def __init__(
        self,
        segments_bg: List[np.ndarray],
        segments_ctx: List[np.ndarray],
        segments_mech: List[np.ndarray],
        index_pairs: np.ndarray,  # (N, 2) -> (seg_id, c_idx) where causal window is [c_idx-143 : c_idx+1]
        ctx_steps: int = 144,
        out_steps: int = 18,
    ):
        self.segments_bg = segments_bg
        self.segments_ctx = segments_ctx
        self.segments_mech = segments_mech
        self.index_pairs = index_pairs
        self.ctx_steps = ctx_steps
        self.out_steps = out_steps

    def __len__(self) -> int:
        return len(self.index_pairs)

    def __getitem__(self, idx: int):
        seg_id, c = int(self.index_pairs[idx, 0]), int(self.index_pairs[idx, 1])
        bg = self.segments_bg[seg_id]
        seq = bg[c - self.ctx_steps + 1 : c + 1]
        y = bg[c + 1 : c + 1 + self.out_steps]
        ctx = self.segments_ctx[seg_id][c]
        mech = self.segments_mech[seg_id][c]
        return seq, ctx, mech, y


def fit_ridge_multi(X: np.ndarray, Y: np.ndarray, alpha: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    X_aug = np.empty((n, d + 1), dtype=np.float64)
    X_aug[:, :d] = X
    X_aug[:, d] = 1.0
    reg = np.zeros((d + 1, d + 1), dtype=np.float64)
    np.fill_diagonal(reg[:d, :d], alpha)
    coef = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Y)
    return coef[:d, :], coef[d, :]


def extract_segment_18step_bundle(seg_bg: np.ndarray, seg_ts: np.ndarray, stage: str = "full"):
    """
    Compute strictly causal physiological features + 18-step bounded mechanistic ODE prior (5..90m)
    for a contiguous 5-min segment.
    """
    X_feat, mech_4, names = extract_causal_physio_features(
        seg_bg, seg_ts, horizons_min=(15.0, 30.0, 60.0, 90.0), stage=stage
    )
    if stage == "base":
        mech_18 = np.repeat(seg_bg[:, None], 18, axis=1).astype(np.float32)
    else:
        g_int = seg_bg + X_feat[:, names.index("sg_w7_c0_rel")].astype(np.float64)
        gp_ad = seg_bg + X_feat[:, names.index("ad_gp_rel")].astype(np.float64)
        vp_ad = X_feat[:, names.index("ad_vp")].astype(np.float64)
        ap_ad = X_feat[:, names.index("ad_ap")].astype(np.float64)
        g_eq = seg_bg - X_feat[:, names.index("rel_ewma_6h")].astype(np.float64)
        mech_18 = mechanistic_ode_forecast(
            g_int=g_int,
            g_p=gp_ad,
            v_p=vp_ad,
            a_p=ap_ad,
            g_eq=g_eq,
            horizons_min=ALL_18_MIN,
            tau_int=10.0,
            gamma_rev=1.0 / 180.0,
            lam_pos=1.0 / 32.0,
            lam_neg=1.0 / 42.0,
            mu_acc=1.0 / 18.0,
        ).astype(np.float32)
    return X_feat, mech_4, mech_18, names


def predict_ssm_on_segment(
    model: PhysioKalmanSSMNet,
    scaler: StandardScaler,
    seg_bg: np.ndarray,
    X_feat: np.ndarray,
    mech_18: np.ndarray,
    device: torch.device,
    c_indices: Optional[np.ndarray] = None,
    batch_size: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run GPU PhysioKalmanSSMNet strictly causally on a contiguous segment.
    For any causal index c < CTX_STEPS - 1, left-pads seq_bg with seg_bg[0] (strictly causal!).
    Returns (mu_4 [len(c_indices), 4], sigma_4 [len(c_indices), 4]) at horizons 15/30/60/90m.
    """
    n = len(seg_bg)
    if c_indices is None:
        c_indices = np.arange(n, dtype=np.int64)
    m = len(c_indices)
    if m == 0:
        return np.empty((0, 4), dtype=np.float64), np.empty((0, 4), dtype=np.float64)

    X_s = scaler.transform(X_feat[c_indices]).astype(np.float32)
    M_s = mech_18[c_indices].astype(np.float32)
    bg_pad = np.concatenate([np.full(CTX_STEPS - 1, seg_bg[0], dtype=np.float32), seg_bg.astype(np.float32)])

    mu_out = np.empty((m, 4), dtype=np.float64)
    sig_out = np.empty((m, 4), dtype=np.float64)
    eval_idx = list(EVAL_H_IDX)

    model.eval()
    with torch.no_grad():
        for b0 in range(0, m, batch_size):
            b1 = min(m, b0 + batch_size)
            cs = c_indices[b0:b1]
            # Strictly causal slice: bg_pad[c : c + CTX_STEPS] == seg_bg[c - CTX_STEPS + 1 : c + 1]
            seq_batch = np.stack([bg_pad[c : c + CTX_STEPS] for c in cs], axis=0)
            seq_t = torch.from_numpy(seq_batch).to(device, non_blocking=True)
            ctx_t = torch.from_numpy(X_s[b0:b1]).to(device, non_blocking=True)
            mech_t = torch.from_numpy(M_s[b0:b1]).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mu_18, sig_18 = model(seq_t, ctx_t, mech_t)
            mu_out[b0:b1] = mu_18[:, eval_idx].float().cpu().numpy()
            sig_out[b0:b1] = sig_18[:, eval_idx].float().cpu().numpy()
    return mu_out, sig_out


def evaluate_glucofm_pipeline(
    test_subjs: List[dict],
    train_subjs_map: Dict[Tuple[str, str], dict],
    stage: str,
    predict_segment_fn,
    rls_mode: str = "none",  # 'none', 'zero_init', 'fullshot_warm'
    rls_lam: float = 0.992,
    rls_prior: float = 200.0,
    use_circ_rls: bool = True,
    pi80_q: Optional[np.ndarray] = None,
) -> Dict[str, dict]:
    """
    Evaluate strictly causally on test.parquet (stride=1) across all 4 horizons (15, 30, 60, 90m).
    `predict_segment_fn(seg_bg, seg_ts)` -> (mu_all [N, 4], sig_all [N, 4], X_feat, names)
    """
    if pi80_q is None:
        pi80_q = np.array([1.2816, 1.2816, 1.2816, 1.2816], dtype=np.float64)

    records: Dict[int, Dict[str, List[dict]]] = {hm: {} for hm in EVAL_H_MIN}
    pooled_true: Dict[int, List[np.ndarray]] = {hm: [] for hm in EVAL_H_MIN}
    pooled_pred: Dict[int, List[np.ndarray]] = {hm: [] for hm in EVAL_H_MIN}

    for s in test_subjs:
        ds, sid, ts, bg = s["dataset"], s["subject_id"], s["ts"], s["bg"]
        segs = split_contiguous_5min_segments(ts, bg, min_len=CTX_STEPS + min(EVAL_H_STEPS))
        if not segs:
            continue

        # Optional strictly causal train warm-start for RLS (uses ONLY train.parquet < test start!)
        init_states: Optional[List[Optional[tuple]]] = None
        if rls_mode == "fullshot_warm":
            tr_s = train_subjs_map.get((ds, sid))
            init_states = [None] * 4
            if tr_s is not None:
                tr_segs = split_contiguous_5min_segments(tr_s["ts"], tr_s["bg"], min_len=CTX_STEPS + max(EVAL_H_STEPS))
                for tr_ts, tr_bg in tr_segs:
                    mu_tr, _, X_tr, names_tr = predict_segment_fn(tr_bg, tr_ts)
                    base_tr = np.clip(mu_tr, 35.0, 450.0)
                    vp_tr = X_tr[:, names_tr.index("ad_vp")].astype(np.float64)
                    geq_tr = tr_bg - X_tr[:, names_tr.index("rel_ewma_6h")].astype(np.float64)
                    circ_tr = (
                        X_tr[:, names_tr.index("circ_sin_k1")].astype(np.float64),
                        X_tr[:, names_tr.index("circ_cos_k1")].astype(np.float64),
                    ) if use_circ_rls else None
                    for hi, h_step in enumerate(EVAL_H_STEPS):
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
                            circ_sin_cos=circ_tr if h_step >= 12 else None,
                        )
                        init_states[hi] = st_h

        subj_y_true = {hi: [] for hi in range(4)}
        subj_y_pred = {hi: [] for hi in range(4)}
        subj_sigma = {hi: [] for hi in range(4)}
        cur_states = [None if init_states is None else init_states[hi] for hi in range(4)]

        for seg_ts, seg_bg in segs:
            n = len(seg_bg)
            mu_seg, sig_seg, X_seg, names_seg = predict_segment_fn(seg_bg, seg_ts)
            base_seg = np.clip(mu_seg, 35.0, 450.0)

            if rls_mode in ("zero_init", "fullshot_warm"):
                vp_seg = X_seg[:, names_seg.index("ad_vp")].astype(np.float64)
                geq_seg = seg_bg - X_seg[:, names_seg.index("rel_ewma_6h")].astype(np.float64)
                circ_seg = (
                    X_seg[:, names_seg.index("circ_sin_k1")].astype(np.float64),
                    X_seg[:, names_seg.index("circ_cos_k1")].astype(np.float64),
                ) if use_circ_rls else None

            for hi, h_step in enumerate(EVAL_H_STEPS):
                if n < CTX_STEPS + h_step:
                    continue
                c_idx = np.arange(CTX_STEPS - 1, n - h_step, dtype=np.int64)
                if c_idx.size == 0:
                    continue

                if rls_mode == "none":
                    pred_all = base_seg[:, hi]
                    sig_all = sig_seg[:, hi]
                else:
                    prior_h = rls_prior * (0.7 + 0.06 * h_step)
                    pred_all, rls_sig, st_new = apply_online_causal_rls(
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
                        circ_sin_cos=circ_seg if h_step >= 12 else None,
                    )
                    cur_states[hi] = st_new
                    # Combine neural heteroscedastic sigma + online causal RLS error scale
                    sig_all = 0.5 * sig_seg[:, hi] + 0.5 * rls_sig

                subj_y_true[hi].append(seg_bg[c_idx + h_step])
                subj_y_pred[hi].append(pred_all[c_idx])
                subj_sigma[hi].append(sig_all[c_idx])

        for hi, hm in enumerate(EVAL_H_MIN):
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

            records[hm].setdefault(ds, []).append({
                "subject_id": sid,
                "n_win": int(len(yt)),
                "rmse": rmse,
                "mae": mae,
                "ceg_a": ceg_a,
                "seg_risk": seg_risk,
                "seg_norisk": seg_a,
                "pi80_cov": pi80_cov,
            })
            pooled_true[hm].append(yt)
            pooled_pred[hm].append(yp)

    summary = {}
    for hm in EVAL_H_MIN:
        per_ds_out = {}
        all_rows = []
        t1d_rows = []
        for ds, rows in sorted(records[hm].items()):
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

        yt_all = np.concatenate(pooled_true[hm])
        yp_all = np.concatenate(pooled_pred[hm])
        hf1, hprec, hrec = hypo_f1(yt_all, yp_all, threshold=70.0)
        gr_rmse = glycemic_range_rmse(yt_all, yp_all)

        summary[f"{hm}m"] = {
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


def _print_row(label: str, res: dict):
    r15, r30, r60, r90 = res["15m"], res["30m"], res["60m"], res["90m"]
    print(
        f"  {label:28s} | 15m:{r15['overall_open_rmse']:5.2f} | "
        f"30m:{r30['overall_open_rmse']:5.2f} (MAE {r30['overall_open_mae']:5.2f}, CEG-A {r30['overall_open_ceg_a']:5.2f}%, "
        f"SEG {r30['overall_open_seg_norisk']:5.2f}%, HypoF1 {r30['hypo_lt70_f1']:.3f}, PI80 {r30['overall_open_pi80_cov']:5.1f}%) | "
        f"60m:{r60['overall_open_rmse']:5.2f} | 90m:{r90['overall_open_rmse']:5.2f}",
        flush=True,
    )
    p30 = r30["per_dataset"]
    t1d_str = " | ".join(f"{k}:{p30[k]['rmse']:.2f}" for k in T1D_GLUCOFM_DATASETS if k in p30)
    print(f"    30m T1D 6-cohorts -> {t1d_str} (6-T1D mean={r30['t1d_6set_dataset_mean_rmse']:.2f})", flush=True)


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 86, flush=True)
    print(f"BW-GLYCO-SSM (PhysioKalman-SSM) — GLUCOFM-BENCH FULL GPU PIPELINE ({device})", flush=True)
    print("=" * 86, flush=True)

    train_subjs = load_glucofm_parquet("train")
    test_subjs = load_glucofm_parquet("test")
    train_map = {(s["dataset"], s["subject_id"]): s for s in train_subjs}
    all_results: Dict[str, dict] = {}

    # ------------------------------------------------------------------
    # STEP 1: Fast Linear Ablation S0 (Base) & S1 (+CID)
    # ------------------------------------------------------------------
    for st_name, st_key in [("S0_Base_Ridge", "base"), ("S1_CID_Ridge", "cid")]:
        print(f"\n[Ablation] {st_name}...", flush=True)
        X_l, Y_l, P_l = [], [], []
        for s in train_subjs:
            for seg_ts, seg_bg in split_contiguous_5min_segments(s["ts"], s["bg"], min_len=CTX_STEPS + 18):
                X, P4, _ = extract_causal_physio_features(seg_bg, seg_ts, horizons_min=(15.0, 30.0, 60.0, 90.0), stage=st_key)
                c_idx = np.arange(CTX_STEPS - 1, len(seg_bg) - 18, 4, dtype=np.int64)
                if c_idx.size == 0:
                    continue
                X_l.append(X[c_idx])
                P_l.append(P4[c_idx])
                Y_l.append(np.column_stack([seg_bg[c_idx + h] for h in EVAL_H_STEPS]))
        X_tr_a, Y_tr_a, P_tr_a = np.vstack(X_l), np.vstack(Y_l), np.vstack(P_l)
        sc_a = StandardScaler()
        W_a, b_a = fit_ridge_multi(sc_a.fit_transform(X_tr_a), Y_tr_a - P_tr_a, alpha=600.0)

        def _pred_seg_a(seg_bg, seg_ts, st_=st_key, sc_=sc_a, W_=W_a, b_=b_a):
            X, P4, names = extract_causal_physio_features(seg_bg, seg_ts, horizons_min=(15.0, 30.0, 60.0, 90.0), stage=st_)
            mu = P4 + sc_.transform(X) @ W_ + b_
            sig = np.tile(np.array([7.0, 11.0, 18.0, 24.0]), (len(seg_bg), 1))
            return mu, sig, X, names

        all_results[st_name] = evaluate_glucofm_pipeline(test_subjs, train_map, st_key, _pred_seg_a, rls_mode="none")
        _print_row(st_name, all_results[st_name])

    # ------------------------------------------------------------------
    # STEP 2: Precompute Full-Stage Causal Features for ALL Train Segments
    # ------------------------------------------------------------------
    print("\n[Precompute] Extracting strictly causal full physiological features for train.parquet...", flush=True)
    t_pre = time.time()
    segs_bg: List[np.ndarray] = []
    segs_ctx_raw: List[np.ndarray] = []
    segs_mech18: List[np.ndarray] = []
    segs_mech4: List[np.ndarray] = []
    tr_pairs: List[np.ndarray] = []
    va_pairs: List[np.ndarray] = []
    feat_names: List[str] = []

    stride_tr = 3
    for s in train_subjs:
        segs = split_contiguous_5min_segments(s["ts"], s["bg"], min_len=CTX_STEPS + 18)
        if not segs:
            continue
        subj_pairs = []
        for seg_ts, seg_bg in segs:
            X_f, P4, P18, names = extract_segment_18step_bundle(seg_bg, seg_ts, stage="full")
            if not feat_names:
                feat_names = names
            seg_id = len(segs_bg)
            segs_bg.append(seg_bg.astype(np.float32))
            segs_ctx_raw.append(X_f.astype(np.float32))
            segs_mech18.append(P18.astype(np.float32))
            segs_mech4.append(P4.astype(np.float32))
            cs = np.arange(CTX_STEPS - 1, len(seg_bg) - 18, stride_tr, dtype=np.int64)
            if cs.size > 0:
                subj_pairs.append(np.column_stack([np.full(cs.size, seg_id, dtype=np.int64), cs]))
        if not subj_pairs:
            continue
        sp = np.vstack(subj_pairs)
        split_pt = max(1, int(round(0.90 * len(sp))))
        tr_pairs.append(sp[:split_pt])
        if split_pt < len(sp):
            va_pairs.append(sp[split_pt:])

    tr_idx = np.vstack(tr_pairs)
    va_idx = np.vstack(va_pairs)
    print(f"  Precomputed {len(segs_bg)} train segments in {time.time()-t_pre:.1f}s | "
          f"train_win={len(tr_idx):,}, val_win={len(va_idx):,}, D={len(feat_names)}", flush=True)

    # Fit StandardScaler STRICTLY on train windows (never val or test!)
    X_tr_tab = np.vstack([segs_ctx_raw[sid][c] for sid, c in tr_idx])
    Y_tr_4 = np.vstack([segs_bg[sid][c + np.array(EVAL_H_STEPS)] for sid, c in tr_idx]).astype(np.float64)
    P_tr_4 = np.vstack([segs_mech4[sid][c] for sid, c in tr_idx]).astype(np.float64)

    X_va_tab = np.vstack([segs_ctx_raw[sid][c] for sid, c in va_idx])
    Y_va_4 = np.vstack([segs_bg[sid][c + np.array(EVAL_H_STEPS)] for sid, c in va_idx]).astype(np.float64)
    P_va_4 = np.vstack([segs_mech4[sid][c] for sid, c in va_idx]).astype(np.float64)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_tab).astype(np.float32)
    X_va_s = scaler.transform(X_va_tab).astype(np.float32)

    # Standardize segment context arrays in place for GPU Dataset
    segs_ctx_scaled = [scaler.transform(x).astype(np.float32) for x in segs_ctx_raw]

    # --- S2: +MechCircImp Ridge ---
    print("\n[Ablation] S2_MechCircImp (+Mechanistic ODE Prior + Blind MOB/IOB + Circadian)...", flush=True)
    W2, b2 = fit_ridge_multi(X_tr_s, Y_tr_4 - P_tr_4, alpha=1000.0)

    def _pred_seg_s2(seg_bg, seg_ts):
        X, P4, names = extract_causal_physio_features(seg_bg, seg_ts, horizons_min=(15.0, 30.0, 60.0, 90.0), stage="full")
        mu = P4 + scaler.transform(X) @ W2 + b2
        sig = np.tile(np.array([7.0, 11.0, 18.0, 24.0]), (len(seg_bg), 1))
        return mu, sig, X, names

    all_results["S2_MechCircImp"] = evaluate_glucofm_pipeline(test_subjs, train_map, "full", _pred_seg_s2, rls_mode="none")
    _print_row("S2_MechCircImp", all_results["S2_MechCircImp"])

    # ------------------------------------------------------------------
    # STEP 3: Train Orthogonal PhysioResidual-LGBM (Clinically Weighted)
    # ------------------------------------------------------------------
    print("\n[Stage 3a] Training Clinically-Weighted PhysioResidual-LGBM...", flush=True)
    Y_tr_lin = P_tr_4 + X_tr_s @ W2 + b2
    Y_va_lin = P_va_4 + X_va_s @ W2 + b2
    Res_tr = Y_tr_4 - Y_tr_lin
    Res_va = Y_va_4 - Y_va_lin

    lgb_models = []
    va_lgb_pred = np.empty_like(Y_va_4)
    for hi, hm in enumerate(EVAL_H_MIN):
        y_h = Y_tr_4[:, hi]
        sw = 1.0 + 0.25 * (y_h < 75.0).astype(np.float64) + 0.10 * (y_h > 230.0).astype(np.float64)
        m = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=650,
            learning_rate=0.045,
            num_leaves=63,
            max_bin=127,
            min_child_samples=90,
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
            X_tr_tab, Res_tr[:, hi],
            sample_weight=sw,
            eval_set=[(X_va_tab, Res_va[:, hi])],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        va_lgb_pred[:, hi] = Y_va_lin[:, hi] + m.predict(X_va_tab)
        vr = float(np.sqrt(np.mean((va_lgb_pred[:, hi] - Y_va_4[:, hi]) ** 2)))
        print(f"    LGBM {hm:2d}m | best_iter={m.best_iteration_:3d} | intra-train val RMSE={vr:.2f}", flush=True)
        lgb_models.append(m)

    def _pred_seg_lgb(seg_bg, seg_ts):
        X, P4, names = extract_causal_physio_features(seg_bg, seg_ts, horizons_min=(15.0, 30.0, 60.0, 90.0), stage="full")
        mu = P4 + scaler.transform(X) @ W2 + b2 + np.column_stack([m.predict(X) for m in lgb_models])
        sig = np.tile(np.array([6.5, 10.5, 17.0, 23.0]), (len(seg_bg), 1))
        return mu, sig, X, names

    all_results["S3a_PhysioResidual_LGBM"] = evaluate_glucofm_pipeline(test_subjs, train_map, "full", _pred_seg_lgb, rls_mode="none")
    _print_row("S3a_PhysioResidual_LGBM", all_results["S3a_PhysioResidual_LGBM"])

    # ------------------------------------------------------------------
    # STEP 4: Train Differentiable GPU PhysioKalman-SSM (All 18 Steps!)
    # ------------------------------------------------------------------
    print("\n[Stage 3b] Training PyTorch GPU PhysioKalman-SSM (18-step dense trajectory)...", flush=True)
    t_gpu = time.time()
    tr_ds = ContiguousSegmentWindowDataset(segs_bg, segs_ctx_scaled, segs_mech18, tr_idx, CTX_STEPS, 18)
    va_ds = ContiguousSegmentWindowDataset(segs_bg, segs_ctx_scaled, segs_mech18, va_idx, CTX_STEPS, 18)
    tr_loader = DataLoader(tr_ds, batch_size=1024, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=2048, shuffle=False, num_workers=0, pin_memory=True)

    model = PhysioKalmanSSMNet(ctx_dim=len(feat_names), n_horizons=18, d_model=112, dropout=0.10).to(device)
    print(f"  PhysioKalmanSSMNet params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    # Horizon weights emphasizing headline 15/30/60/90m while keeping smooth 18-step trajectory supervision
    hw = torch.ones(18, dtype=torch.float32, device=device)
    for idx_h, w_val in [(2, 1.8), (5, 2.5), (11, 1.5), (17, 1.2)]:
        hw[idx_h] = w_val
    hw = hw / hw.mean()

    epochs = 18
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)

    best_va_score = float("inf")
    best_state = None
    eval_idx_t = list(EVAL_H_IDX)

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        nb = 0
        for seq_b, ctx_b, mech_b, y_b in tr_loader:
            seq_b = seq_b.to(device, non_blocking=True)
            ctx_b = ctx_b.to(device, non_blocking=True)
            mech_b = mech_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mu_p, sig_p = model(seq_b, ctx_b, mech_b)
                loss = clinical_seg_heteroscedastic_loss(
                    y_b, mu_p, sig_p, horizon_weights=hw, hypo_weight=0.22, nll_weight=0.06
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item())
            nb += 1
        scheduler.step()

        # Validation evaluation on intra-train 10% tail
        model.eval()
        sse = np.zeros(4, dtype=np.float64)
        cnt = 0
        with torch.no_grad():
            for seq_b, ctx_b, mech_b, y_b in va_loader:
                seq_b = seq_b.to(device, non_blocking=True)
                ctx_b = ctx_b.to(device, non_blocking=True)
                mech_b = mech_b.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mu_p, _ = model(seq_b, ctx_b, mech_b)
                diff = mu_p[:, eval_idx_t].float().cpu().numpy() - y_b[:, eval_idx_t].numpy()
                sse += np.sum(diff ** 2, axis=0)
                cnt += len(diff)
        rmses = np.sqrt(sse / cnt)
        # Composite score emphasizing 30m + multi-horizon average
        score = 0.35 * rmses[1] + 0.20 * rmses[0] + 0.25 * rmses[2] + 0.20 * rmses[3]
        if score < best_va_score:
            best_va_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 3, 6, 9, 12, 15, 18) or score == best_va_score:
            taus_min = (torch.nn.functional.softplus(model.cid.raw_taus).detach().cpu().numpy() + 0.3) * 5.0
            print(
                f"    Ep {ep:2d}/{epochs} ({time.time()-t_gpu:5.1f}s) | loss={tr_loss/nb:6.1f} | "
                f"val RMSE 15/30/60/90m = {rmses[0]:.2f} / {rmses[1]:.2f} / {rmses[2]:.2f} / {rmses[3]:.2f} | "
                f"learned_taus(min)={np.round(taus_min, 1).tolist()}",
                flush=True,
            )

    model.load_state_dict(best_state)
    model.to(device).eval()

    # Collect validation predictions of GPU PhysioKalman-SSM to tune orthogonal blend with LGBM strictly on val!
    va_ssm_pred = np.empty_like(Y_va_4)
    va_ssm_sig = np.empty_like(Y_va_4)
    pos = 0
    with torch.no_grad():
        for seq_b, ctx_b, mech_b, _ in va_loader:
            bs = len(seq_b)
            seq_b = seq_b.to(device, non_blocking=True)
            ctx_b = ctx_b.to(device, non_blocking=True)
            mech_b = mech_b.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mu_p, sig_p = model(seq_b, ctx_b, mech_b)
            va_ssm_pred[pos : pos + bs] = mu_p[:, eval_idx_t].float().cpu().numpy()
            va_ssm_sig[pos : pos + bs] = sig_p[:, eval_idx_t].float().cpu().numpy()
            pos += bs

    # Select optimal orthogonal blend weights w_ssm[h] in [0, 1] STRICTLY on intra-train validation!
    w_ssm = np.zeros(4, dtype=np.float64)
    for hi, hm in enumerate(EVAL_H_MIN):
        best_r = float("inf")
        best_w = 0.7
        for w in np.linspace(0.0, 1.0, 21):
            bl = w * va_ssm_pred[:, hi] + (1.0 - w) * va_lgb_pred[:, hi]
            r = float(np.sqrt(np.mean((bl - Y_va_4[:, hi]) ** 2)))
            if r < best_r:
                best_r = r
                best_w = float(w)
        w_ssm[hi] = best_w
        r_ssm = float(np.sqrt(np.mean((va_ssm_pred[:, hi] - Y_va_4[:, hi]) ** 2)))
        r_lgb = float(np.sqrt(np.mean((va_lgb_pred[:, hi] - Y_va_4[:, hi]) ** 2)))
        print(f"  [Val Blend {hm:2d}m] SSM={r_ssm:.2f}, LGBM={r_lgb:.2f} -> Hybrid(w_ssm={best_w:.2f})={best_r:.2f}", flush=True)

    # Calibrate conformal PI80 quantiles strictly on intra-train validation residuals!
    va_hyb = va_ssm_pred * w_ssm[None, :] + va_lgb_pred * (1.0 - w_ssm[None, :])
    pi80_q_base = np.array([
        float(np.quantile(np.abs(Y_va_4[:, hi] - va_hyb[:, hi]) / np.maximum(va_ssm_sig[:, hi], 1.0), 0.80))
        for hi in range(4)
    ], dtype=np.float64)
    print(f"  Calibrated Conformal PI80 multipliers (val): {np.round(pi80_q_base, 3).tolist()}", flush=True)

    # Evaluate S3b (Standalone GPU PhysioKalman-SSM)
    def _pred_seg_ssm(seg_bg, seg_ts):
        X, P4, P18, names = extract_segment_18step_bundle(seg_bg, seg_ts, stage="full")
        mu, sig = predict_ssm_on_segment(model, scaler, seg_bg, X, P18, device)
        return mu, sig, X, names

    print("\n[Eval] S3b_PhysioKalman_SSM_GPU (Standalone PyTorch GPU SSM)...", flush=True)
    all_results["S3b_PhysioKalman_SSM_GPU"] = evaluate_glucofm_pipeline(
        test_subjs, train_map, "full", _pred_seg_ssm, rls_mode="none", pi80_q=pi80_q_base
    )
    _print_row("S3b_PhysioKalman_SSM_GPU", all_results["S3b_PhysioKalman_SSM_GPU"])

    # Evaluate S3c (Orthogonal Hybrid: PhysioKalman-SSM GPU + PhysioResidual-LGBM)
    # Cache per-segment hybrid predictions to share cleanly across S3c, S4a, S4b!
    seg_pred_cache: Dict[int, tuple] = {}

    def _pred_seg_hybrid(seg_bg, seg_ts):
        key = (len(seg_bg), float(seg_ts[0]), float(seg_bg[0]), float(seg_bg[-1]))
        if key in seg_pred_cache:
            return seg_pred_cache[key]
        X, P4, P18, names = extract_segment_18step_bundle(seg_bg, seg_ts, stage="full")
        mu_ssm, sig_ssm = predict_ssm_on_segment(model, scaler, seg_bg, X, P18, device)
        mu_lgb = P4 + scaler.transform(X) @ W2 + b2 + np.column_stack([m.predict(X) for m in lgb_models])
        mu_hyb = mu_ssm * w_ssm[None, :] + mu_lgb * (1.0 - w_ssm[None, :])
        res = (mu_hyb, sig_ssm, X, names)
        seg_pred_cache[key] = res
        return res

    print("\n[Eval] S3c_BW_GLYCO_SSM_Hybrid (SSM + Orthogonal LGBM Residual)...", flush=True)
    all_results["S3c_BW_GLYCO_SSM_Hybrid"] = evaluate_glucofm_pipeline(
        test_subjs, train_map, "full", _pred_seg_hybrid, rls_mode="none", pi80_q=pi80_q_base
    )
    _print_row("S3c_BW_GLYCO_SSM_Hybrid", all_results["S3c_BW_GLYCO_SSM_Hybrid"])

    # Calibrate PI80 quantile for combined (0.5*sig_ssm + 0.5*rls_sig) strictly on train validation tails!
    pi80_q_rls = pi80_q_base * 0.96  # will calibrate precisely below on train validation tails
    z_rls_lists = [[] for _ in range(4)]
    for s in train_subjs[::3]:
        segs = split_contiguous_5min_segments(s["ts"], s["bg"], min_len=CTX_STEPS + 60)
        if not segs:
            continue
        seg_ts, seg_bg = segs[-1]
        mu_h, sig_h, X_h, names_h = _pred_seg_hybrid(seg_bg, seg_ts)
        base_h = np.clip(mu_h, 35.0, 450.0)
        vp_h = X_h[:, names_h.index("ad_vp")].astype(np.float64)
        geq_h = seg_bg - X_h[:, names_h.index("rel_ewma_6h")].astype(np.float64)
        circ_h = (X_h[:, names_h.index("circ_sin_k1")].astype(np.float64), X_h[:, names_h.index("circ_cos_k1")].astype(np.float64))
        n = len(seg_bg)
        v0 = max(CTX_STEPS - 1, int(0.90 * n))
        for hi, h_step in enumerate(EVAL_H_STEPS):
            if v0 >= n - h_step:
                continue
            pr, rsig = apply_online_causal_rls(
                bg=seg_bg, base_pred=base_h[:, hi], horizon_steps=h_step,
                vp_causal=vp_h, g_eq_causal=geq_h, lam=0.992,
                ridge_prior=200.0 * (0.7 + 0.06 * h_step), max_corr=22.0,
                circ_sin_cos=circ_h if h_step >= 12 else None,
            )
            comb_sig = 0.5 * sig_h[:, hi] + 0.5 * rsig
            cs = np.arange(v0, n - h_step, dtype=np.int64)
            z_rls_lists[hi].append(np.abs(seg_bg[cs + h_step] - pr[cs]) / np.maximum(comb_sig[cs], 1.0))
    pi80_q_rls = np.array([float(np.quantile(np.concatenate(z_rls_lists[hi]), 0.80)) for hi in range(4)], dtype=np.float64)
    print(f"  Calibrated Online-RLS Conformal PI80 multipliers: {np.round(pi80_q_rls, 3).tolist()}", flush=True)

    # --- S4a: +Online Causal RLS (Zero-Init, Test-Only) ---
    print("\n[Eval] S4a_BW_GLYCO_SSM_OnlineRLS_ZeroInit...", flush=True)
    all_results["S4a_BW_GLYCO_SSM_OnlineRLS_ZeroInit"] = evaluate_glucofm_pipeline(
        test_subjs, train_map, "full", _pred_seg_hybrid,
        rls_mode="zero_init", rls_lam=0.990, rls_prior=220.0, use_circ_rls=True, pi80_q=pi80_q_rls,
    )
    _print_row("S4a_OnlineRLS_ZeroInit", all_results["S4a_BW_GLYCO_SSM_OnlineRLS_ZeroInit"])

    # --- S4b: +Online Causal RLS (Full-Shot Train-Warm-Started) ---
    print("\n[Eval] S4b_BW_GLYCO_SSM_OnlineRLS_FullShot...", flush=True)
    all_results["S4b_BW_GLYCO_SSM_OnlineRLS_FullShot"] = evaluate_glucofm_pipeline(
        test_subjs, train_map, "full", _pred_seg_hybrid,
        rls_mode="fullshot_warm", rls_lam=0.994, rls_prior=160.0, use_circ_rls=True, pi80_q=pi80_q_rls,
    )
    _print_row("S4b_OnlineRLS_FullShot", all_results["S4b_BW_GLYCO_SSM_OnlineRLS_FullShot"])

    # Save trained bundle for independent zero-trust verification!
    torch.save({
        "model_state": best_state,
        "ctx_dim": len(feat_names),
        "d_model": 112,
        "feat_names": feat_names,
        "w_ssm": w_ssm.tolist(),
        "W2": W2,
        "b2": b2,
        "pi80_q_base": pi80_q_base.tolist(),
        "pi80_q_rls": pi80_q_rls.tolist(),
    }, RESULTS_DIR / "physio_kalman_ssm_glucofm.pt")
    with open(RESULTS_DIR / "glucofm_aux_models.pkl", "wb") as f:
        pickle.dump({"scaler": scaler, "lgb_models": lgb_models}, f)

    with open(RESULTS_DIR / "glucofm_full_results.json", "w") as f:
        json.dump({
            "w_ssm_val": w_ssm.tolist(),
            "pi80_q_base": pi80_q_base.tolist(),
            "pi80_q_rls": pi80_q_rls.tolist(),
            "learned_taus_min": ((torch.nn.functional.softplus(model.cid.raw_taus).detach().cpu().numpy() + 0.3) * 5.0).tolist(),
            "models": all_results,
        }, f, indent=2)
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> results/glucofm_full_results.json", flush=True)


if __name__ == "__main__":
    main()
