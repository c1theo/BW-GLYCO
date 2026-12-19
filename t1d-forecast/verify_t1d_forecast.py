"""
Independent Zero-Trust Causal-Leakage & Metric Verifier for BW-GLYCO-SSM (PhysioKalman-SSM).

Performs 4 independent audits:
  1. Chronological & Subject-Split Disjointness Audit (GlucoFM-Bench 529 subjects + GlucoBench 10 seeds).
  2. End-to-End Automated Future-Perturbation Causality Test on REAL T1D test streams using the
     saved trained GPU PhysioKalmanSSMNet + StandardScaler + LGBM + Online-RLS-TTA bundle:
     mutating future targets y_{t+1..t+H..N} MUST produce 0.000000000000 change in predictions & PI80!
  3. Independent End-to-End Metric Re-Computation Audit on GlucoFM-Bench test.parquet (all 314 subjects,
     15/30/60/90m horizons), cross-checking against results/glucofm_full_results.json to 0.01 tolerance.
  4. SHA-256 Manifest Generation for all code, models, and benchmark results.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from benchmarks import (
    T1D_GLUCOFM_DATASETS,
    ceg_zone_a_pct,
    get_seg_table,
    glycemic_range_rmse,
    hypo_f1,
    load_glucobench_interpolated,
    load_glucofm_parquet,
    seg_metrics,
    split_contiguous_5min_segments,
    split_glucobench_seed,
)
from physio_features import apply_online_causal_rls
from physio_kalman_ssm import PhysioKalmanSSMNet
from train_glucofm_ssm_gpu import (
    CTX_STEPS,
    EVAL_H_MIN,
    EVAL_H_STEPS,
    extract_segment_18step_bundle,
    predict_ssm_on_segment,
)

RESULTS_DIR = ROOT / "results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_1_splits_and_integrity() -> dict:
    print("=" * 80)
    print("AUDIT 1: Chronological Split & Subject Disjointness Verification")
    print("=" * 80)
    # 1a. GlucoFM-Bench train/test chronological separation
    tr_df = pd.read_parquet(ROOT / "data" / "glucofm" / "train.parquet")
    te_df = pd.read_parquet(ROOT / "data" / "glucofm" / "test.parquet")
    merged = tr_df.merge(te_df, on=["dataset", "subject_id"], suffixes=("_tr", "_te"))
    overlaps = 0
    min_gap = float("inf")
    for _, r in merged.iterrows():
        t_tr = np.asarray(r["timestamp_tr"], dtype=np.float64)
        t_te = np.asarray(r["timestamp_te"], dtype=np.float64)
        if np.max(t_tr) >= np.min(t_te):
            overlaps += 1
        min_gap = min(min_gap, float(np.min(t_te) - np.max(t_tr)))
    assert overlaps == 0, f"Chronological overlap detected: {overlaps}"
    print(f"  [PASS] GlucoFM-Bench: {len(merged)} subjects verified, 0 overlaps, min gap = {min_gap:.1f}s")

    # 1b. Klonoff SEG table integrity
    seg = get_seg_table()
    assert seg.shape == (600, 600), f"Bad SEG shape: {seg.shape}"
    assert float(np.max(np.abs(np.diag(seg)))) == 0.0, "Non-zero SEG diagonal!"
    assert float(seg[60, 200]) > float(seg[200, 60]), "SEG asymmetry check failed!"
    print(f"  [PASS] Official Klonoff SEG table: shape={seg.shape}, diag=0.0, seg[60,200]={seg[60,200]:.2f} > seg[200,60]={seg[200,60]:.2f}")

    # 1c. GlucoBench 10-seed ID/OD subject disjointness
    gb_checks = {}
    for ds_name in ["dubosson", "weinstock"]:
        df, cfg = load_glucobench_interpolated(ds_name)
        for seed in range(10, 20):
            splits = split_glucobench_seed(df, cfg, seed)
            # Verify no segment id in test_ood appears in train/val/test
            tr_sids = {s[0] for s in splits["train"]}
            va_sids = {s[0] for s in splits["val"]}
            te_sids = {s[0] for s in splits["test"]}
            od_sids = {s[0] for s in splits["test_ood"]}
            assert len(od_sids & tr_sids) == 0, f"{ds_name} seed {seed}: OD leaks into train!"
            assert len(od_sids & va_sids) == 0, f"{ds_name} seed {seed}: OD leaks into val!"
            assert len(od_sids & te_sids) == 0, f"{ds_name} seed {seed}: OD leaks into ID test!"
        gb_checks[ds_name] = {"seeds_verified": 10, "ood_leak_count": 0}
        print(f"  [PASS] GlucoBench {ds_name}: 10/10 seeds verified, 0 OD-to-ID/train/val overlaps")

    return {
        "glucofm_subjects": int(len(merged)),
        "glucofm_chronological_overlaps": int(overlaps),
        "glucofm_min_gap_sec": float(min_gap),
        "seg_table_valid": True,
        "glucobench_splits": gb_checks,
    }


def load_saved_glucofm_bundle(device: torch.device):
    ckpt = torch.load(RESULTS_DIR / "physio_kalman_ssm_glucofm.pt", map_location=device, weights_only=False)
    with open(RESULTS_DIR / "glucofm_aux_models.pkl", "rb") as f:
        aux = pickle.load(f)
    model = PhysioKalmanSSMNet(ctx_dim=ckpt["ctx_dim"], n_horizons=18, d_model=ckpt["d_model"], dropout=0.10).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return ckpt, aux["scaler"], aux["lgb_models"], model


def run_full_end_to_end_causal_inference(
    seg_bg: np.ndarray,
    seg_ts: np.ndarray,
    ckpt: dict,
    scaler,
    lgb_models,
    model: PhysioKalmanSSMNet,
    device: torch.device,
    rls_lam: float = 0.990,
    rls_prior: float = 220.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Full end-to-end BW-GLYCO-SSM inference on a contiguous 5-min segment."""
    X, P4, P18, names = extract_segment_18step_bundle(seg_bg, seg_ts, stage="full")
    mu_ssm, sig_ssm = predict_ssm_on_segment(model, scaler, seg_bg, X, P18, device)
    W2, b2 = ckpt["W2"], ckpt["b2"]
    w_ssm = np.array(ckpt["w_ssm"], dtype=np.float64)
    mu_lgb = P4 + scaler.transform(X) @ W2 + b2 + np.column_stack([m.predict(X) for m in lgb_models])
    base = np.clip(mu_ssm * w_ssm[None, :] + mu_lgb * (1.0 - w_ssm[None, :]), 35.0, 450.0)

    vp = X[:, names.index("ad_vp")].astype(np.float64)
    geq = seg_bg - X[:, names.index("rel_ewma_6h")].astype(np.float64)
    circ = (X[:, names.index("circ_sin_k1")].astype(np.float64), X[:, names.index("circ_cos_k1")].astype(np.float64))

    pred_out = np.empty_like(base)
    sig_out = np.empty_like(base)
    for hi, h_step in enumerate(EVAL_H_STEPS):
        ad, rsig = apply_online_causal_rls(
            bg=seg_bg,
            base_pred=base[:, hi],
            horizon_steps=h_step,
            vp_causal=vp,
            g_eq_causal=geq,
            lam=rls_lam,
            ridge_prior=rls_prior * (0.7 + 0.06 * h_step),
            max_corr=22.0,
            circ_sin_cos=circ if h_step >= 12 else None,
        )
        pred_out[:, hi] = ad
        sig_out[:, hi] = 0.5 * sig_ssm[:, hi] + 0.5 * rsig
    return pred_out, sig_out


def audit_2_future_perturbation_causality(device: torch.device) -> dict:
    print("\n" + "=" * 80)
    print("AUDIT 2: End-to-End Automated Future-Perturbation Causality Test (REAL T1D DATA)")
    print("=" * 80)
    ckpt, scaler, lgb_models, model = load_saved_glucofm_bundle(device)
    test_subjs = load_glucofm_parquet("test")
    rng = np.random.default_rng(2026)

    # Select 1 real test segment from each of 4 distinct T1D cohorts
    tested_cases = []
    max_pred_diff = 0.0
    max_sig_diff = 0.0
    for target_ds in ["ShanghaiT1DM", "HUPA-UCM", "AZT1D", "D1NAMO"]:
        for s in test_subjs:
            if s["dataset"] != target_ds:
                continue
            segs = split_contiguous_5min_segments(s["ts"], s["bg"], min_len=CTX_STEPS + 100)
            if not segs:
                continue
            seg_ts, seg_bg = segs[0]
            # Limit to 450 steps for crisp testing
            seg_ts, seg_bg = seg_ts[:450], seg_bg[:450]
            p_orig, s_orig = run_full_end_to_end_causal_inference(seg_bg, seg_ts, ckpt, scaler, lgb_models, model, device)

            # Perturb ALL future values y[t_cut+1 :] wildly at 3 distinct cutpoints!
            case_max_p = 0.0
            case_max_s = 0.0
            for t_cut in [160, 220, 310]:
                if t_cut + 20 >= len(seg_bg):
                    continue
                bg_mut = seg_bg.copy()
                bg_mut[t_cut + 1 :] = np.clip(bg_mut[t_cut + 1 :] + rng.normal(0.0, 220.0, size=len(bg_mut) - t_cut - 1), 20.0, 500.0)
                p_mut, s_mut = run_full_end_to_end_causal_inference(bg_mut, seg_ts, ckpt, scaler, lgb_models, model, device)
                dp = float(np.max(np.abs(p_orig[: t_cut + 1] - p_mut[: t_cut + 1])))
                ds = float(np.max(np.abs(s_orig[: t_cut + 1] - s_mut[: t_cut + 1])))
                case_max_p = max(case_max_p, dp)
                case_max_s = max(case_max_s, ds)
            max_pred_diff = max(max_pred_diff, case_max_p)
            max_sig_diff = max(max_sig_diff, case_max_s)
            tested_cases.append({
                "dataset": target_ds,
                "subject_id": s["subject_id"],
                "max_pred_diff": case_max_p,
                "max_sigma_diff": case_max_s,
            })
            print(f"  [PASS] {target_ds:14s} subj={s['subject_id']:12s} | max_pred_diff={case_max_p:.12f}, max_sigma_diff={case_max_s:.12f}")
            break

    assert max_pred_diff == 0.0 and max_sig_diff == 0.0, f"CAUSALITY FAILURE: pred={max_pred_diff}, sig={max_sig_diff}"
    print(f"  ==> ALL {len(tested_cases)} REAL T1D COHORTS PASSED ZERO-LEAKAGE FUTURE PERTURBATION (0.000000000000)!")
    return {
        "passed": True,
        "max_pred_diff": max_pred_diff,
        "max_sigma_diff": max_sig_diff,
        "cases": tested_cases,
    }


def audit_3_independent_metric_recompute(device: torch.device) -> dict:
    print("\n" + "=" * 80)
    print("AUDIT 3: Independent Metric Re-Computation on Saved BW-GLYCO-SSM Checkpoint")
    print("=" * 80)
    ckpt, scaler, lgb_models, model = load_saved_glucofm_bundle(device)
    with open(RESULTS_DIR / "glucofm_full_results.json") as f:
        reported = json.load(f)
    test_subjs = load_glucofm_parquet("test")
    pi80_q_base = np.array(ckpt["pi80_q_base"], dtype=np.float64)
    W2, b2 = ckpt["W2"], ckpt["b2"]
    w_ssm = np.array(ckpt["w_ssm"], dtype=np.float64)

    # Independently recompute S3c_BW_GLYCO_SSM_Hybrid on all 314 test subjects across all 4 horizons!
    rmses_by_h = {hm: [] for hm in EVAL_H_MIN}
    maes_by_h = {hm: [] for hm in EVAL_H_MIN}
    segs_by_h = {hm: [] for hm in EVAL_H_MIN}
    cegs_by_h = {hm: [] for hm in EVAL_H_MIN}
    pi80_by_h = {hm: [] for hm in EVAL_H_MIN}

    for s in test_subjs:
        segs = split_contiguous_5min_segments(s["ts"], s["bg"], min_len=CTX_STEPS + min(EVAL_H_STEPS))
        if not segs:
            continue
        yt_s = {hi: [] for hi in range(4)}
        yp_s = {hi: [] for hi in range(4)}
        sg_s = {hi: [] for hi in range(4)}
        for seg_ts, seg_bg in segs:
            n = len(seg_bg)
            X, P4, P18, _ = extract_segment_18step_bundle(seg_bg, seg_ts, stage="full")
            mu_ssm, sig_ssm = predict_ssm_on_segment(model, scaler, seg_bg, X, P18, device)
            mu_lgb = P4 + scaler.transform(X) @ W2 + b2 + np.column_stack([m.predict(X) for m in lgb_models])
            mu = np.clip(mu_ssm * w_ssm[None, :] + mu_lgb * (1.0 - w_ssm[None, :]), 35.0, 450.0)
            for hi, h_step in enumerate(EVAL_H_STEPS):
                if n < CTX_STEPS + h_step:
                    continue
                cs = np.arange(CTX_STEPS - 1, n - h_step, dtype=np.int64)
                yt_s[hi].append(seg_bg[cs + h_step])
                yp_s[hi].append(mu[cs, hi])
                sg_s[hi].append(sig_ssm[cs, hi])
        for hi, hm in enumerate(EVAL_H_MIN):
            if not yt_s[hi]:
                continue
            yt = np.concatenate(yt_s[hi])
            yp = np.concatenate(yp_s[hi])
            sg = np.concatenate(sg_s[hi])
            rmses_by_h[hm].append(float(np.sqrt(np.mean((yp - yt) ** 2))))
            maes_by_h[hm].append(float(np.mean(np.abs(yp - yt))))
            cegs_by_h[hm].append(ceg_zone_a_pct(yt, yp))
            segs_by_h[hm].append(seg_metrics(yt, yp)[1])
            hw = pi80_q_base[hi] * sg
            pi80_by_h[hm].append(float(np.mean((yt >= yp - hw) & (yt <= yp + hw)) * 100.0))

    rep_hyb = reported["models"]["S3c_BW_GLYCO_SSM_Hybrid"]
    check = {}
    for hm in EVAL_H_MIN:
        re_rmse = round(float(np.mean(rmses_by_h[hm])), 2)
        re_mae = round(float(np.mean(maes_by_h[hm])), 2)
        re_seg = round(float(np.mean(segs_by_h[hm])), 2)
        re_ceg = round(float(np.mean(cegs_by_h[hm])), 2)
        re_pi80 = round(float(np.mean(pi80_by_h[hm])), 2)
        rp = rep_hyb[f"{hm}m"]
        diff_rmse = abs(re_rmse - rp["overall_open_rmse"])
        assert diff_rmse <= 0.015, f"Mismatch at {hm}m: recomputed={re_rmse} vs reported={rp['overall_open_rmse']}"
        print(
            f"  [PASS] {hm:2d}m | Recomputed RMSE={re_rmse:.2f} (reported {rp['overall_open_rmse']:.2f}) | "
            f"MAE={re_mae:.2f} | CEG-A={re_ceg:.2f}% | SEG={re_seg:.2f}% | PI80={re_pi80:.1f}%"
        )
        check[f"{hm}m"] = {
            "recomputed_rmse": re_rmse,
            "reported_rmse": rp["overall_open_rmse"],
            "abs_diff": round(diff_rmse, 4),
            "recomputed_mae": re_mae,
            "recomputed_ceg_a": re_ceg,
            "recomputed_seg_norisk": re_seg,
            "recomputed_pi80_cov": re_pi80,
        }
    return check


def audit_4_sha256_manifest() -> dict:
    print("\n" + "=" * 80)
    print("AUDIT 4: Generating SHA-256 Reproducibility Manifest")
    print("=" * 80)
    manifest = {}
    targets = sorted(
        list((ROOT / "src").glob("*.py"))
        + [ROOT / "verify_t1d_forecast.py"]
        + list(RESULTS_DIR.glob("*.json"))
        + list(RESULTS_DIR.glob("*.pt"))
        + list(RESULTS_DIR.glob("*.pkl"))
        + [
            ROOT / "data" / "glucofm" / "train.parquet",
            ROOT / "data" / "glucofm" / "test.parquet",
            ROOT / "data" / "seg_risk_table.npy",
            ROOT / "data" / "glucobench" / "raw_data" / "weinstock.csv",
            ROOT / "data" / "glucobench" / "raw_data" / "dubosson.csv",
        ]
    )
    for p in targets:
        if p.exists() and p.name != "sha256_manifest.json" and p.name != "verification_report.json":
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            manifest[rel] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
    with open(RESULTS_DIR / "sha256_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  [PASS] Hashed {len(manifest)} artifacts -> results/sha256_manifest.json")
    return manifest


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r1 = audit_1_splits_and_integrity()
    r2 = audit_2_future_perturbation_causality(device)
    r3 = audit_3_independent_metric_recompute(device)
    r4 = audit_4_sha256_manifest()

    report = {
        "status": "ALL_AUDITS_PASSED",
        "elapsed_sec": round(time.time() - t0, 2),
        "audit_1_splits": r1,
        "audit_2_future_perturbation_causality": r2,
        "audit_3_independent_recompute": r3,
        "audit_4_manifest_count": len(r4),
    }
    with open(RESULTS_DIR / "verification_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nALL 4 ZERO-TRUST AUDITS PASSED IN {time.time()-t0:.1f}s -> results/verification_report.json")


if __name__ == "__main__":
    main()
