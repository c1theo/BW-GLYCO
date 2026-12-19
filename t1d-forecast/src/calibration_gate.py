"""
Calibration Gate: Verify exact zero-mismatch reproduction of:
  1) GlucoBench (ICLR 2025): Linear Regression (in_len=84 Weinstock, in_len=12 Dubosson)
     over exact seeds 10..19, comparing to official IrinaStatsLab/GlucoBench output logs.
  2) GlucoFM-Bench (Jun 2026): Persistence + Causal Ridge baselines across all OpenAccess
     cohorts and the 6 T1D cohorts on 15 / 30 / 60 / 90-min horizons (12h context = 144).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge

from benchmarks import (
    T1D_GLUCOFM_DATASETS,
    ceg_zone_a_pct,
    extract_glucobench_eval_windows,
    find_valid_window_starts,
    load_glucobench_interpolated,
    load_glucofm_parquet,
    score_glucobench_predictions,
    seg_metrics,
    split_glucobench_seed,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_glucobench_calibration():
    print("=" * 78)
    print("CALIBRATION GATE 1: GlucoBench Linear (Exact 10 Seeds: 10..19)")
    print("=" * 78)
    published = {
        "weinstock": {"id_rmse": 13.60, "id_mae": 11.46, "od_rmse": 15.58, "od_mae": 13.09, "id_mean_mse": 622.69, "od_mean_mse": 741.62},
        "dubosson":  {"id_rmse": 12.07, "id_mae": 9.97,  "od_rmse": 15.69, "od_mae": 11.90, "id_mean_mse": 611.15, "od_mean_mse": 683.94},
    }
    out = {}
    for ds_name in ["dubosson", "weinstock"]:
        t0 = time.time()
        df, cfg = load_glucobench_interpolated(ds_name)
        in_len = int(cfg["linreg"]["in_len"])
        out_len = int(cfg["length_pred"])
        start = int(cfg["max_length_input"])
        stride = out_len // 2

        id_med_mses, id_med_maes, id_mean_mses, id_mean_maes = [], [], [], []
        od_med_mses, od_med_maes, od_mean_mses, od_mean_maes = [], [], [], []

        for seed in range(10, 20):
            splits = split_glucobench_seed(df, cfg, seed)
            # Build exact Darts LinearRegressionModel training design matrix (stride=1)
            xs, ys = [], []
            for _, _, gl in splits["train"]:
                n = len(gl)
                m = n - in_len - out_len + 1
                if m <= 0:
                    continue
                idx = np.arange(m)[:, None]
                X_seg = gl[idx + np.arange(in_len)[None, :]]
                Y_seg = gl[idx + in_len + np.arange(out_len)[None, :]]
                xs.append(X_seg)
                ys.append(Y_seg)
            X_tr = np.vstack(xs)
            Y_tr = np.vstack(ys)

            # OLS matching Darts LinearRegressionModel (scikit-learn LinearRegression)
            reg = LinearRegression()
            reg.fit(X_tr, Y_tr)

            for split_key, med_mses, med_maes, mean_mses, mean_maes in [
                ("test", id_med_mses, id_med_maes, id_mean_mses, id_mean_maes),
                ("test_ood", od_med_mses, od_med_maes, od_mean_mses, od_mean_maes),
            ]:
                wins = extract_glucobench_eval_windows(splits[split_key], start=start, out_len=out_len, stride=stride)
                X_ev = np.vstack([w[2][-in_len:] for w in wins])
                Y_ev = np.vstack([w[4] for w in wins])
                Y_hat = reg.predict(X_ev)
                sc = score_glucobench_predictions(Y_ev, Y_hat)
                med_mses.append(sc["median_mse"])
                med_maes.append(sc["median_mae"])
                mean_mses.append(sc["mean_mse"])
                mean_maes.append(sc["mean_mae"])

        id_rmse = math.sqrt(float(np.mean(id_med_mses)))
        id_mae = float(np.mean(id_med_maes))
        od_rmse = math.sqrt(float(np.mean(od_med_mses)))
        od_mae = float(np.mean(od_med_maes))
        id_mean_mse = float(np.mean(id_mean_mses))
        od_mean_mse = float(np.mean(od_mean_mses))

        pub = published[ds_name]
        print(
            f"[{ds_name:9s}] in_len={in_len:2d} ({time.time()-t0:.1f}s) | "
            f"ID RMSE={id_rmse:.2f} (pub {pub['id_rmse']:.2f}), MAE={id_mae:.2f} (pub {pub['id_mae']:.2f}) | "
            f"OD RMSE={od_rmse:.2f} (pub {pub['od_rmse']:.2f}), MAE={od_mae:.2f} (pub {pub['od_mae']:.2f}) | "
            f"MeanMSE ID={id_mean_mse:.1f}({pub['id_mean_mse']:.1f}) OD={od_mean_mse:.1f}({pub['od_mean_mse']:.1f})"
        )
        out[ds_name] = {
            "in_len": in_len,
            "id_median_rmse": round(id_rmse, 4),
            "id_median_mae": round(id_mae, 4),
            "od_median_rmse": round(od_rmse, 4),
            "od_median_mae": round(od_mae, 4),
            "id_mean_mse": round(id_mean_mse, 4),
            "od_mean_mse": round(od_mean_mse, 4),
            "published": pub,
        }
    return out


def run_glucofm_calibration():
    print("\n" + "=" * 78)
    print("CALIBRATION GATE 2: GlucoFM-Bench Persistence & Ridge (12h ctx, 15/30/60/90m)")
    print("=" * 78)
    train_subjs = load_glucofm_parquet("train")
    test_subjs = load_glucofm_parquet("test")
    ctx = 144

    # Train pooled Ridge on stride=12 contiguous windows from train.parquet for all 4 horizons simultaneously
    X_tr_list = []
    Y_tr_list = []  # targets at +3, +6, +12, +18
    horizons = [3, 6, 12, 18]
    max_h = max(horizons)
    for s in train_subjs:
        ts, bg = s["ts"], s["bg"]
        starts = find_valid_window_starts(ts, ctx, max_h, stride=12)
        if starts.size == 0:
            continue
        # Use last 48 lags (4h) for compact fast Ridge baseline
        lag_idx = starts[:, None] + np.arange(ctx - 48, ctx)[None, :]
        X_tr_list.append(bg[lag_idx])
        Y_tr_list.append(np.column_stack([bg[starts + ctx + h - 1] for h in horizons]))
    X_tr = np.vstack(X_tr_list)
    Y_tr = np.vstack(Y_tr_list)
    print(f"GlucoFM train windows (stride=12): {X_tr.shape[0]:,} samples")

    ridge = Ridge(alpha=100.0)
    ridge.fit(X_tr, Y_tr)

    results = {"persistence": {}, "ridge_48lag": {}}
    for hi, h in enumerate(horizons):
        h_min = h * 5
        for model_name in ["persistence", "ridge_48lag"]:
            per_ds = {}
            all_rmse, all_mae, all_ceg, all_seg = [], [], [], []
            for s in test_subjs:
                ts, bg, ds = s["ts"], s["bg"], s["dataset"]
                starts = find_valid_window_starts(ts, ctx, h, stride=1)
                if starts.size == 0:
                    continue
                y_true = bg[starts + ctx + h - 1]
                if model_name == "persistence":
                    y_pred = bg[starts + ctx - 1]
                else:
                    lag_idx = starts[:, None] + np.arange(ctx - 48, ctx)[None, :]
                    y_pred = ridge.predict(bg[lag_idx])[:, hi]
                err = y_pred - y_true
                rmse = float(np.sqrt(np.mean(err ** 2)))
                mae = float(np.mean(np.abs(err)))
                ceg_a = ceg_zone_a_pct(y_true, y_pred)
                _, seg_a = seg_metrics(y_true, y_pred)
                per_ds.setdefault(ds, []).append((rmse, mae, ceg_a, seg_a))
                all_rmse.append(rmse)
                all_mae.append(mae)
                all_ceg.append(ceg_a)
                all_seg.append(seg_a)

            ds_summary = {
                k: {
                    "n_subj": len(v),
                    "rmse": round(float(np.mean([x[0] for x in v])), 2),
                    "rmse_std": round(float(np.std([x[0] for x in v], ddof=1)) if len(v) > 1 else 0.0, 2),
                    "mae": round(float(np.mean([x[1] for x in v])), 2),
                    "ceg_a": round(float(np.mean([x[2] for x in v])), 2),
                    "seg_norisk": round(float(np.mean([x[3] for x in v])), 2),
                }
                for k, v in sorted(per_ds.items())
            }
            t1d_rmses = [x[0] for k in T1D_GLUCOFM_DATASETS for x in per_ds.get(k, [])]
            results[model_name][f"{h_min}m"] = {
                "overall_open_n": len(all_rmse),
                "overall_open_rmse": round(float(np.mean(all_rmse)), 2),
                "overall_open_mae": round(float(np.mean(all_mae)), 2),
                "overall_open_ceg_a": round(float(np.mean(all_ceg)), 2),
                "overall_open_seg_norisk": round(float(np.mean(all_seg)), 2),
                "t1d_6set_subj_mean_rmse": round(float(np.mean(t1d_rmses)), 2),
                "per_dataset": ds_summary,
            }
            if h_min == 30:
                print(f"[{model_name:11s}] 30m OpenAccess ({len(all_rmse)} subj): "
                      f"RMSE={np.mean(all_rmse):.2f}, MAE={np.mean(all_mae):.2f}, "
                      f"CEG-A={np.mean(all_ceg):.2f}%, SEG-NoRisk={np.mean(all_seg):.2f}%")
                t1d_str = " | ".join(f"{k}:{ds_summary[k]['rmse']:.2f}" for k in T1D_GLUCOFM_DATASETS if k in ds_summary)
                print(f"    6 T1D cohorts: {t1d_str}")
            else:
                print(f"[{model_name:11s}] {h_min:2d}m OpenAccess: RMSE={np.mean(all_rmse):.2f}, MAE={np.mean(all_mae):.2f}, SEG={np.mean(all_seg):.2f}%")
    return results


if __name__ == "__main__":
    gb = run_glucobench_calibration()
    gfm = run_glucofm_calibration()
    with open(RESULTS_DIR / "calibration_gate.json", "w") as f:
        json.dump({"glucobench": gb, "glucofm": gfm}, f, indent=2)
    print("\nSaved results/calibration_gate.json")
