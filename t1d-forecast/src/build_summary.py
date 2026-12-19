"""Assemble unified results/summary.json and print exact verified tables for reporting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RDIR = ROOT / "results"

cal = json.loads((RDIR / "calibration_gate.json").read_text())
gfm = json.loads((RDIR / "glucofm_full_results.json").read_text())
gb = json.loads((RDIR / "glucobench_full_results.json").read_text())
ver = json.loads((RDIR / "verification_report.json").read_text())

summary = {
    "model_name": "BW-GLYCO-SSM (PhysioKalman-SSM)",
    "date": "2026-12-17",
    "verification": ver,
    "calibration_gate": cal,
    "glucofm_bench": gfm,
    "glucobench": gb,
}
(RDIR / "summary.json").write_text(json.dumps(summary, indent=2))

print("=== GlucoFM-Bench 30m Ablation Summary ===")
for m in [
    "S0_Base_Ridge",
    "S1_CID_Ridge",
    "S2_MechCircImp",
    "S3a_PhysioResidual_LGBM",
    "S3b_PhysioKalman_SSM_GPU",
    "S3c_BW_GLYCO_SSM_Hybrid",
    "S4a_BW_GLYCO_SSM_OnlineRLS_ZeroInit",
    "S4b_BW_GLYCO_SSM_OnlineRLS_FullShot",
]:
    d30 = gfm["models"][m]["30m"]
    gr = d30["glycemic_range_rmse"]
    print(
        f"{m:36s} | Open={d30['overall_open_rmse']:.2f} ({d30['overall_open_rmse_std']:.2f}) "
        f"MAE={d30['overall_open_mae']:.2f} CEG-A={d30['overall_open_ceg_a']:.2f}% "
        f"SEG={d30['overall_open_seg_norisk']:.2f}% HypoF1={d30['hypo_lt70_f1']:.3f} "
        f"PI80={d30['overall_open_pi80_cov']:.1f}% | "
        f"Hypo={gr['hypo_lt70']:.2f} Targ={gr['target_70_180']:.2f} Hyper={gr['hyper_gt180']:.2f}"
    )

print("\n=== Per-Dataset 30m Details (ALL 10 VALID OPENACCESS COHORTS) ===")
ds_list = sorted(gfm["models"]["S4b_BW_GLYCO_SSM_OnlineRLS_FullShot"]["30m"]["per_dataset"].keys())
for ds in ds_list:
    s3b = gfm["models"]["S3b_PhysioKalman_SSM_GPU"]["30m"]["per_dataset"][ds]
    s3c = gfm["models"]["S3c_BW_GLYCO_SSM_Hybrid"]["30m"]["per_dataset"][ds]
    s4b = gfm["models"]["S4b_BW_GLYCO_SSM_OnlineRLS_FullShot"]["30m"]["per_dataset"][ds]
    print(
        f"{ds:16s} (n={s4b['n_subj']:3d}, win={s4b['n_windows']:6d}) | "
        f"SSM={s3b['rmse']:5.2f} ({s3b['rmse_std']:4.2f}) | "
        f"Hyb={s3c['rmse']:5.2f} ({s3c['rmse_std']:4.2f}) | "
        f"RLS={s4b['rmse']:5.2f} ({s4b['rmse_std']:4.2f}) "
        f"MAE={s4b['mae']:5.2f} CEG-A={s4b['ceg_a']:5.2f}% SEG={s4b['seg_norisk']:5.2f}%"
    )

print("\n=== Multi-Horizon 15/30/60/90m Details ===")
for hm in ["15m", "30m", "60m", "90m"]:
    p = cal["glucofm"]["persistence"][hm]
    s3b = gfm["models"]["S3b_PhysioKalman_SSM_GPU"][hm]
    s3c = gfm["models"]["S3c_BW_GLYCO_SSM_Hybrid"][hm]
    s4b = gfm["models"]["S4b_BW_GLYCO_SSM_OnlineRLS_FullShot"][hm]
    print(
        f"{hm:4s} (n={s4b['overall_open_n_subj']}, win={s4b['overall_open_n_win']:,}) | "
        f"Pers={p['overall_open_rmse']:5.2f}/{p['overall_open_mae']:5.2f} | "
        f"SSM={s3b['overall_open_rmse']:5.2f}/{s3b['overall_open_mae']:5.2f} CEG={s3b['overall_open_ceg_a']:5.2f}% SEG={s3b['overall_open_seg_norisk']:5.2f}% HypoF1={s3b['hypo_lt70_f1']:.3f} PI80={s3b['overall_open_pi80_cov']:4.1f}% | "
        f"Hyb={s3c['overall_open_rmse']:5.2f}/{s3c['overall_open_mae']:5.2f} CEG={s3c['overall_open_ceg_a']:5.2f}% SEG={s3c['overall_open_seg_norisk']:5.2f}% PI80={s3c['overall_open_pi80_cov']:4.1f}% | "
        f"RLS={s4b['overall_open_rmse']:5.2f}/{s4b['overall_open_mae']:5.2f} CEG={s4b['overall_open_ceg_a']:5.2f}% SEG={s4b['overall_open_seg_norisk']:5.2f}% HypoF1={s4b['hypo_lt70_f1']:.3f}"
    )
print("\nLearned DiffCID taus (min):", [round(x, 2) for x in gfm["learned_taus_min"]])
print("Validation-selected w_ssm (15/30/60/90m):", gfm["w_ssm_val"])
print("\n=== GlucoBench Full Details ===")
for ds in ["weinstock", "dubosson"]:
    print(f"-- {ds.upper()} --")
    for m, v in gb[ds].items():
        print(
            f"  {m:26s} | ID={v['id_median_rmse']:.2f}/{v['id_median_mae']:.2f} (Mean={v['id_mean_rmse']:.2f}/{v['id_mean_mae']:.2f}, CEG60={v['id_ceg_a_60m']:.2f}%, SEG60={v['id_seg_norisk_60m']:.2f}%) | "
            f"OD={v['od_median_rmse']:.2f}/{v['od_median_mae']:.2f} (Mean={v['od_mean_rmse']:.2f}/{v['od_mean_mae']:.2f}, CEG60={v['od_ceg_a_60m']:.2f}%, SEG60={v['od_seg_norisk_60m']:.2f}%)"
        )

# Refresh SHA-256 manifest including summary.json, verification_report.json, and final report
targets = sorted(
    list((ROOT / "src").glob("*.py"))
    + [ROOT / "verify_t1d_forecast.py", ROOT / "T1D_FORECAST_BENCHMARK_REPORT.md"]
    + list(RDIR.glob("*.json"))
    + list(RDIR.glob("*.pt"))
    + list(RDIR.glob("*.pkl"))
    + [
        ROOT / "data" / "glucofm" / "train.parquet",
        ROOT / "data" / "glucofm" / "test.parquet",
        ROOT / "data" / "seg_risk_table.npy",
        ROOT / "data" / "glucobench" / "raw_data" / "weinstock.csv",
        ROOT / "data" / "glucobench" / "raw_data" / "dubosson.csv",
    ]
)
manifest = {}
for p in targets:
    if p.exists() and p.name != "sha256_manifest.json":
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for ch in iter(lambda: f.read(1 << 20), b""):
                h.update(ch)
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        manifest[rel] = {"size_bytes": p.stat().st_size, "sha256": h.hexdigest()}
(RDIR / "sha256_manifest.json").write_text(json.dumps(manifest, indent=2))
print(f"\nUpdated SHA-256 manifest ({len(manifest)} artifacts) -> results/sha256_manifest.json")
for k in sorted(manifest):
    if k.endswith(".md") or k.endswith(".json") or k.endswith(".pt"):
        print(f"  {k:48s} {manifest[k]['sha256'][:16]}... ({manifest[k]['size_bytes']:,} B)")
