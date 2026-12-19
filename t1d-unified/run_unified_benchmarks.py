"""Comprehensive 30-Patient Multi-Seed Benchmark, Multi-Layer Ablation, and Emerson 8-Stress Runner
for BW-GLYCO-Unified ('Digital Beta-Cell').

Strictly enforces:
  - Zero-Oracle Firewall (controller sees ONLY noisy CGM, dt, past insulin, public clinical profile)
  - Compute hygiene: max_workers=2, single-threaded BLAS/Numba, Windows BELOW_NORMAL_PRIORITY_CLASS
  - Incremental JSON checkpointing + SHA-256 manifest in results/
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

from src.controller import BWGlycoUnifiedConfig, BWGlycoUnifiedController
from src.metrics import summarize_by_cohort
from src.sim_harness import (
    ALL_PATIENTS,
    STRESS_SUITE,
    ControllerInput,
    StressConfig,
    get_clinical_profile,
    run_episode,
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _set_below_normal_priority() -> None:
    """Lower process priority on Windows so the local PC stays completely snappy."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"
    if sys.platform == "win32":
        try:
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def _make_controller(ctrl_key: str, profile):
    if ctrl_key == "unified_full":
        return BWGlycoUnifiedController(profile, BWGlycoUnifiedConfig())
    if ctrl_key == "ablation_u0_static_mpc":
        return BWGlycoUnifiedController(
            profile,
            BWGlycoUnifiedConfig(
                use_cid_early_meal=False,
                use_conformal_tube=False,
                use_self_id=False,
                use_tau_basal_id=False,
                use_tube_ecbf=True,
            ),
        )
    if ctrl_key == "ablation_u1_plus_cid":
        return BWGlycoUnifiedController(
            profile,
            BWGlycoUnifiedConfig(
                use_cid_early_meal=True,
                use_conformal_tube=False,
                use_self_id=False,
                use_tau_basal_id=False,
                use_tube_ecbf=True,
            ),
        )
    if ctrl_key == "ablation_u2_plus_conformal":
        return BWGlycoUnifiedController(
            profile,
            BWGlycoUnifiedConfig(
                use_cid_early_meal=True,
                use_conformal_tube=True,
                use_self_id=False,
                use_tau_basal_id=False,
                use_tube_ecbf=True,
            ),
        )
    if ctrl_key == "ablation_u3_plus_si":
        return BWGlycoUnifiedController(
            profile,
            BWGlycoUnifiedConfig(
                use_cid_early_meal=True,
                use_conformal_tube=True,
                use_self_id=True,
                use_tau_basal_id=False,
                use_tube_ecbf=True,
            ),
        )
    if ctrl_key == "ablation_u4_full":
        return BWGlycoUnifiedController(
            profile,
            BWGlycoUnifiedConfig(
                use_cid_early_meal=True,
                use_conformal_tube=True,
                use_self_id=True,
                use_tau_basal_id=True,
                use_tube_ecbf=True,
            ),
        )
    raise ValueError(f"Unknown controller key: {ctrl_key}")


def _worker_run(args: Tuple[str, str, int, int, bool, str | None]) -> Dict[str, Any]:
    ctrl_key, patient_name, seed, n_days, ma, stress_key = args
    stress = STRESS_SUITE[stress_key] if stress_key is not None else StressConfig()
    holder: Dict[str, Any] = {}

    def factory(prof):
        c = _make_controller(ctrl_key, prof)
        holder["c"] = c
        return c

    rec = run_episode(
        patient_name=patient_name,
        controller_factory=factory,
        seed=seed,
        n_days=n_days,
        sample_time=5.0,
        meal_announcement=ma,
        stress=stress,
        use_fast_params=True,
    )
    c = holder["c"]
    rec["final_si_hat"] = float(c.observer.si_hat)
    rec["final_tau_i_hat"] = float(c.observer.tau_i_hat)
    rec["final_basal_mult"] = float(c.observer.basal_mult)
    rec["final_k_fp_hat"] = float(c.observer.k_fp_hat)
    rec["final_q_conf"] = float(c.conformal.q_eff)
    rec["cid_trigger_count"] = int(c.observer.cid_trigger_count)
    rec["ecbf_clip_count"] = int(c.ecbf_clip_count)
    return rec


def warmup_numba() -> None:
    p0 = get_clinical_profile("adult#001")
    c0 = BWGlycoUnifiedController(p0)
    c0.act(ControllerInput(140.0, 5.0, 0.0, 0))
    c0.act(ControllerInput(148.0, 5.0, 0.0, 1))
    c0.act(ControllerInput(158.0, 5.0, 0.0, 2))


def run_suite(
    suite_name: str,
    ctrl_key: str,
    seeds: List[int],
    n_days: int,
    ma: bool,
    stress_key: str | None = None,
    patients: List[str] | None = None,
    max_workers: int = 2,
    resume: bool = False,
) -> Dict[str, Any]:
    out_path = RESULTS_DIR / f"{suite_name}.json"
    if resume and out_path.exists():
        print(f"\n[RESUME] Skipping already-completed suite {suite_name} ({out_path})", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    pts = patients if patients is not None else ALL_PATIENTS
    tasks = [(ctrl_key, p, s, n_days, ma, stress_key) for s in seeds for p in pts]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_set_below_normal_priority) as ex:
        records = list(ex.map(_worker_run, tasks))
    elapsed = time.perf_counter() - t0
    summary = summarize_by_cohort(records)

    print(
        f"\n=== {suite_name} ({len(records)} episodes = {len(records) * n_days} patient-days, {elapsed:.1f}s) ===",
        flush=True,
    )
    for coh in ["overall", "adult", "adolescent", "child"]:
        if coh not in summary:
            continue
        s = summary[coh]
        coh_recs = [r for r in records if coh == "overall" or r["patient_name"].startswith(coh + "#")]
        min_bg = min(r["metrics"]["min_bg"] for r in coh_recs)
        max_bg = max(r["metrics"]["max_bg"] for r in coh_recs)
        print(
            f"  {coh:10s} | Magni med={s['magni_risk_median']:5.2f} (mean={s['magni_risk_mean']:5.2f}) | "
            f"TIR med={s['tir_70_180_median']:5.2f}% (mean={s['tir_70_180_mean']:5.2f}%) | "
            f"TITR={s['titr_70_140_mean']:5.2f}% | TBR<70={s['tbr_70_mean']:4.2f}% (<54={s['tbr_54_mean']:4.2f}%) | "
            f"TAR>180={s['tar_180_mean']:5.2f}% | CV={s['cv_pct_mean']:4.1f}% | "
            f"LBGI={s['lbgi_mean']:4.2f} HBGI={s['hbgi_mean']:4.2f} | "
            f"Fail10={s['fail_10_pct_mean']:4.2f}% Fail40={s['fail_40_pct_mean']:4.2f}% Hyper600={s['fail_hyper_600_pct_mean']:4.2f}% | "
            f"minBG={min_bg:5.1f} maxBG={max_bg:5.1f}",
            flush=True,
        )

    payload = {
        "suite_name": suite_name,
        "controller": ctrl_key,
        "seeds": seeds,
        "n_days": n_days,
        "meal_announcement": ma,
        "stress": stress_key or "nominal",
        "elapsed_sec": round(elapsed, 2),
        "cohort_summary": summary,
        "episodes": records,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def assemble_master_summary() -> None:
    """Aggregate all completed suite JSONs into results/summary.json and SHA-256 manifest."""
    master: Dict[str, Any] = {
        "benchmark": "UVA/Padova 30-Patient T1D Simulator (simglucose v0.2.11)",
        "algorithm": "BW-GLYCO-Unified ('Digital Beta-Cell': CID + Conformal Tube-ECBF + Multi-Timescale Self-ID)",
        "zero_oracle": True,
        "sample_time_min": 5.0,
        "suites": {},
    }
    manifest: Dict[str, str] = {}

    for jf in sorted(RESULTS_DIR.glob("*.json")):
        if jf.name in ("summary.json", "sha256_manifest.json"):
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        master["suites"][data["suite_name"]] = {
            "controller": data["controller"],
            "seeds": data["seeds"],
            "n_days": data["n_days"],
            "patient_days": len(data["episodes"]) * data["n_days"],
            "meal_announcement": data["meal_announcement"],
            "stress": data["stress"],
            "elapsed_sec": data["elapsed_sec"],
            "cohort_summary": data["cohort_summary"],
            "worst_min_bg": min(ep["metrics"]["min_bg"] for ep in data["episodes"]),
        }
        manifest[jf.name] = hashlib.sha256(jf.read_bytes()).hexdigest()

    summary_path = RESULTS_DIR / "summary.json"
    summary_bytes = json.dumps(master, indent=2).encode("utf-8")
    summary_path.write_bytes(summary_bytes)
    manifest["summary.json"] = hashlib.sha256(summary_bytes).hexdigest()

    manifest_path = RESULTS_DIR / "sha256_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved {summary_path} and {manifest_path} ({len(manifest)} hashed files).", flush=True)


def main() -> None:
    _set_below_normal_priority()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["full_noma", "full_ma", "stress", "ablation", "assemble"],
        required=True,
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    max_workers = max(1, min(2, int(args.workers)))

    if args.stage != "assemble":
        warmup_numba()

    if args.stage == "full_noma":
        run_suite(
            "bw_glyco_unified_noma_30p_3s",
            "unified_full",
            seeds=[1, 2, 3],
            n_days=10,
            ma=False,
            max_workers=max_workers,
            resume=args.resume,
        )
    elif args.stage == "full_ma":
        run_suite(
            "bw_glyco_unified_ma_30p_3s",
            "unified_full",
            seeds=[1, 2, 3],
            n_days=10,
            ma=True,
            max_workers=max_workers,
            resume=args.resume,
        )
    elif args.stage == "stress":
        stress_plan = [
            ("stress_1_noise2x_unified_noma", "unified_full", False, "1_sensor_noise_2x"),
            ("stress_2a_si_plus30_unified_noma", "unified_full", False, "2a_si_shift_plus30"),
            ("stress_2b_si_minus30_unified_noma", "unified_full", False, "2b_si_shift_minus30"),
            ("stress_3_dropout30m_unified_noma", "unified_full", False, "3_cgm_dropout_30m"),
            ("stress_4_complow_unified_noma", "unified_full", False, "4_compression_low_30mg"),
            ("stress_5_irregular_unified_noma", "unified_full", False, "5_irregular_unannounced_snacks"),
            ("stress_6_occlusion_unified_noma", "unified_full", False, "6_pump_occlusion_delay"),
            ("stress_6b_carb40_unified_ma", "unified_full", True, "6b_ma_carb_overest_40pct"),
        ]
        for sname, ckey, ma, stkey in stress_plan:
            run_suite(
                sname,
                ckey,
                seeds=[1],
                n_days=5,
                ma=ma,
                stress_key=stkey,
                max_workers=max_workers,
                resume=args.resume,
            )
    elif args.stage == "ablation":
        # 5-tier No-MA architectural ablation across ALL 30 patients x 10 days (300 patient-days per variant)
        for name, key in [
            ("ablation_noma_u0_static_mpc", "ablation_u0_static_mpc"),
            ("ablation_noma_u1_plus_cid", "ablation_u1_plus_cid"),
            ("ablation_noma_u2_plus_conformal", "ablation_u2_plus_conformal"),
            ("ablation_noma_u3_plus_si", "ablation_u3_plus_si"),
            ("ablation_noma_u4_full", "ablation_u4_full"),
        ]:
            run_suite(
                name,
                key,
                seeds=[1],
                n_days=10,
                ma=False,
                max_workers=max_workers,
                resume=args.resume,
            )

    assemble_master_summary()


if __name__ == "__main__":
    main()
