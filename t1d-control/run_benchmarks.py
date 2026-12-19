"""Comprehensive 30-Patient Multi-Seed Benchmark, Ablation Study, and Emerson 6-Stress-Test Runner.

Strictly enforces:
  - Zero-Oracle Firewall (controller sees ONLY noisy CGM, dt, past insulin, public clinical profile)
  - Max 4 CPU threads / workers
  - Incremental JSON checkpointing + SHA-256 manifest in results/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

from src.baselines import BasalBolusBaseline, ClinicalPIDBaseline
from src.controller import BWGlycoMPCConfig, BWGlycoMPCController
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


def _make_controller(ctrl_key: str, profile):
    if ctrl_key == "bb_ma":
        return BasalBolusBaseline(profile)
    if ctrl_key == "pid_noma":
        return ClinicalPIDBaseline(profile, use_ma_bolus=False)
    if ctrl_key == "pid_ma":
        return ClinicalPIDBaseline(profile, use_ma_bolus=True)
    if ctrl_key == "bw_full":
        return BWGlycoMPCController(profile, BWGlycoMPCConfig())
    if ctrl_key == "ablation_a0_base_mpc":
        return BWGlycoMPCController(
            profile,
            BWGlycoMPCConfig(use_ukf_observer=False, use_online_si=False, use_tube_ecbf=False),
        )
    if ctrl_key == "ablation_a1_ukf":
        return BWGlycoMPCController(
            profile,
            BWGlycoMPCConfig(use_ukf_observer=True, use_online_si=False, use_tube_ecbf=False),
        )
    if ctrl_key == "ablation_a2_ukf_si":
        return BWGlycoMPCController(
            profile,
            BWGlycoMPCConfig(use_ukf_observer=True, use_online_si=True, use_tube_ecbf=False),
        )
    if ctrl_key == "ablation_a3_full":
        return BWGlycoMPCController(
            profile,
            BWGlycoMPCConfig(use_ukf_observer=True, use_online_si=True, use_tube_ecbf=True),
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
    if hasattr(c, "ukf"):
        rec["final_si_hat"] = float(c.ukf.si_hat)
        rec["ecbf_clip_count"] = int(c.ecbf_clip_count)
    return rec


def warmup_numba() -> None:
    p0 = get_clinical_profile("adult#001")
    c0 = BWGlycoMPCController(p0)
    c0.act(ControllerInput(140.0, 5.0, 0.0, 0))
    c0.act(ControllerInput(146.0, 5.0, 0.0, 1))


def run_suite(
    suite_name: str,
    ctrl_key: str,
    seeds: List[int],
    n_days: int,
    ma: bool,
    stress_key: str | None = None,
    patients: List[str] | None = None,
    max_workers: int = 4,
) -> Dict[str, Any]:
    pts = patients if patients is not None else ALL_PATIENTS
    tasks = [(ctrl_key, p, s, n_days, ma, stress_key) for s in seeds for p in pts]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        records = list(ex.map(_worker_run, tasks))
    elapsed = time.perf_counter() - t0
    summary = summarize_by_cohort(records)

    print(f"\n=== {suite_name} ({len(records)} episodes = {len(records)*n_days} patient-days, {elapsed:.1f}s) ===", flush=True)
    for coh in ["overall", "adult", "adolescent", "child"]:
        if coh not in summary:
            continue
        s = summary[coh]
        print(
            f"  {coh:10s} | Magni med={s['magni_risk_median']:5.2f} (mean={s['magni_risk_mean']:5.2f}) | "
            f"TIR med={s['tir_70_180_median']:5.2f}% (mean={s['tir_70_180_mean']:5.2f}%) | "
            f"TITR={s['titr_70_140_mean']:5.2f}% | TBR<70={s['tbr_70_mean']:4.2f}% (<54={s['tbr_54_mean']:4.2f}%) | "
            f"TAR>180={s['tar_180_mean']:5.2f}% | CV={s['cv_pct_mean']:4.1f}% | "
            f"LBGI={s['lbgi_mean']:4.2f} HBGI={s['hbgi_mean']:4.2f} | "
            f"Fail10={s['fail_10_pct_mean']:4.2f}% Fail40={s['fail_40_pct_mean']:4.2f}% Hyper600={s['fail_hyper_600_pct_mean']:4.2f}% | "
            f"minBG={min(r['metrics']['min_bg'] for r in records if coh=='overall' or r['patient_name'].startswith(coh+'#')):5.1f} "
            f"maxBG={max(r['metrics']['max_bg'] for r in records if coh=='overall' or r['patient_name'].startswith(coh+'#')):5.1f}",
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
    out_path = RESULTS_DIR / f"{suite_name}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def assemble_master_summary() -> None:
    """Aggregate all completed suite JSONs into results/summary.json and SHA-256 manifest."""
    master: Dict[str, Any] = {
        "benchmark": "UVA/Padova 30-Patient T1D Simulator (simglucose v0.2.11)",
        "algorithm": "BW-GLYCO-MPC (PhysioTube-MPC-CBF)",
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["check30", "baselines", "full30", "ablation", "stress", "assemble"],
        required=True,
    )
    args = parser.parse_args()
    warmup_numba()

    if args.stage == "check30":
        run_suite("check30_bw_noma_s1", "bw_full", seeds=[1], n_days=10, ma=False)
        run_suite("check30_bw_ma_s1", "bw_full", seeds=[1], n_days=10, ma=True)
    elif args.stage == "baselines":
        run_suite("baseline_bb_ma_30p_3s", "bb_ma", seeds=[1, 2, 3], n_days=10, ma=True)
        run_suite("baseline_pid_noma_30p_3s", "pid_noma", seeds=[1, 2, 3], n_days=10, ma=False)
        run_suite("baseline_pid_ma_30p_3s", "pid_ma", seeds=[1, 2, 3], n_days=10, ma=True)
    elif args.stage == "full30":
        run_suite("bw_glyco_mpc_noma_30p_3s", "bw_full", seeds=[1, 2, 3], n_days=10, ma=False)
        run_suite("bw_glyco_mpc_ma_30p_3s", "bw_full", seeds=[1, 2, 3], n_days=10, ma=True)
    elif args.stage == "ablation":
        # Ablate ALL 4 layers across all 30 patients x 5 days (150 patient-days per variant, No-MA + MA)
        for name, key in [
            ("ablation_noma_a0_base_mpc", "ablation_a0_base_mpc"),
            ("ablation_noma_a1_ukf", "ablation_a1_ukf"),
            ("ablation_noma_a2_ukf_si", "ablation_a2_ukf_si"),
            ("ablation_noma_a3_full", "ablation_a3_full"),
        ]:
            run_suite(name, key, seeds=[1], n_days=5, ma=False)
        for name, key in [
            ("ablation_ma_a0_base_mpc", "ablation_a0_base_mpc"),
            ("ablation_ma_a1_ukf", "ablation_a1_ukf"),
            ("ablation_ma_a2_ukf_si", "ablation_a2_ukf_si"),
            ("ablation_ma_a3_full", "ablation_a3_full"),
        ]:
            run_suite(name, key, seeds=[1], n_days=5, ma=True)
    elif args.stage == "stress":
        # All 6 Emerson clinical robustness stress tests across ALL 30 patients x 5 days (150 patient-days each)
        stress_plan = [
            ("stress_1_noise2x_bw_noma", "bw_full", False, "1_sensor_noise_2x"),
            ("stress_1_noise2x_pid_noma", "pid_noma", False, "1_sensor_noise_2x"),
            ("stress_2a_si_plus30_bw_noma", "bw_full", False, "2a_si_shift_plus30"),
            ("stress_2a_si_plus30_pid_noma", "pid_noma", False, "2a_si_shift_plus30"),
            ("stress_2b_si_minus30_bw_noma", "bw_full", False, "2b_si_shift_minus30"),
            ("stress_2b_si_minus30_pid_noma", "pid_noma", False, "2b_si_shift_minus30"),
            ("stress_3_dropout30m_bw_noma", "bw_full", False, "3_cgm_dropout_30m"),
            ("stress_3_dropout30m_pid_noma", "pid_noma", False, "3_cgm_dropout_30m"),
            ("stress_4_complow_bw_noma", "bw_full", False, "4_compression_low_30mg"),
            ("stress_4_complow_pid_noma", "pid_noma", False, "4_compression_low_30mg"),
            ("stress_5_irregular_bw_noma", "bw_full", False, "5_irregular_unannounced_snacks"),
            ("stress_5_irregular_pid_noma", "pid_noma", False, "5_irregular_unannounced_snacks"),
            ("stress_6_occlusion_bw_noma", "bw_full", False, "6_pump_occlusion_delay"),
            ("stress_6_occlusion_pid_noma", "pid_noma", False, "6_pump_occlusion_delay"),
            ("stress_6b_carb40_bw_ma", "bw_full", True, "6b_ma_carb_overest_40pct"),
            ("stress_6b_carb40_bb_ma", "bb_ma", True, "6b_ma_carb_overest_40pct"),
        ]
        for sname, ckey, ma, stkey in stress_plan:
            run_suite(sname, ckey, seeds=[1], n_days=5, ma=ma, stress_key=stkey)

    assemble_master_summary()


if __name__ == "__main__":
    main()
