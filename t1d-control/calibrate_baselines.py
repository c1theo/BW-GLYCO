"""Calibration Gate: reproduce BB-MA, PID-NoMA, and PID-MA on all 30 UVA/Padova patients."""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from src.baselines import BasalBolusBaseline, ClinicalPIDBaseline
from src.metrics import summarize_by_cohort
from src.sim_harness import ALL_PATIENTS, run_episode


def _worker(args: tuple[str, str, int]) -> dict:
    mode, pname, seed = args
    if mode == "bb_ma":
        return run_episode(
            pname, lambda p: BasalBolusBaseline(p), seed=seed, n_days=10, sample_time=5.0, meal_announcement=True
        )
    if mode == "pid_noma":
        return run_episode(
            pname,
            lambda p: ClinicalPIDBaseline(p, use_ma_bolus=False),
            seed=seed,
            n_days=10,
            sample_time=5.0,
            meal_announcement=False,
        )
    if mode == "pid_ma":
        return run_episode(
            pname,
            lambda p: ClinicalPIDBaseline(p, use_ma_bolus=True),
            seed=seed,
            n_days=10,
            sample_time=5.0,
            meal_announcement=True,
        )
    raise ValueError(mode)


def main() -> None:
    for mode in ["bb_ma", "pid_noma", "pid_ma"]:
        t0 = time.perf_counter()
        tasks = [(mode, p, 1) for p in ALL_PATIENTS]
        with ProcessPoolExecutor(max_workers=4) as ex:
            recs = list(ex.map(_worker, tasks))
        summ = summarize_by_cohort(recs)
        dt = time.perf_counter() - t0
        print(f"\n=== {mode} (30 patients x 10d, {dt:.1f}s) ===", flush=True)
        for coh in ["overall", "adult", "adolescent", "child"]:
            s = summ[coh]
            print(
                f"  {coh:10s} | Magni med={s['magni_risk_median']:5.2f} (mean={s['magni_risk_mean']:5.2f}) | "
                f"TIR med={s['tir_70_180_median']:5.2f}% (mean={s['tir_70_180_mean']:5.2f}%) | "
                f"TBR<70={s['tbr_70_mean']:4.2f}% (med={s['tbr_70_median']:4.2f}%) | "
                f"TAR>180={s['tar_180_mean']:5.2f}% | CV={s['cv_pct_mean']:4.1f}% | "
                f"Fail10={s['fail_10_pct_mean']:4.1f}% Fail40={s['fail_40_pct_mean']:4.1f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
