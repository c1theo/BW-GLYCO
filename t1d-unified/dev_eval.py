"""Lightweight 2-worker BelowNormal dev diagnostic runner for BW-GLYCO-Unified."""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.controller import BWGlycoUnifiedConfig, BWGlycoUnifiedController
from src.metrics import summarize_by_cohort
from src.sim_harness import ALL_PATIENTS, STRESS_SUITE, ControllerInput, StressConfig, get_clinical_profile, run_episode

DEV_PTS = [
    "adult#001", "adult#006", "adult#009",
    "adolescent#002", "adolescent#005", "adolescent#007", "adolescent#008",
    "child#001", "child#003", "child#008",
]


def _set_below_normal():
    try:
        # Windows BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, 0x00004000)
    except Exception:
        pass


def _worker(args):
    _set_below_normal()
    pt, seed, n_days, ma, stress_key, cfg = args
    st = STRESS_SUITE[stress_key] if stress_key else StressConfig()
    holder = {}

    def fac(p):
        c = BWGlycoUnifiedController(p, cfg)
        holder["c"] = c
        return c

    rec = run_episode(pt, fac, seed=seed, n_days=n_days, meal_announcement=ma, stress=st)
    c = holder["c"]
    rec["si"] = c.observer.si_hat
    rec["tau"] = c.observer.tau_i_hat
    rec["bm"] = c.observer.basal_mult
    rec["qc"] = c.conformal.q_eff
    rec["cid"] = c.observer.cid_trigger_count
    rec["clips"] = c.ecbf_clip_count
    return rec


def main():
    _set_below_normal()
    parser = argparse.ArgumentParser()
    parser.add_argument("--all30", action="store_true")
    parser.add_argument("--days", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ma", action="store_true")
    parser.add_argument("--stress", type=str, default=None)
    args = parser.parse_args()

    # Warmup Numba cache
    c0 = BWGlycoUnifiedController(get_clinical_profile("adult#001"))
    c0.act(ControllerInput(130.0, 5.0, 0.0, 0))
    c0.act(ControllerInput(135.0, 5.0, 0.0, 1))

    pts = ALL_PATIENTS if args.all30 else DEV_PTS
    cfg = BWGlycoUnifiedConfig()
    tasks = [(pt, args.seed, args.days, args.ma, args.stress, cfg) for pt in pts]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as ex:
        recs = list(ex.map(_worker, tasks))
    dt = time.perf_counter() - t0

    mode = "MA" if args.ma else "No-MA"
    st_lbl = args.stress or "nominal"
    print(f"\n=== BW-GLYCO-Unified ({len(pts)}p x {args.days}d, {mode}, {st_lbl}) in {dt:.1f}s ===", flush=True)
    print(f"{'Patient':15s} | {'Magni':5s} {'TIR':5s} {'TITR':5s} {'TBR70':5s} {'TBR54':5s} {'TAR':5s} {'Mean':5s} {'Min':5s} {'Max':5s} | {'si':4s} {'tau':4s} {'bm':4s} {'qc':4s} {'cid':3s} {'clp':4s}")
    for r in recs:
        m = r["metrics"]
        print(
            f"{r['patient_name']:15s} | {m['magni_risk']:5.2f} {m['tir_70_180']:5.1f} {m['titr_70_140']:5.1f} "
            f"{m['tbr_70']:5.2f} {m['tbr_54']:5.2f} {m['tar_180']:5.1f} {m['mean_bg']:5.1f} "
            f"{m['min_bg']:5.1f} {m['max_bg']:5.1f} | "
            f"{r['si']:4.2f} {r['tau']:4.1f} {r['bm']:4.2f} {r['qc']:4.1f} {r['cid']:3d} {r['clips']:4d}"
        )

    summary = summarize_by_cohort(recs)
    print("-" * 115)
    for coh in ["overall", "adult", "adolescent", "child"]:
        if coh not in summary:
            continue
        s = summary[coh]
        print(
            f"{coh:10s} | Magni med={s['magni_risk_median']:5.2f} (mean={s['magni_risk_mean']:5.2f}) | "
            f"TIR med={s['tir_70_180_median']:5.2f}% (mean={s['tir_70_180_mean']:5.2f}%) | "
            f"TITR={s['titr_70_140_mean']:5.2f}% | TBR70={s['tbr_70_mean']:4.2f}% (<54={s['tbr_54_mean']:4.2f}%) | "
            f"TAR={s['tar_180_mean']:5.2f}% | CV={s['cv_pct_mean']:4.1f}% | "
            f"Fail10={s['fail_10_pct_mean']:4.2f}% Fail40={s['fail_40_pct_mean']:4.2f}% H600={s['fail_hyper_600_pct_mean']:4.2f}%"
        )


if __name__ == "__main__":
    main()
