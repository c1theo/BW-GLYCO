"""Clinical glycemic control metrics matching Fox et al. (MLHC 2020) and Emerson et al. (JBI 2023)."""

from __future__ import annotations

from typing import Dict, List, Sequence
import numpy as np


def magni_risk_array(bg: np.ndarray) -> np.ndarray:
    """Exact Magni Risk Index (Magni et al. 2007; Fox et al. MLHC 2020 Eq. 1).

    R(G) = 10 * (3.5506 * (ln(G)^0.8353 - 3.7932))^2
    """
    g = np.maximum(np.asarray(bg, dtype=np.float64), 1.0)
    f = 3.5506 * (np.power(np.log(g), 0.8353) - 3.7932)
    return 10.0 * f * f


def kovatchev_risk(bg: np.ndarray) -> tuple[float, float, float]:
    """Kovatchev LBGI, HBGI, and total Risk Index (BG in mg/dL)."""
    g = np.maximum(np.asarray(bg, dtype=np.float64), 1.0)
    f = 1.509 * (np.power(np.log(g), 1.084) - 5.381)
    rl = np.where(f < 0.0, 10.0 * f * f, 0.0)
    rh = np.where(f > 0.0, 10.0 * f * f, 0.0)
    lbgi = float(np.mean(rl))
    hbgi = float(np.mean(rh))
    return lbgi, hbgi, lbgi + hbgi


def compute_episode_metrics(
    bg_trace: Sequence[float],
    terminated_early: bool = False,
    expected_steps: int | None = None,
) -> Dict[str, float]:
    """Compute full clinical metrics for a single multi-day episode.

    Parameters
    ----------
    bg_trace : sequence of float
        True subcutaneous/blood glucose trajectory (mg/dL) logged by simglucose.
    terminated_early : bool
        Whether the simulator terminated early due to BG < 10 or BG > 600 mg/dL.
    expected_steps : int, optional
        Expected full episode length (steps).
    """
    bg = np.asarray(bg_trace, dtype=np.float64)
    if bg.size == 0:
        raise ValueError("Empty BG trace")

    min_bg = float(np.min(bg))
    max_bg = float(np.max(bg))
    mean_bg = float(np.mean(bg))
    std_bg = float(np.std(bg))
    cv_pct = float(100.0 * std_bg / max(mean_bg, 1e-6))

    magni_arr = magni_risk_array(bg)
    magni_mean = float(np.mean(magni_arr))
    lbgi, hbgi, kov_ri = kovatchev_risk(bg)

    tir = float(100.0 * np.mean((bg >= 70.0) & (bg <= 180.0)))
    titr = float(100.0 * np.mean((bg >= 70.0) & (bg <= 140.0)))
    tbr_70 = float(100.0 * np.mean(bg < 70.0))
    tbr_54 = float(100.0 * np.mean(bg < 54.0))
    tar_180 = float(100.0 * np.mean(bg > 180.0))
    tar_250 = float(100.0 * np.mean(bg > 250.0))

    # Catastrophic failure indicators:
    # - Hypoglycemia failures: min_bg < 10 (Fox termination), < 30, < 40 mg/dL
    # - Hyperglycemia termination: max_bg >= 600 mg/dL (simglucose upper termination)
    fail_hypo_10 = float(min_bg < 10.0)
    fail_hypo_30 = float(min_bg < 30.0)
    fail_hypo_40 = float(min_bg < 40.0)
    fail_hyper_600 = float(max_bg >= 600.0)
    fail_any = float(terminated_early or (min_bg < 10.0) or (max_bg >= 600.0))
    survived_frac = float(len(bg) / expected_steps) if expected_steps else 1.0

    return {
        "magni_risk": magni_mean,
        "tir_70_180": tir,
        "titr_70_140": titr,
        "tbr_70": tbr_70,
        "tbr_54": tbr_54,
        "tar_180": tar_180,
        "tar_250": tar_250,
        "lbgi": lbgi,
        "hbgi": hbgi,
        "kovatchev_ri": kov_ri,
        "mean_bg": mean_bg,
        "std_bg": std_bg,
        "cv_pct": cv_pct,
        "min_bg": min_bg,
        "max_bg": max_bg,
        "fail_10_pct": 100.0 * fail_hypo_10,
        "fail_30_pct": 100.0 * fail_hypo_30,
        "fail_40_pct": 100.0 * fail_hypo_40,
        "fail_hyper_600_pct": 100.0 * fail_hyper_600,
        "fail_any_pct": 100.0 * fail_any,
        "survived_frac": survived_frac,
    }


def aggregate_episodes(episodes: List[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate episode-level metrics reporting both median [IQR] (Fox) and mean ± std (Emerson)."""
    if not episodes:
        return {}

    keys = [
        "magni_risk",
        "tir_70_180",
        "titr_70_140",
        "tbr_70",
        "tbr_54",
        "tar_180",
        "tar_250",
        "lbgi",
        "hbgi",
        "kovatchev_ri",
        "mean_bg",
        "cv_pct",
        "min_bg",
        "max_bg",
        "fail_10_pct",
        "fail_30_pct",
        "fail_40_pct",
        "fail_hyper_600_pct",
        "fail_any_pct",
    ]
    out: Dict[str, float] = {"n_episodes": float(len(episodes))}
    for k in keys:
        vals = np.array([ep[k] for ep in episodes], dtype=np.float64)
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
        out[f"{k}_median"] = float(np.median(vals))
        out[f"{k}_q25"] = float(np.percentile(vals, 25))
        out[f"{k}_q75"] = float(np.percentile(vals, 75))
    return out


def summarize_by_cohort(records: List[Dict]) -> Dict[str, Dict[str, float]]:
    """Group episode records (each containing 'patient_name' and 'metrics') by cohort."""
    buckets: Dict[str, List[Dict[str, float]]] = {
        "overall": [],
        "adult": [],
        "adolescent": [],
        "child": [],
    }
    for rec in records:
        pname = rec["patient_name"]
        m = rec["metrics"]
        buckets["overall"].append(m)
        if pname.startswith("adult#"):
            buckets["adult"].append(m)
        elif pname.startswith("adolescent#"):
            buckets["adolescent"].append(m)
        elif pname.startswith("child#"):
            buckets["child"].append(m)
    return {k: aggregate_episodes(v) for k, v in buckets.items() if v}
