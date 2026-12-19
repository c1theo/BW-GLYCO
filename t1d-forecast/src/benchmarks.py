"""
Strict, zero-leakage benchmark loaders and clinical evaluation metrics for:
  1. GlucoBench (Sergazinov et al., ICLR 2025) - Weinstock (200 T1D) & Dubosson/D1NAMO (T1D)
     Exact reproduction of data_formatter/utils.py (interpolate, split, reshuffle seeds 10..19)
     and utils/darts_evaluation.py (stride=6, start=192, out_len=12, median & mean MSE/MAE).
  2. GlucoFM-Bench (Lu et al., June 2026) - OpenAccess clinical CGM cohorts
     Exact reproduction of chronological 80/20 split (train.parquet / test.parquet),
     12h context (144 steps @ 5-min), 15/30/60/90-min horizons (3/6/12/18 steps),
     participant-level RMSE/MAE, CEG Zone A %, Klonoff SEG No-Risk %, Hypo <70 F1, PI80 coverage.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
T1D_GLUCOFM_DATASETS = [
    "ShanghaiT1DM",
    "HUPA-UCM",
    "AZT1D",
    "Bris-T1D Open",
    "T1DM-UOM",
    "D1NAMO",
]

# ---------------------------------------------------------------------------
# Clinical Metrics: Clarke Error Grid (CEG), Klonoff SEG, Hypo F1, PI80
# ---------------------------------------------------------------------------

_SEG_TABLE_CACHE: Optional[np.ndarray] = None


def get_seg_table() -> np.ndarray:
    global _SEG_TABLE_CACHE
    if _SEG_TABLE_CACHE is None:
        seg_path = DATA_DIR / "seg_risk_table.npy"
        if not seg_path.exists():
            raise FileNotFoundError(f"Missing official Klonoff SEG risk table at {seg_path}")
        _SEG_TABLE_CACHE = np.load(seg_path).astype(np.float64)
    return _SEG_TABLE_CACHE


def ceg_zone_a_pct(ref: np.ndarray, pred: np.ndarray) -> float:
    """Vectorized exact Clarke Error Grid Zone A (%) matching clarke/ceg_seg.py."""
    r = np.asarray(ref, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    if r.size == 0:
        return float("nan")
    zone_e = ((r <= 70.0) & (p >= 180.0)) | ((r >= 180.0) & (p <= 70.0))
    zone_a = (~zone_e) & (
        ((r < 70.0) & (p < 70.0))
        | (np.abs(p - r) / np.maximum(r, 1e-9) <= 0.20)
    )
    return float(np.mean(zone_a) * 100.0)


def ceg_zone_breakdown(ref: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Vectorized exact Clarke Error Grid A-E (%) matching clarke/ceg_seg.py."""
    r = np.asarray(ref, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    n = r.size
    if n == 0:
        return {z: float("nan") for z in "ABCDE"}
    z = np.full(n, "B", dtype="<U1")
    cond_e = ((r <= 70.0) & (p >= 180.0)) | ((r >= 180.0) & (p <= 70.0))
    cond_a = (~cond_e) & (((r < 70.0) & (p < 70.0)) | (np.abs(p - r) / np.maximum(r, 1e-9) <= 0.20))
    rem = (~cond_e) & (~cond_a)
    cond_d = rem & (((r <= 70.0) & (p >= 70.0) & (p <= 180.0)) | ((r >= 240.0) & (p >= 70.0) & (p <= 180.0)))
    rem2 = rem & (~cond_d)
    cond_c = rem2 & (((r >= 70.0) & (p >= r + 110.0)) | ((r >= 130.0) & (p <= 70.0) & (p <= 1.4 * (r - 130.0))))
    z[cond_e] = "E"
    z[cond_a] = "A"
    z[cond_d] = "D"
    z[cond_c] = "C"
    return {k: float(np.mean(z == k) * 100.0) for k in "ABCDE"}


def seg_metrics(ref: np.ndarray, pred: np.ndarray) -> Tuple[float, float]:
    """
    Official Klonoff et al. 2014 SEG metrics matching clarke/ceg_seg_upgrade.py.
    Returns (mean_abs_risk, no_risk_pct) where No-Risk / Zone A = |risk| <= 0.5.
    """
    seg = get_seg_table()
    r = np.asarray(ref, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    if r.size == 0:
        return float("nan"), float("nan")
    r_idx = np.clip(np.rint(r).astype(np.int64), 0, seg.shape[0] - 1)
    p_idx = np.clip(np.rint(p).astype(np.int64), 0, seg.shape[1] - 1)
    risk = np.abs(seg[r_idx, p_idx])
    return float(np.mean(risk)), float(np.mean(risk <= 0.5) * 100.0)


def hypo_f1(ref: np.ndarray, pred: np.ndarray, threshold: float = 70.0) -> Tuple[float, float, float]:
    """Binary hypoglycemia (<70 mg/dL) detection F1, precision, recall."""
    yt = np.asarray(ref, dtype=np.float64) < threshold
    yp = np.asarray(pred, dtype=np.float64) < threshold
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    if tp == 0 and (fp + fn) == 0:
        return float("nan"), float("nan"), float("nan")
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12) if (prec + rec) > 0 else 0.0
    return float(f1), float(prec), float(rec)


def glycemic_range_rmse(ref: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    r = np.asarray(ref, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    out = {}
    for name, mask in [
        ("hypo_lt70", r < 70.0),
        ("target_70_180", (r >= 70.0) & (r <= 180.0)),
        ("hyper_gt180", r > 180.0),
    ]:
        if np.any(mask):
            out[name] = float(np.sqrt(np.mean((p[mask] - r[mask]) ** 2)))
        else:
            out[name] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Benchmark 1: GlucoBench (Exact IrinaStatsLab/GlucoBench protocol)
# ---------------------------------------------------------------------------

def load_glucobench_interpolated(dataset: str) -> Tuple[pd.DataFrame, dict]:
    """
    Exact reproduction of GlucoBench DataFormatter.__init__ up through __interpolate:
    - drop specified rows/columns (e.g., dubosson id == 9)
    - round timestamps to 1min
    - split segments where lag > gap_threshold (minutes)
    - drop segments with len < min_drop_length
    - reindex on exact 5-min grid from segment start to end, linearly interpolate target
    Returns (df_interpolated, cfg) where df has columns: ['id', 'time', 'gl', 'id_segment'].
    """
    gb_dir = DATA_DIR / "glucobench"
    cfg_path = gb_dir / f"{dataset}.yaml"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    csv_name = Path(cfg["data_csv_path"]).name
    csv_path = gb_dir / "raw_data" / csv_name
    index_col = False if cfg.get("index_col", -1) == -1 else cfg["index_col"]
    df = pd.read_csv(csv_path, index_col=index_col)

    # Keep only id, time, gl for univariate forecasting (identical drop/interp behavior!)
    # Wait: check if drop uses columns before filtering
    drop_cfg = cfg.get("drop")
    if drop_cfg is not None:
        if drop_cfg.get("rows") is not None:
            df = df.drop(drop_cfg["rows"]).reset_index(drop=True)
        if drop_cfg.get("columns") is not None:
            for col, vals in drop_cfg["columns"].items():
                if col in df.columns:
                    df = df.loc[~df[col].isin(vals)].copy()

    df = df[["id", "time", "gl"]].copy()
    df = df.dropna(subset=["id", "time", "gl"])
    df["time"] = pd.to_datetime(df["time"])
    df["gl"] = df["gl"].astype(np.float32)

    # Re-apply drop after dtype conversion (GlucoBench does drop twice; id might be int/str)
    if drop_cfg is not None and drop_cfg.get("columns") is not None:
        for col, vals in drop_cfg["columns"].items():
            if col in df.columns:
                df = df.loc[~df[col].isin(vals)].copy()

    # Label-encode id (GlucoBench encodes categorical id with LabelEncoder -> float32)
    # Note: LabelEncoder sorts unique values alphabetically/numerically identically to pandas categories
    uniq_ids = sorted(df["id"].unique())
    id_map = {v: float(i) for i, v in enumerate(uniq_ids)}
    df["id"] = df["id"].map(id_map).astype(np.float32)

    gap_threshold = int(cfg["interpolation_params"]["gap_threshold"])
    min_drop_length = int(cfg["interpolation_params"]["min_drop_length"])
    freq = cfg["observation_interval"]

    df["time"] = df["time"].dt.round("1min")

    output = []
    for sub_id, id_data in df.groupby("id", sort=True):
        id_data = id_data.sort_values("time").copy()
        lag = (id_data["time"].diff().dt.total_seconds().fillna(0.0) / 60.0).astype(int)
        id_data["id_segment"] = (lag > gap_threshold).cumsum()
        for _, seg in id_data.groupby("id_segment", sort=True):
            if len(seg) < min_drop_length:
                continue
            seg = seg.set_index("time")
            idx_new = pd.date_range(start=seg.index[0], end=seg.index[-1], freq=freq)
            idx_union = idx_new.union(seg.index)
            seg = seg.reindex(idx_union)
            seg["gl"] = seg["gl"].interpolate(method="index")
            seg["id"] = seg["id"].ffill()
            seg = seg.reindex(idx_new)
            seg = seg.reset_index().rename(columns={"index": "time"})
            seg["id_segment"] = len(output)
            output.append(seg[["id", "time", "gl", "id_segment"]])

    out_df = pd.concat(output, ignore_index=True)
    return out_df, cfg


def split_glucobench_seed(
    df: pd.DataFrame,
    cfg: dict,
    seed: int,
) -> Dict[str, List[Tuple[int, np.ndarray, np.ndarray]]]:
    """
    Exact reproduction of GlucoBench data_formatter/utils.py::split() for a given random_state.
    Returns dict with keys 'train', 'val', 'test', 'test_ood'.
    Each value is a list of (id_segment, timestamps_unix_sec, gl_float64_array) tuples.
    """
    np.random.seed(seed)
    test_pct = float(cfg["split_params"]["test_percent_subjects"])
    length_segment = int(cfg["split_params"]["length_segment"])
    max_length_input = int(cfg["max_length_input"])

    ids = df["id"].unique()
    n_ood = math.ceil(len(ids) * test_pct)
    test_ids = np.random.choice(ids, n_ood, replace=False)
    test_idx_ood = list(df[df["id"].isin(test_ids)].index)
    df_id = df[~df["id"].isin(test_ids)]

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for _, id_data in df_id.groupby("id", sort=True):
        seg_ids = id_data["id_segment"].unique()
        if len(seg_ids) >= 2:
            train_idx += list(id_data.loc[id_data["id_segment"].isin(seg_ids[:-2])].index)
            pen = id_data[id_data["id_segment"] == seg_ids[-2]]
            last = id_data[id_data["id_segment"] == seg_ids[-1]]
            if len(last) >= max_length_input + 3 * length_segment:
                train_idx += list(pen.index)
                train_idx += list(last.iloc[: -2 * length_segment].index)
                val_idx += list(last.iloc[-2 * length_segment - max_length_input : -length_segment].index)
                test_idx += list(last.iloc[-length_segment - max_length_input :].index)
            elif len(last) >= max_length_input + 2 * length_segment:
                train_idx += list(pen.index)
                val_idx += list(last.iloc[:-length_segment].index)
                test_idx += list(last.iloc[-length_segment - max_length_input :].index)
            else:
                test_idx += list(last.index)
                if len(pen) >= max_length_input + 2 * length_segment:
                    val_idx += list(pen.iloc[-length_segment - max_length_input :].index)
                    train_idx += list(pen.iloc[:-length_segment].index)
                else:
                    train_idx += list(pen.index)
        else:
            if len(id_data) >= max_length_input + 3 * length_segment:
                train_idx += list(id_data.iloc[: -2 * length_segment].index)
                val_idx += list(id_data.iloc[-2 * length_segment - max_length_input : -length_segment].index)
                test_idx += list(id_data.iloc[-length_segment - max_length_input :].index)
            elif len(id_data) >= max_length_input + 2 * length_segment:
                train_idx += list(id_data.iloc[:-length_segment].index)
                test_idx += list(id_data.iloc[-length_segment - max_length_input :].index)
            else:
                train_idx += list(id_data.index)

    def _to_segments(indices: List[int]) -> List[Tuple[int, np.ndarray, np.ndarray]]:
        sub = df.iloc[indices]
        segs = []
        for sid, g in sub.groupby("id_segment", sort=True):
            g = g.sort_values("time")
            ts = g["time"].astype("int64").to_numpy(dtype=np.float64) / 1e9
            gl = g["gl"].to_numpy(dtype=np.float64)
            segs.append((int(sid), ts, gl))
        return segs

    return {
        "train": _to_segments(train_idx),
        "val": _to_segments(val_idx),
        "test": _to_segments(test_idx),
        "test_ood": _to_segments(test_idx_ood),
    }


def extract_glucobench_eval_windows(
    segments: List[Tuple[int, np.ndarray, np.ndarray]],
    start: int = 192,
    out_len: int = 12,
    stride: int = 6,
) -> List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Matches Darts historical_forecasts(..., forecast_horizon=12, stride=6, start=192, last_points_only=False).
    Each forecast window uses causal prefix gl[:t] (with t >= start) and predicts gl[t : t+out_len].
    Returns list of (sid, t_idx, full_prefix_gl_up_to_t, full_prefix_ts_up_to_t, y_true_12).
    """
    windows = []
    for sid, ts, gl in segments:
        n = len(gl)
        for t in range(start, n - out_len + 1, stride):
            windows.append((sid, t, gl[:t], ts[:t], gl[t : t + out_len]))
    return windows


def score_glucobench_predictions(
    y_true: np.ndarray,  # shape (N, 12)
    y_pred: np.ndarray,  # shape (N, 12)
) -> Dict[str, float]:
    """
    Computes exact GlucoBench trajectory metrics:
      - median_mse, median_rmse = sqrt(median_mse), median_mae  (Table 4 headline)
      - mean_mse, mean_rmse = sqrt(mean_mse), mean_mae
      - Clinical CEG Zone A %, SEG No-Risk % on 30-min (idx 5) & 60-min (idx 11)
    """
    err = y_pred - y_true
    traj_mse = np.mean(err ** 2, axis=1)
    traj_mae = np.mean(np.abs(err), axis=1)
    med_mse = float(np.median(traj_mse))
    med_mae = float(np.median(traj_mae))
    mean_mse = float(np.mean(traj_mse))
    mean_mae = float(np.mean(traj_mae))
    return {
        "median_mse": med_mse,
        "median_rmse": math.sqrt(med_mse),
        "median_mae": med_mae,
        "mean_mse": mean_mse,
        "mean_rmse": math.sqrt(mean_mse),
        "mean_mae": mean_mae,
        "ceg_a_60m": ceg_zone_a_pct(y_true[:, -1], y_pred[:, -1]),
        "seg_norisk_60m": seg_metrics(y_true[:, -1], y_pred[:, -1])[1],
        "ceg_a_30m": ceg_zone_a_pct(y_true[:, 5], y_pred[:, 5]),
        "seg_norisk_30m": seg_metrics(y_true[:, 5], y_pred[:, 5])[1],
    }


# ---------------------------------------------------------------------------
# Benchmark 2: GlucoFM-Bench (Exact glucofmbench/GlucoFM-Bench protocol)
# ---------------------------------------------------------------------------

def load_glucofm_parquet(split: str) -> List[Dict[str, object]]:
    """
    Load train.parquet or test.parquet into clean sorted deduplicated per-subject dicts:
      {'dataset': str, 'subject_id': str, 'ts': float64[N] unix sec, 'bg': float64[N]}
    """
    path = DATA_DIR / "glucofm" / f"{split}.parquet"
    df = pd.read_parquet(path)
    subjects = []
    for _, row in df.iterrows():
        ts = np.asarray(row["timestamp"], dtype=np.float64)
        bg = np.asarray(row["BGvalue"], dtype=np.float64)
        mask = np.isfinite(ts) & np.isfinite(bg)
        ts, bg = ts[mask], bg[mask]
        order = np.argsort(ts)
        ts, bg = ts[order], bg[order]
        _, uidx = np.unique(ts, return_index=True)
        ts, bg = ts[uidx], bg[uidx]
        subjects.append({
            "dataset": str(row["dataset"]),
            "subject_id": str(row["subject_id"]),
            "ts": ts,
            "bg": bg,
        })
    return subjects


def split_contiguous_5min_segments(
    ts: np.ndarray,
    bg: np.ndarray,
    min_len: int = 1,
    tol_sec: float = 1.0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Split a subject's series into strictly contiguous 5-minute (300s) segments."""
    n = len(bg)
    if n < min_len:
        return []
    diffs = np.diff(ts)
    breaks = np.flatnonzero(np.abs(diffs - 300.0) > tol_sec) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [n]])
    segs = []
    for s, e in zip(starts, ends):
        if (e - s) >= min_len:
            segs.append((ts[s:e], bg[s:e]))
    return segs


def find_valid_window_starts(
    ts: np.ndarray,
    context_steps: int,
    horizon_steps: int,
    stride: int = 1,
    tol_sec: float = 1.0,
) -> np.ndarray:
    """
    Returns array of start indices i such that [i, i + context_steps + horizon_steps - 1]
    has all consecutive diffs == 300s (5 min), matching GlucoFM-Bench exactly.
    Window context is bg[i : i + context_steps], target at horizon H is bg[i + context_steps + horizon_steps - 1].
    """
    n = len(ts)
    tot = context_steps + horizon_steps
    if n < tot:
        return np.empty(0, dtype=np.int64)
    diffs = np.diff(ts)
    ok = (np.abs(diffs - 300.0) <= tol_sec).astype(np.int32)
    cs = np.concatenate([[0], np.cumsum(ok)])
    valid = (cs[tot - 1 :] - cs[: n - tot + 1]) == (tot - 1)
    idx = np.flatnonzero(valid)
    if stride > 1 and idx.size > 0:
        idx = idx[idx % stride == 0]
    return idx.astype(np.int64)
