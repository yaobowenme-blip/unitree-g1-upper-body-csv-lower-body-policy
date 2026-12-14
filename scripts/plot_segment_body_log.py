#!/usr/bin/env python3
"""Analyze pelvis → waist → torso pose chain from g1_loco_traffic gesture logs.

Signal layers (for PD / Kd tuning):
  1 kHz log       — raw CSV (chain plots only)
  ~500 Hz physics — deduplicated MuJoCo state (qd/tau raw)
  ~50 Hz trend    — zero-phase LPF on physics-rate signals (macro response)

  Default outputs (per gesture segment; filenames include policy tag):
  01_pitch_chain__<policy>.png
  ...
  summary__<policy>.txt
  under plots/<kind>_<segment>__<policy>/

  After a --session run, also refreshes (without large raw dumps):
  checkpoint_summary__<policy>.csv
  checkpoint_joint_summary__<policy>.csv
  (policy-action metrics from real 50 Hz leg_policy updates only)

Example:
  python scripts/plot_segment_body_log.py \\
      --session deploy/robots/g1_loco_traffic/logs/LocoTraffic_2026-09-01_15-37-33_policy_0828_forward \\
      --kind gesture
"""

from __future__ import annotations

import argparse
import re
import textwrap
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

DEFAULT_MOTION_DT = 0.02
DEFAULT_POST_MAX_S = 5.0
POST_STOP_KINDS = frozenset({"walk", "gesture"})
GAP_THRESHOLD_S = 0.03
MARKER_KW = {"color": "0.45", "linestyle": "--", "linewidth": 0.9, "alpha": 0.75}
POST_MARKER_KW = {"color": "0.65", "linestyle": ":", "linewidth": 0.9, "alpha": 0.75}

# Zero-phase LPF: ~50 Hz policy-scale trend at ~500 Hz physics sampling.
DEFAULT_LPF_CUTOFF_HZ = 25.0
FILTER_ORDER = 2
FILTER_TREND_LABEL = "50 Hz trend"
PHYSICS_DEDUP_ATOL = 1e-9

SETTLE_ERR_THRESH_RAD = 0.03
SETTLE_QD_THRESH_RAD_S = 0.1
SETTLE_HOLD_S = 0.5

# Per-figure identity stamp so side-by-side same-metric windows are distinguishable.
_plot_id_tag: ContextVar[str] = ContextVar("plot_id_tag", default="")

WAIST_JOINTS = ("yaw", "roll", "pitch")

LEFT_LEG_SLOTS = (
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
)
RIGHT_LEG_SLOTS = (
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
)
LEG_SLOTS = LEFT_LEG_SLOTS + RIGHT_LEG_SLOTS
PEAK_DETAIL_PRE_S = 0.3
PEAK_DETAIL_POST_S = 0.5
LEG_PEAK_COUNT = 5
PEAK_DELTA_WINDOW_S = 0.10
LEFT_PEAK_COLOR = "#d62728"
RIGHT_PEAK_COLOR = "#2ca02c"
GESTURE_PEAK_LS = "-."
POST_PEAK_LS = "--"
PEAK_LABEL_Y = {"GL": 0.03, "GR": 0.08, "PL": 0.03, "PR": 0.08}

PHYSICS_STEP_ID_COLS = ("physics_step_id", "mj_step", "mj_step_id", "sim_step_id")


@dataclass(frozen=True)
class PeakMarker:
    tag: str
    t: float
    color: str
    linestyle: str
    label_y: float


@dataclass(frozen=True)
class GestureMarkers:
    items: list[tuple[str, float]]
    motion_end_t: float | None = None
    post_end_t: float | None = None
    post_start_t: float | None = None
    gap_s: float = 0.0
    peak_lines: tuple[PeakMarker, ...] = ()


@dataclass
class ProcessedPhysics:
    df: pd.DataFrame
    time_s: pd.Series
    gesture_rows: int
    fs_hz: float
    cutoff_hz: float
    filter_label: str


def load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "step_id" in df.columns:
        df = df.sort_values("step_id").reset_index(drop=True)
    return df


def read_meta_value(session_dir: Path | None, key: str, default: float) -> float:
    if session_dir is None:
        return default
    meta_path = session_dir / "meta.csv"
    if not meta_path.is_file():
        return default
    for line in meta_path.read_text(encoding="utf-8").splitlines()[1:]:
        if "," not in line:
            continue
        k, v = line.split(",", 1)
        if k.strip() == key:
            try:
                return float(v.strip().strip('"'))
            except ValueError:
                break
    return default


def session_dir_from_segment(segment_dir: Path) -> Path | None:
    parent = segment_dir.parent.parent
    if parent.is_dir() and (parent / "meta.csv").is_file():
        return parent
    return None


def merge_segment_tables(
    waist: pd.DataFrame,
    pelvis: pd.DataFrame,
    torso: pd.DataFrame,
    track: pd.DataFrame,
) -> pd.DataFrame:
    if pelvis.empty:
        raise ValueError("pelvis.csv is required")

    df = pelvis.copy()
    for other in (waist, torso, track):
        if other.empty:
            continue
        extra = [c for c in other.columns if c not in df.columns]
        if not extra:
            continue
        df = df.merge(other[["step_id", *extra]], on="step_id", how="inner")
    return df.sort_values("step_id").reset_index(drop=True)


def reconstruct_segments_index(session_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for kind_dir in session_dir.iterdir():
        if not kind_dir.is_dir() or kind_dir.name in {"plots"}:
            continue
        for seg in kind_dir.iterdir():
            if not seg.is_dir():
                continue
            pelvis = seg / "pelvis.csv"
            start_ts = 0.0
            end_ts = 0.0
            n_rows = 0
            if pelvis.is_file() and pelvis.stat().st_size > 0:
                try:
                    p = pd.read_csv(pelvis, usecols=["timestamp"])
                except (ValueError, pd.errors.EmptyDataError):
                    p = pd.DataFrame()
                if not p.empty:
                    ts = pd.to_numeric(p["timestamp"], errors="coerce").dropna()
                    if not ts.empty:
                        start_ts = float(ts.iloc[0])
                        end_ts = float(ts.iloc[-1])
                        n_rows = len(p)
            rows.append(
                {
                    "segment_id": seg.name,
                    "kind": kind_dir.name,
                    "motion_name": "",
                    "start_ts": start_ts,
                    "end_ts": end_ts,
                    "rows": n_rows,
                    "rel_dir": f"{kind_dir.name}/{seg.name}",
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["start_ts", "rel_dir"]).reset_index(drop=True)


def load_segments_index(session_dir: Path) -> pd.DataFrame:
    path = session_dir / "segments_index.csv"
    if path.is_file() and path.stat().st_size > 0:
        try:
            df = pd.read_csv(path)
            if not df.empty:
                return df
        except pd.errors.EmptyDataError:
            pass
    return reconstruct_segments_index(session_dir)


def segment_rel_dir(segment_dir: Path) -> str:
    return f"{segment_dir.parent.name}/{segment_dir.name}"


def load_post_gesture_tables(
    session_dir: Path,
    segment_dir: Path,
    gesture_end_ts: float,
    post_max_s: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load stand-phase data after gesture until walk/next gesture or post_max_s."""
    empty7 = tuple(pd.DataFrame() for _ in range(7))
    deadline = gesture_end_ts + post_max_s
    index = load_segments_index(session_dir)
    if index.empty:
        return empty7

    rel = segment_rel_dir(segment_dir)
    hits = index.index[index["rel_dir"].astype(str) == rel]
    if len(hits) == 0:
        return empty7

    start_idx = int(hits[0]) + 1
    waist_parts: list[pd.DataFrame] = []
    pelvis_parts: list[pd.DataFrame] = []
    torso_parts: list[pd.DataFrame] = []
    track_parts: list[pd.DataFrame] = []
    leg_state_parts: list[pd.DataFrame] = []
    leg_cmd_parts: list[pd.DataFrame] = []
    leg_policy_parts: list[pd.DataFrame] = []

    for j in range(start_idx, len(index)):
        kind = str(index.loc[j, "kind"])
        if kind in POST_STOP_KINDS:
            break

        seg_dir = session_dir / str(index.loc[j, "rel_dir"])
        chunks = (
            load_csv(seg_dir / "waist.csv"),
            load_csv(seg_dir / "pelvis.csv"),
            load_csv(seg_dir / "torso.csv"),
            load_csv(seg_dir / "track.csv"),
            load_csv(seg_dir / "leg_state.csv"),
            load_csv(seg_dir / "leg_cmd.csv"),
            load_csv(seg_dir / "leg_policy.csv"),
        )
        if all(c.empty for c in chunks):
            continue

        reached_deadline = False
        for part_list, chunk in zip(
            (
                waist_parts,
                pelvis_parts,
                torso_parts,
                track_parts,
                leg_state_parts,
                leg_cmd_parts,
                leg_policy_parts,
            ),
            chunks,
        ):
            if chunk.empty or "timestamp" not in chunk.columns:
                continue
            ts = pd.to_numeric(chunk["timestamp"], errors="coerce")
            mask = (ts > gesture_end_ts) & (ts <= deadline)
            part = chunk.loc[mask].copy()
            if not part.empty:
                part_list.append(part)
            if ts.notna().any() and float(ts.max()) >= deadline:
                reached_deadline = True

        if reached_deadline:
            break

    def concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
        if not parts:
            return pd.DataFrame()
        out = pd.concat(parts, ignore_index=True)
        sort_col = "step_id" if "step_id" in out.columns else "timestamp"
        return out.sort_values(sort_col).reset_index(drop=True)

    return (
        concat(waist_parts),
        concat(pelvis_parts),
        concat(torso_parts),
        concat(track_parts),
        concat(leg_state_parts),
        concat(leg_cmd_parts),
        concat(leg_policy_parts),
    )


def append_post_gesture_data(
    session_dir: Path | None,
    segment_dir: Path,
    waist: pd.DataFrame,
    pelvis: pd.DataFrame,
    torso: pd.DataFrame,
    track: pd.DataFrame,
    post_max_s: float,
    leg_state: pd.DataFrame | None = None,
    leg_cmd: pd.DataFrame | None = None,
    leg_policy: pd.DataFrame | None = None,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    int,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    empty = pd.DataFrame()
    if leg_state is None:
        leg_state = empty
    if leg_cmd is None:
        leg_cmd = empty
    if leg_policy is None:
        leg_policy = empty
    if session_dir is None or post_max_s <= 0 or pelvis.empty:
        return waist, pelvis, torso, track, len(pelvis), leg_state, leg_cmd, leg_policy

    gesture_end_ts = float(pd.to_numeric(pelvis["timestamp"], errors="coerce").iloc[-1])
    (
        post_waist,
        post_pelvis,
        post_torso,
        post_track,
        post_leg_state,
        post_leg_cmd,
        post_leg_policy,
    ) = load_post_gesture_tables(
        session_dir, segment_dir, gesture_end_ts, post_max_s
    )
    if post_pelvis.empty and post_leg_state.empty:
        return waist, pelvis, torso, track, len(pelvis), leg_state, leg_cmd, leg_policy

    gesture_rows = len(pelvis)
    waist_out = pd.concat([waist, post_waist], ignore_index=True) if not post_waist.empty else waist
    pelvis_out = pd.concat([pelvis, post_pelvis], ignore_index=True) if not post_pelvis.empty else pelvis
    torso_out = pd.concat([torso, post_torso], ignore_index=True) if not post_torso.empty else torso
    track_out = pd.concat([track, post_track], ignore_index=True) if not post_track.empty else track
    leg_state_out = (
        pd.concat([leg_state, post_leg_state], ignore_index=True)
        if not post_leg_state.empty
        else leg_state
    )
    leg_cmd_out = (
        pd.concat([leg_cmd, post_leg_cmd], ignore_index=True)
        if not post_leg_cmd.empty
        else leg_cmd
    )
    leg_policy_out = (
        pd.concat([leg_policy, post_leg_policy], ignore_index=True)
        if not post_leg_policy.empty
        else leg_policy
    )
    return (
        waist_out,
        pelvis_out,
        torso_out,
        track_out,
        gesture_rows,
        leg_state_out,
        leg_cmd_out,
        leg_policy_out,
    )


def build_plot_time_axis(
    df: pd.DataFrame,
    gesture_rows: int,
) -> tuple[pd.Series, str, float]:
    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    if ts.isna().all():
        raise ValueError("timestamp column is required for plotting")

    gesture_start_ts = float(ts.iloc[0])
    gesture_end_ts = float(ts.iloc[gesture_rows - 1])
    gesture_df = df.iloc[:gesture_rows]

    if "motion_t" in gesture_df.columns and motion_t_is_usable(gesture_df["motion_t"]):
        mt = pd.to_numeric(gesture_df["motion_t"], errors="coerce")
        t0 = float(mt.iloc[0])
        gesture_time = mt - t0
        motion_end_t = float(gesture_time.iloc[-1])
        xlabel = "time (s)"
    else:
        gesture_time = ts.iloc[:gesture_rows] - gesture_start_ts
        motion_end_t = float(gesture_time.iloc[-1])
        xlabel = "time_s (s)"

    if gesture_rows >= len(df):
        out = gesture_time.reset_index(drop=True)
        out.name = xlabel
        return out, xlabel, motion_end_t

    post_ts = ts.iloc[gesture_rows:]
    post_time = motion_end_t + (post_ts - gesture_end_ts)
    out = pd.concat([gesture_time, post_time], ignore_index=True)
    out.name = xlabel
    return out, xlabel, motion_end_t


def motion_t_is_usable(series: pd.Series) -> bool:
    mt = pd.to_numeric(series, errors="coerce").dropna()
    if len(mt) < 2:
        return False
    span = float(mt.max() - mt.min())
    return span > 1e-6 and mt.nunique() > 1


def compute_boundary_gap(df: pd.DataFrame, gesture_rows: int) -> float:
    if gesture_rows >= len(df):
        return 0.0
    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    return float(ts.iloc[gesture_rows] - ts.iloc[gesture_rows - 1])


def physics_state_columns(df: pd.DataFrame) -> list[str]:
    cols: list[str] = []
    for joint in WAIST_JOINTS:
        for suffix in ("_q", "_qd"):
            name = f"waist_{joint}{suffix}"
            if name in df.columns:
                cols.append(name)
    for name in ("pelvis_gyro_x", "pelvis_gyro_y", "pelvis_gyro_z"):
        if name in df.columns:
            cols.append(name)
    return cols


def find_physics_step_id_col(df: pd.DataFrame) -> str | None:
    for col in PHYSICS_STEP_ID_COLS:
        if col in df.columns and pd.to_numeric(df[col], errors="coerce").notna().any():
            return col
    return None


def dedup_physics_block(
    block: pd.DataFrame,
    state_cols: list[str],
    step_id_col: str | None,
) -> pd.DataFrame:
    """Remove duplicate 1 kHz logger samples; keep ~500 Hz physics updates."""
    if block.empty:
        return block.copy()

    if step_id_col is not None:
        out = block.drop_duplicates(subset=[step_id_col], keep="first").reset_index(drop=True)
        return out

    if not state_cols:
        return block.copy()

    values = block[state_cols].to_numpy(dtype=float)
    keep = np.zeros(len(block), dtype=bool)
    keep[0] = True
    for i in range(1, len(block)):
        delta = np.abs(values[i] - values[i - 1])
        keep[i] = bool(np.any(np.isfinite(delta) & (delta > PHYSICS_DEDUP_ATOL)))
    return block.loc[keep].reset_index(drop=True)


def estimate_sample_rate_hz(time_s: pd.Series) -> float:
    dt = pd.to_numeric(time_s, errors="coerce").diff().dropna()
    dt = dt[(dt > 1e-6) & (dt < 0.1)]
    if dt.empty:
        return 500.0
    return float(1.0 / dt.median())


def lowpass_zero_phase(y: np.ndarray, fs_hz: float, cutoff_hz: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    out = np.full_like(y, np.nan, dtype=float)
    if len(y) < max(8, FILTER_ORDER * 6):
        return y.copy()
    valid = np.isfinite(y)
    if valid.sum() < max(8, FILTER_ORDER * 6):
        return y.copy()
    if not valid.all():
        idx = np.arange(len(y))
        y = np.interp(idx, idx[valid], y[valid])
    wn = min(cutoff_hz / (0.5 * fs_hz), 0.99)
    if wn <= 0:
        return y.copy()
    b, a = butter(FILTER_ORDER, wn, btype="low")
    try:
        filtered = filtfilt(b, a, y)
    except ValueError:
        return y.copy()
    if not valid.all():
        filtered[~valid] = np.nan
    return filtered


def filter_series_blocks(
    df: pd.DataFrame,
    time_s: pd.Series,
    col: str,
    fs_hz: float,
    cutoff_hz: float,
) -> pd.Series:
    out = pd.Series(np.nan, index=df.index, dtype=float)
    if col not in df.columns:
        return out
    blocks = split_time_blocks(time_s)
    for start, end in blocks:
        if end - start < 2:
            out.iloc[start:end] = df[col].iloc[start:end]
            continue
        segment = df[col].iloc[start:end].to_numpy(dtype=float)
        out.iloc[start:end] = lowpass_zero_phase(segment, fs_hz, cutoff_hz)
    return out


def split_time_blocks(time_s: pd.Series, gap_threshold: float = GAP_THRESHOLD_S) -> list[tuple[int, int]]:
    if len(time_s) == 0:
        return []
    t = pd.to_numeric(time_s, errors="coerce").to_numpy(dtype=float)
    blocks: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(t)):
        if not np.isfinite(t[i]) or not np.isfinite(t[i - 1]):
            blocks.append((start, i))
            start = i
            continue
        if t[i] - t[i - 1] > gap_threshold:
            blocks.append((start, i))
            start = i
    blocks.append((start, len(t)))
    return blocks


def build_physics_processed(
    df: pd.DataFrame,
    time_s: pd.Series,
    gesture_rows: int,
    cutoff_hz: float = DEFAULT_LPF_CUTOFF_HZ,
) -> ProcessedPhysics:
    state_cols = physics_state_columns(df)
    step_id_col = find_physics_step_id_col(df)

    gesture_block = df.iloc[:gesture_rows]
    post_block = df.iloc[gesture_rows:] if gesture_rows < len(df) else pd.DataFrame()

    phys_gesture = dedup_physics_block(gesture_block, state_cols, step_id_col)
    phys_post = dedup_physics_block(post_block, state_cols, step_id_col)
    parts = [p for p in (phys_gesture, phys_post) if not p.empty]
    df_phys = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    gesture_rows_phys = len(phys_gesture)

    time_by_step = pd.Series(time_s.values, index=df["step_id"].values)
    if df_phys.empty:
        return ProcessedPhysics(
            df=df_phys,
            time_s=pd.Series(dtype=float),
            gesture_rows=0,
            fs_hz=500.0,
            cutoff_hz=cutoff_hz,
            filter_label=make_filter_label(cutoff_hz),
        )

    df_phys = df_phys.copy()
    df_phys["plot_t"] = df_phys["step_id"].map(time_by_step)
    plot_time = df_phys["plot_t"].reset_index(drop=True)
    plot_time.name = time_s.name if hasattr(time_s, "name") else "time (s)"

    fs_hz = estimate_sample_rate_hz(plot_time)

    qd_cols = [f"waist_{j}_qd" for j in WAIST_JOINTS if f"waist_{j}_qd" in df_phys.columns]
    tau_cols = [f"waist_{j}_tau_est" for j in WAIST_JOINTS if f"waist_{j}_tau_est" in df_phys.columns]
    gyro_cols = [c for c in ("pelvis_gyro_x", "pelvis_gyro_y", "pelvis_gyro_z") if c in df_phys.columns]
    filter_cols = qd_cols + tau_cols + gyro_cols

    for col in filter_cols:
        filtered_col = f"{col}_filtered"
        df_phys[filtered_col] = filter_series_blocks(
            df_phys, plot_time, col, fs_hz, cutoff_hz
        )
        df_phys[f"{col}_hf"] = df_phys[col] - df_phys[filtered_col]

    return ProcessedPhysics(
        df=df_phys,
        time_s=plot_time,
        gesture_rows=gesture_rows_phys,
        fs_hz=fs_hz,
        cutoff_hz=cutoff_hz,
        filter_label=make_filter_label(cutoff_hz),
    )


def make_filter_label(cutoff_hz: float) -> str:
    return (
        f"{FILTER_TREND_LABEL} (zero-phase filtfilt, "
        f"order={FILTER_ORDER}, fc={cutoff_hz:g} Hz)"
    )


def plot_series_broken(
    ax: plt.Axes,
    time_s: pd.Series,
    y: pd.Series,
    label: str,
    gesture_rows: int,
    linewidth: float = 1.2,
    **kwargs,
) -> None:
    line, = ax.plot(
        time_s.iloc[:gesture_rows],
        y.iloc[:gesture_rows],
        label=label,
        linewidth=linewidth,
        **kwargs,
    )
    if gesture_rows < len(time_s):
        ax.plot(
            time_s.iloc[gesture_rows:],
            y.iloc[gesture_rows:],
            color=line.get_color(),
            linewidth=linewidth,
            label="_nolegend_",
            **{k: v for k, v in kwargs.items() if k != "label"},
        )


def add_gap_shading(ax: plt.Axes, markers: GestureMarkers) -> None:
    if markers.gap_s > GAP_THRESHOLD_S and markers.post_start_t is not None:
        ax.axvspan(
            markers.motion_end_t,
            markers.post_start_t,
            color="0.88",
            alpha=0.45,
            zorder=0,
        )


def build_markers(
    time_s: pd.Series,
    motion_end_t: float,
    post_end_t: float | None = None,
    post_start_t: float | None = None,
    gap_s: float = 0.0,
    key_frames: list[int] | None = None,
    df_gesture: pd.DataFrame | None = None,
    peak_lines: tuple[PeakMarker, ...] = (),
) -> GestureMarkers:
    items: list[tuple[str, float]] = []
    items.append(("motion start", float(time_s.iloc[0])))
    items.append(("motion end", motion_end_t))
    if post_end_t is not None and post_end_t > motion_end_t + 1e-6:
        items.append(("post end", post_end_t))

    if key_frames and df_gesture is not None and "motion_frame" in df_gesture.columns:
        mf = pd.to_numeric(df_gesture["motion_frame"], errors="coerce")
        gesture_time = time_s.iloc[: len(df_gesture)]
        for frame in key_frames:
            hit = df_gesture.index[mf == frame]
            if len(hit):
                items.append((f"frame {frame}", float(gesture_time.loc[hit[0]])))
    return GestureMarkers(
        items=items,
        motion_end_t=motion_end_t,
        post_end_t=post_end_t,
        post_start_t=post_start_t,
        gap_s=gap_s,
        peak_lines=peak_lines,
    )


def add_markers(ax: plt.Axes, markers: GestureMarkers, draw_labels: bool = False) -> None:
    for i, (label, x) in enumerate(markers.items):
        style = POST_MARKER_KW if label.startswith("post") else MARKER_KW
        ax.axvline(x, **style)
        if draw_labels and i < 3:
            ax.text(
                x,
                0.98,
                label,
                transform=ax.get_xaxis_transform(),
                rotation=90,
                va="top",
                ha="right",
                fontsize=8,
                color="0.35",
            )
    for pk in markers.peak_lines:
        ax.axvline(
            pk.t,
            color=pk.color,
            linestyle=pk.linestyle,
            linewidth=1.0,
            alpha=0.9,
        )
        ax.text(
            pk.t,
            pk.label_y,
            f"{pk.tag} {pk.t:.3f}s",
            transform=ax.get_xaxis_transform(),
            rotation=90,
            va="bottom",
            ha="left",
            fontsize=7,
            color=pk.color,
        )


def policy_name_from_session(session_dir: Path | None) -> str:
    """Extract policy tag from session dir, e.g. policy_0902_forward_15000."""
    if session_dir is None:
        return "unknown_policy"
    name = session_dir.name
    m = re.match(
        r"^LocoTraffic_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_(.+)$",
        name,
    )
    if m:
        return m.group(1)
    m2 = re.search(r"(policy_.+)$", name)
    return m2.group(1) if m2 else name


def with_policy_name(filename: str, policy: str) -> str:
    """Insert policy before suffix: 01_pitch_chain.png -> 01_pitch_chain__policy_xxx.png."""
    if not policy:
        return filename
    p = Path(filename)
    return f"{p.stem}__{policy}{p.suffix}"


def format_plot_id_tag(session_dir: Path | None, segment_label: str) -> str:
    """Short identity: checkpoint | kind/segment | session timestamp."""
    session_name = session_dir.name if session_dir is not None else ""
    stamp = ""
    ckpt = policy_name_from_session(session_dir)
    m = re.match(
        r"^LocoTraffic_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})_(.+)$",
        session_name,
    )
    if m:
        stamp = m.group(1)
    parts = [p for p in (ckpt, segment_label, stamp) if p]
    return " | ".join(parts) if parts else segment_label


def save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tag = _plot_id_tag.get()
    has_sup = fig._suptitle is not None and bool(fig._suptitle.get_text())
    if tag:
        # Below existing suptitle when present; otherwise near the top edge.
        y = 0.905 if has_sup else 0.985
        fig.text(
            0.5,
            y,
            tag,
            ha="center",
            va="top",
            fontsize=8,
            color="0.35",
            transform=fig.transFigure,
            family="DejaVu Sans Mono",
        )
        top = 0.84 if has_sup else 0.93
        fig.tight_layout(rect=[0.0, 0.0, 1.0, top])
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_chain(
    time_s: pd.Series,
    series: dict[str, pd.Series],
    title: str,
    ylabel: str,
    output: Path,
    markers: GestureMarkers,
    gesture_rows: int,
    ref_zero: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(14, 5))
    add_gap_shading(ax, markers)
    for label, y in series.items():
        plot_series_broken(ax, time_s, y, label, gesture_rows, linewidth=1.2)
    if ref_zero:
        ax.axhline(0.0, color="k", linestyle=":", linewidth=0.8, alpha=0.5)
    add_markers(ax, markers)
    ax.set_title(title)
    ax.set_xlabel(time_s.name if hasattr(time_s, "name") and time_s.name else "time (s)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    save_fig(fig, output)


def plot_waist_pd(
    time_s: pd.Series,
    phys: ProcessedPhysics,
    joint: str,
    title: str,
    output: Path,
    markers: GestureMarkers,
    gesture_rows: int,
    xlabel: str,
) -> None:
    df = phys.df
    p = f"waist_{joint}"
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    for ax in axes:
        add_gap_shading(ax, markers)

    plot_series_broken(axes[0], time_s, df[f"{p}_q"], f"{p}_q", gesture_rows)
    plot_series_broken(axes[0], time_s, df[f"{p}_q_des"], f"{p}_q_des", gesture_rows)
    axes[0].set_ylabel("Angle (rad)")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    plot_series_broken(
        axes[1], time_s, df[f"{p}_qd"], f"{p}_qd_raw (~{phys.fs_hz:.0f} Hz)",
        gesture_rows, linewidth=0.9, alpha=0.45,
    )
    plot_series_broken(
        axes[1], time_s, df[f"{p}_qd_filtered"], f"{p}_qd_filtered",
        gesture_rows, linewidth=1.6,
    )
    axes[1].set_ylabel("Velocity (rad/s)")
    axes[1].set_title(phys.filter_label, fontsize=9)
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    plot_series_broken(
        axes[2], time_s, df[f"{p}_tau_est"], f"{p}_tau_est_raw",
        gesture_rows, linewidth=0.9, alpha=0.45,
    )
    plot_series_broken(
        axes[2], time_s, df[f"{p}_tau_est_filtered"], f"{p}_tau_est_filtered",
        gesture_rows, linewidth=1.6,
    )
    plot_series_broken(
        axes[2], time_s, df[f"{p}_tau_cmd"], f"{p}_tau_cmd",
        gesture_rows, linewidth=1.0, linestyle="--",
    )
    axes[2].set_ylabel("Torque (Nm)")
    axes[2].set_xlabel(xlabel)
    axes[2].legend(loc="best")
    axes[2].grid(True, alpha=0.3)

    for ax in axes:
        add_markers(ax, markers)

    fig.suptitle(title)
    save_fig(fig, output)


def plot_pitch_diagnosis(
    time_s: pd.Series,
    df: pd.DataFrame,
    phys: ProcessedPhysics,
    output: Path,
    markers: GestureMarkers,
    gesture_rows: int,
    gesture_rows_phys: int,
    xlabel: str,
) -> None:
    df_phys = phys.df
    time_phys = phys.time_s
    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True)

    for ax in axes:
        add_gap_shading(ax, markers)

    plot_series_broken(axes[0], time_s, df["pelvis_pitch"], "pelvis_pitch", gesture_rows)
    plot_series_broken(axes[0], time_s, df["waist_pitch_q"], "waist_pitch_q", gesture_rows)
    plot_series_broken(axes[0], time_s, df["torso_pitch"], "torso_pitch", gesture_rows)
    axes[0].set_ylabel("Angle (rad)")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    plot_series_broken(axes[1], time_s, df["waist_pitch_q"], "waist_pitch_q", gesture_rows)
    plot_series_broken(axes[1], time_s, df["waist_pitch_q_des"], "waist_pitch_q_des", gesture_rows)
    axes[1].set_ylabel("Angle (rad)")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    plot_series_broken(
        axes[2], time_phys, df_phys["waist_pitch_qd_filtered"],
        "waist_pitch_qd_filtered", gesture_rows_phys, linewidth=1.4,
    )
    plot_series_broken(
        axes[2], time_phys, df_phys["pelvis_gyro_y_filtered"],
        "pelvis_gyro_y_filtered", gesture_rows_phys, linewidth=1.4,
    )
    axes[2].set_ylabel("Angular velocity (rad/s)")
    axes[2].set_title(phys.filter_label, fontsize=9)
    axes[2].legend(loc="best")
    axes[2].grid(True, alpha=0.3)

    plot_series_broken(
        axes[3], time_phys, df_phys["waist_pitch_tau_est_filtered"],
        "waist_pitch_tau_est_filtered", gesture_rows_phys, linewidth=1.4,
    )
    axes[3].set_ylabel("Torque (Nm)")
    axes[3].set_xlabel(xlabel)
    axes[3].legend(loc="best")
    axes[3].grid(True, alpha=0.3)

    for ax in axes:
        add_markers(ax, markers)

    fig.suptitle("Pitch diagnosis (macro / filtered)")
    save_fig(fig, output)


def plot_hf_diagnostics(
    time_s: pd.Series,
    phys: ProcessedPhysics,
    output: Path,
    markers: GestureMarkers,
    gesture_rows: int,
    xlabel: str,
) -> None:
    df = phys.df
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    pairs = (
        ("pitch", "waist_pitch_qd_hf", "waist_pitch_tau_est_hf"),
        ("roll", "waist_roll_qd_hf", "waist_roll_tau_est_hf"),
        ("yaw", "waist_yaw_qd_hf", "waist_yaw_tau_est_hf"),
    )
    for row, (joint, qd_col, tau_col) in enumerate(pairs):
        add_gap_shading(axes[row, 0], markers)
        add_gap_shading(axes[row, 1], markers)
        if qd_col in df.columns:
            plot_series_broken(
                axes[row, 0], time_s, df[qd_col], f"{joint} qd_hf",
                gesture_rows, linewidth=1.0,
            )
        if tau_col in df.columns:
            plot_series_broken(
                axes[row, 1], time_s, df[tau_col], f"{joint} tau_hf",
                gesture_rows, linewidth=1.0,
            )
        axes[row, 0].set_ylabel("rad/s")
        axes[row, 1].set_ylabel("Nm")
        axes[row, 0].grid(True, alpha=0.3)
        axes[row, 1].grid(True, alpha=0.3)
        axes[row, 0].legend(loc="best", fontsize=8)
        axes[row, 1].legend(loc="best", fontsize=8)
        add_markers(axes[row, 0], markers)
        add_markers(axes[row, 1], markers)

    axes[0, 0].set_title("qd_hf = qd_raw − qd_filtered")
    axes[0, 1].set_title("tau_hf = tau_raw − tau_filtered")
    axes[-1, 0].set_xlabel(xlabel)
    axes[-1, 1].set_xlabel(xlabel)
    fig.suptitle(
        f"High-frequency residuals (~{phys.fs_hz:.0f} Hz physics raw; "
        f"{phys.filter_label})"
    )
    save_fig(fig, output)


def plot_optional_quat(
    time_s: pd.Series,
    df: pd.DataFrame,
    prefix: str,
    output: Path,
    markers: GestureMarkers,
    gesture_rows: int,
    xlabel: str,
) -> None:
    cols = [f"{prefix}_quat_w", f"{prefix}_quat_x", f"{prefix}_quat_y", f"{prefix}_quat_z"]
    if not all(c in df.columns for c in cols):
        return
    fig, ax = plt.subplots(figsize=(14, 5))
    add_gap_shading(ax, markers)
    for c in cols:
        plot_series_broken(ax, time_s, df[c], c, gesture_rows, linewidth=1.0)
    add_markers(ax, markers)
    ax.set_title(f"{prefix} quaternion")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("value")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    save_fig(fig, output)


def _rms(series: pd.Series) -> float:
    v = pd.to_numeric(series, errors="coerce").dropna()
    if v.empty:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(v))))


def _std(series: pd.Series) -> float:
    v = pd.to_numeric(series, errors="coerce").dropna()
    if v.empty:
        return float("nan")
    return float(v.std())


def _max_abs(series: pd.Series) -> float:
    v = pd.to_numeric(series, errors="coerce").dropna()
    if v.empty:
        return float("nan")
    return float(np.abs(v).max())


def hf_metrics(df: pd.DataFrame, joint: str) -> dict[str, float]:
    qd_hf_col = f"waist_{joint}_qd_hf"
    tau_hf_col = f"waist_{joint}_tau_est_hf"
    out: dict[str, float] = {}
    if qd_hf_col in df.columns:
        hf = df[qd_hf_col]
        out[f"{joint}_qd_hf_rms"] = _rms(hf)
        out[f"{joint}_qd_hf_std"] = _std(hf)
    if tau_hf_col in df.columns:
        hf = df[tau_hf_col]
        out[f"{joint}_tau_hf_rms"] = _rms(hf)
        out[f"{joint}_tau_hf_std"] = _std(hf)
    return out


def compute_gesture_metrics(df_log: pd.DataFrame, df_phys: pd.DataFrame) -> dict[str, float]:
    pitch_err = df_log["waist_pitch_q"] - df_log["waist_pitch_q_des"]
    roll_err = df_log["waist_roll_q"] - df_log["waist_roll_q_des"]

    metrics: dict[str, float] = {
        "max_abs_pelvis_pitch": _max_abs(df_log["pelvis_pitch"]),
        "max_abs_waist_pitch": _max_abs(df_log["waist_pitch_q"]),
        "max_abs_torso_pitch": _max_abs(df_log["torso_pitch"]),
        "rms_waist_pitch_error": _rms(pitch_err),
        "max_abs_waist_pitch_qd_raw": _max_abs(df_phys["waist_pitch_qd"]),
        "rms_waist_pitch_qd_raw": _rms(df_phys["waist_pitch_qd"]),
        "rms_waist_pitch_qd_filtered": _rms(df_phys["waist_pitch_qd_filtered"]),
        "max_abs_waist_pitch_tau_est": _max_abs(df_phys["waist_pitch_tau_est"]),
        "rms_waist_pitch_tau_ripple": _rms(df_phys["waist_pitch_tau_est_hf"]),
        "max_abs_pelvis_gyro_y": _max_abs(df_log["pelvis_gyro_y"]),
        "max_abs_pelvis_roll": _max_abs(df_log["pelvis_roll"]),
        "max_abs_waist_roll": _max_abs(df_log["waist_roll_q"]),
        "max_abs_torso_roll": _max_abs(df_log["torso_roll"]),
        "rms_waist_roll_error": _rms(roll_err),
        "max_abs_waist_roll_qd_raw": _max_abs(df_phys["waist_roll_qd"]),
        "rms_waist_roll_qd_filtered": _rms(df_phys["waist_roll_qd_filtered"]),
    }
    for joint in WAIST_JOINTS:
        metrics.update(hf_metrics(df_phys, joint))
    return metrics


def compute_post_metrics(
    df_log: pd.DataFrame,
    df_phys: pd.DataFrame,
    time_log: pd.Series,
    time_phys: pd.Series,
    motion_end_t: float,
) -> dict[str, float | str]:
    if df_log.empty or df_phys.empty:
        return {"pitch_settling_time": "not_settled"}

    pitch_err = df_log["waist_pitch_q"] - df_log["waist_pitch_q_des"]
    metrics: dict[str, float | str] = {
        "post_max_abs_waist_pitch": _max_abs(df_log["waist_pitch_q"]),
        "post_rms_waist_pitch": _rms(df_log["waist_pitch_q"]),
        "post_max_abs_torso_pitch": _max_abs(df_log["torso_pitch"]),
        "post_max_abs_waist_pitch_qd_raw": _max_abs(df_phys["waist_pitch_qd"]),
        "post_rms_waist_pitch_qd_filtered": _rms(df_phys["waist_pitch_qd_filtered"]),
        "post_max_abs_waist_pitch_tau_est": _max_abs(df_phys["waist_pitch_tau_est"]),
        "post_tau_ripple_rms": _rms(df_phys["waist_pitch_tau_est_hf"]),
        "pitch_overshoot": compute_pitch_overshoot(pitch_err),
    }
    for joint in WAIST_JOINTS:
        for key, val in hf_metrics(df_phys, joint).items():
            metrics[f"post_{key}"] = val
    metrics["pitch_settling_time"] = compute_settling_time(
        time_log,
        df_log["waist_pitch_q"] - df_log["waist_pitch_q_des"],
        time_phys,
        df_phys["waist_pitch_qd_filtered"],
        motion_end_t,
    )
    return metrics


def compute_pitch_overshoot(pitch_err: pd.Series) -> float:
    err = pd.to_numeric(pitch_err, errors="coerce").dropna()
    if len(err) < 2:
        return float("nan")
    err_end = float(err.iloc[0])
    peak = float(np.nanmax(np.abs(err)))
    return max(0.0, peak - abs(err_end))


def compute_settling_time(
    time_log: pd.Series,
    pitch_err: pd.Series,
    time_phys: pd.Series,
    qd_filtered: pd.Series,
    motion_end_t: float,
) -> float | str:
    if len(time_log) < 2 or len(time_phys) < 2:
        return "not_settled"

    err = np.abs(pd.to_numeric(pitch_err, errors="coerce").to_numpy(dtype=float))
    t_log = pd.to_numeric(time_log, errors="coerce").to_numpy(dtype=float)
    qd_f = np.abs(pd.to_numeric(qd_filtered, errors="coerce").to_numpy(dtype=float))
    t_phys = pd.to_numeric(time_phys, errors="coerce").to_numpy(dtype=float)

    if not (np.isfinite(t_log).sum() >= 2 and np.isfinite(t_phys).sum() >= 2):
        return "not_settled"

    err_on_phys = np.interp(t_phys, t_log, err, left=np.nan, right=np.nan)
    settled = (
        np.isfinite(err_on_phys)
        & np.isfinite(qd_f)
        & (err_on_phys < SETTLE_ERR_THRESH_RAD)
        & (qd_f < SETTLE_QD_THRESH_RAD_S)
    )
    if not settled.any():
        return "not_settled"

    dt_vals = np.diff(t_phys[np.isfinite(t_phys)])
    dt_med = float(np.median(dt_vals)) if len(dt_vals) else 0.002
    hold_samples = max(1, int(round(SETTLE_HOLD_S / max(dt_med, 1e-6))))

    run = 0
    for i, ok in enumerate(settled):
        if ok:
            run += 1
            if run >= hold_samples:
                settle_idx = i - hold_samples + 1
                return float(t_phys[settle_idx] - motion_end_t)
        else:
            run = 0
    return "not_settled"


def _numeric_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


def merge_leg_tables(state: pd.DataFrame, cmd: pd.DataFrame) -> pd.DataFrame:
    if state.empty:
        return pd.DataFrame()
    df = state.copy()
    if not cmd.empty and "step_id" in cmd.columns:
        extra = [c for c in cmd.columns if c not in df.columns]
        if extra:
            df = df.merge(cmd[["step_id", *extra]], on="step_id", how="left")
    return df.sort_values("step_id").reset_index(drop=True)


def slot_norm(df: pd.DataFrame, slots: tuple[str, ...], suffix: str) -> pd.Series:
    cols = _numeric_cols(df, [f"{s}{suffix}" for s in slots])
    if not cols:
        return pd.Series(np.nan, index=df.index, dtype=float)
    arr = df[cols].to_numpy(dtype=float)
    return pd.Series(np.sqrt(np.nansum(np.square(arr), axis=1)), index=df.index)


def attach_plot_time(df: pd.DataFrame, ref_ts: pd.Series, ref_t: pd.Series) -> pd.Series:
    if df.empty or "timestamp" not in df.columns:
        return pd.Series(dtype=float)
    ts = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(dtype=float)
    x = pd.to_numeric(ref_ts, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(ref_t, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return pd.Series(ts, index=df.index)
    return pd.Series(np.interp(ts, x[mask], y[mask]), index=df.index)


def policy_action_rates(policy: pd.DataFrame) -> pd.DataFrame:
    if policy.empty:
        return policy
    out = policy.copy()
    left_idx = [i for i, slot in enumerate(LEG_SLOTS) if slot in LEFT_LEG_SLOTS]
    right_idx = [i for i, slot in enumerate(LEG_SLOTS) if slot in RIGHT_LEG_SLOTS]
    left_cols = [f"action_{i}" for i in left_idx if f"action_{i}" in out.columns]
    right_cols = [f"action_{i}" for i in right_idx if f"action_{i}" in out.columns]
    if left_cols:
        da = out[left_cols].diff().to_numpy(dtype=float)
        out["left_action_rate"] = np.sqrt(np.nansum(np.square(da), axis=1))
        out.loc[out.index[0], "left_action_rate"] = 0.0
    if right_cols:
        da = out[right_cols].diff().to_numpy(dtype=float)
        out["right_action_rate"] = np.sqrt(np.nansum(np.square(da), axis=1))
        out.loc[out.index[0], "right_action_rate"] = 0.0
    return out


def top_qd_peaks(
    time_s: pd.Series,
    y: pd.Series,
    n: int = LEG_PEAK_COUNT,
) -> list[tuple[float, float, int]]:
    t = pd.to_numeric(time_s, errors="coerce").to_numpy(dtype=float)
    v = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
    if len(v) < 8 or not np.isfinite(v).any():
        return []
    finite = np.isfinite(t) & np.isfinite(v)
    if finite.sum() < 8:
        return []
    dt = np.diff(t[finite])
    dt = dt[(dt > 1e-6) & (dt < 0.1)]
    fs = 1.0 / float(np.median(dt)) if len(dt) else 500.0
    distance = max(1, int(0.08 * fs))
    spread = float(np.nanmax(v) - np.nanmedian(v))
    prominence = max(1e-4, 0.15 * spread)
    idx, _ = find_peaks(v, distance=distance, prominence=prominence)
    if len(idx) == 0:
        imax = int(np.nanargmax(v))
        med = float(np.nanmedian(v))
        if np.isfinite(v[imax]) and v[imax] > med * 1.5 + 1e-6:
            idx = np.array([imax])
        else:
            return []
    order = np.argsort(v[idx])[::-1][:n]
    return [(float(t[idx[i]]), float(v[idx[i]]), int(idx[i])) for i in order]


def dominant_joint_at_index(df: pd.DataFrame, idx: int, slots: tuple[str, ...]) -> dict[str, float | str]:
    best_slot = ""
    best_qd = -1.0
    for slot in slots:
        col = f"{slot}_qd"
        if col not in df.columns:
            continue
        qd = abs(float(pd.to_numeric(df[col], errors="coerce").iloc[idx]))
        if np.isfinite(qd) and qd > best_qd:
            best_qd = qd
            best_slot = slot
    out: dict[str, float | str] = {"dominant_joint": best_slot or "unknown"}
    if not best_slot:
        return out
    for key, suffix in (("q", "_q"), ("q_des", "_q_des"), ("qd", "_qd"), ("tau_est", "_tau_est")):
        col = f"{best_slot}{suffix}"
        if col in df.columns:
            out[key] = float(pd.to_numeric(df[col], errors="coerce").iloc[idx])
        else:
            out[key] = float("nan")
    return out


def policy_action_at_time(policy: pd.DataFrame, timestamp: float, action_index: int) -> float:
    if policy.empty or "timestamp" not in policy.columns:
        return float("nan")
    col = f"action_{action_index}"
    if col not in policy.columns:
        return float("nan")
    ts = pd.to_numeric(policy["timestamp"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(ts).any():
        return float("nan")
    i = int(np.nanargmin(np.abs(ts - timestamp)))
    return float(pd.to_numeric(policy[col], errors="coerce").iloc[i])


def load_leg_config(segment_dir: Path) -> pd.DataFrame:
    return load_csv(segment_dir / "leg_config.csv")


def action_index_for_slot(config: pd.DataFrame, slot: str) -> int:
    if config.empty or "slot" not in config.columns:
        for i, name in enumerate(LEG_SLOTS):
            if name == slot:
                return i
        return -1
    hit = config.index[config["slot"].astype(str) == slot]
    if len(hit) == 0:
        return -1
    return int(pd.to_numeric(config.loc[hit[0], "policy_action_index"], errors="coerce"))


def compute_leg_block_metrics(
    df: pd.DataFrame,
    policy: pd.DataFrame,
    config: pd.DataFrame,
    time_s: pd.Series,
) -> dict[str, float | str]:
    if df.empty:
        return {}
    left_qd = slot_norm(df, LEFT_LEG_SLOTS, "_qd")
    right_qd = slot_norm(df, RIGHT_LEG_SLOTS, "_qd")
    left_tau = slot_norm(df, LEFT_LEG_SLOTS, "_tau_est")
    right_tau = slot_norm(df, RIGHT_LEG_SLOTS, "_tau_est")

    qerr_left_cols = []
    qerr_right_cols = []
    for slot in LEFT_LEG_SLOTS:
        q = f"{slot}_q"
        qd = f"{slot}_q_des"
        if q in df.columns and qd in df.columns:
            df[f"{slot}_qerr"] = df[qd] - df[q]
            qerr_left_cols.append(f"{slot}_qerr")
    for slot in RIGHT_LEG_SLOTS:
        q = f"{slot}_q"
        qd = f"{slot}_q_des"
        if q in df.columns and qd in df.columns:
            df[f"{slot}_qerr"] = df[qd] - df[q]
            qerr_right_cols.append(f"{slot}_qerr")
    left_qerr = (
        pd.Series(np.sqrt(np.nansum(np.square(df[qerr_left_cols].to_numpy(dtype=float)), axis=1)), index=df.index)
        if qerr_left_cols
        else pd.Series(np.nan, index=df.index)
    )
    right_qerr = (
        pd.Series(np.sqrt(np.nansum(np.square(df[qerr_right_cols].to_numpy(dtype=float)), axis=1)), index=df.index)
        if qerr_right_cols
        else pd.Series(np.nan, index=df.index)
    )

    pol = policy_action_rates(policy)
    max_left_rate = _max_abs(pol["left_action_rate"]) if "left_action_rate" in pol.columns else float("nan")
    max_right_rate = _max_abs(pol["right_action_rate"]) if "right_action_rate" in pol.columns else float("nan")

    left_peaks = top_qd_peaks(time_s, left_qd)
    right_peaks = top_qd_peaks(time_s, right_qd)

    def peak_summary(peaks: list[tuple[float, float, int]], slots: tuple[str, ...], side: str):
        if not peaks:
            return {
                f"{side}_leg_peak_time": float("nan"),
                f"dominant_{side}_joint_at_peak": "",
            }, []
        t, height, idx = peaks[0]
        detail = dominant_joint_at_index(df, idx, slots)
        slot = str(detail.get("dominant_joint", ""))
        act_i = action_index_for_slot(config, slot)
        ts = float(pd.to_numeric(df["timestamp"], errors="coerce").iloc[idx]) if "timestamp" in df.columns else float("nan")
        action = policy_action_at_time(policy, ts, act_i) if act_i >= 0 else float("nan")
        metrics = {
            f"{side}_leg_peak_time": t,
            f"dominant_{side}_joint_at_peak": slot,
            f"{side}_peak_qd": float(detail.get("qd", float("nan"))),
            f"{side}_peak_q": float(detail.get("q", float("nan"))),
            f"{side}_peak_q_des": float(detail.get("q_des", float("nan"))),
            f"{side}_peak_tau_est": float(detail.get("tau_est", float("nan"))),
            f"{side}_peak_action": action,
        }
        return metrics, peaks

    left_m, left_peaks = peak_summary(left_peaks, LEFT_LEG_SLOTS, "left")
    right_m, right_peaks = peak_summary(right_peaks, RIGHT_LEG_SLOTS, "right")

    metrics: dict[str, float | str] = {
        "max_left_leg_qd_norm": _max_abs(left_qd),
        "max_right_leg_qd_norm": _max_abs(right_qd),
        "rms_left_leg_qd_norm": _rms(left_qd),
        "rms_right_leg_qd_norm": _rms(right_qd),
        "max_left_action_rate": max_left_rate,
        "max_right_action_rate": max_right_rate,
        "max_left_leg_qerr_norm": _max_abs(left_qerr),
        "max_right_leg_qerr_norm": _max_abs(right_qerr),
        "max_left_leg_tau_norm": _max_abs(left_tau),
        "max_right_leg_tau_norm": _max_abs(right_tau),
    }
    metrics.update(left_m)
    metrics.update(right_m)
    metrics["_left_peaks"] = left_peaks  # type: ignore[assignment]
    metrics["_right_peaks"] = right_peaks  # type: ignore[assignment]
    df["left_leg_qd_norm"] = left_qd
    df["right_leg_qd_norm"] = right_qd
    df["left_leg_qerr_norm"] = left_qerr
    df["right_leg_qerr_norm"] = right_qerr
    df["left_leg_tau_norm"] = left_tau
    df["right_leg_tau_norm"] = right_tau
    return metrics


def format_leg_peaks(peaks: list[tuple[float, float, int]], side: str) -> list[str]:
    if not peaks:
        return [f"(no {side} qd_norm peaks)"]
    lines = []
    for i, (t, h, _) in enumerate(peaks, start=1):
        lines.append(f"{side}_peak_{i}: t={t:.4g}s  qd_norm={h:.6g}")
    return lines


def make_peak_marker(tag: str, t: float, side: str, phase: str) -> PeakMarker:
    return PeakMarker(
        tag=tag,
        t=t,
        color=LEFT_PEAK_COLOR if side == "left" else RIGHT_PEAK_COLOR,
        linestyle=GESTURE_PEAK_LS if phase == "gesture" else POST_PEAK_LS,
        label_y=PEAK_LABEL_Y[tag],
    )


def _nearest_index(time_s: pd.Series | np.ndarray, t: float) -> int:
    arr = pd.to_numeric(pd.Series(time_s), errors="coerce").to_numpy(dtype=float)
    return int(np.nanargmin(np.abs(arr - t)))


def policy_zoh_at(policy: pd.DataFrame, policy_time: pd.Series, action_index: int, t: float) -> float:
    col = f"action_{action_index}"
    if policy.empty or col not in policy.columns or policy_time.empty:
        return float("nan")
    pt = pd.to_numeric(policy_time, errors="coerce").to_numpy(dtype=float)
    a = pd.to_numeric(policy[col], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(pt) & np.isfinite(a)
    if not ok.any():
        return float("nan")
    pt = pt[ok]
    a = a[ok]
    order = np.argsort(pt)
    pt = pt[order]
    a = a[order]
    i = int(np.searchsorted(pt, t, side="right") - 1)
    if i < 0:
        return float(a[0])
    return float(a[i])


def peak_causal_deltas(
    df: pd.DataFrame,
    time_s: pd.Series,
    policy: pd.DataFrame,
    policy_time: pd.Series,
    config: pd.DataFrame,
    peak_t: float,
    peak_idx: int,
    slot: str,
) -> dict[str, float]:
    t0 = peak_t - PEAK_DELTA_WINDOW_S
    i0 = _nearest_index(time_s, t0)
    ip = int(peak_idx)

    def delta(col: str) -> float:
        if col not in df.columns:
            return float("nan")
        y = pd.to_numeric(df[col], errors="coerce")
        return float(y.iloc[ip] - y.iloc[i0])

    act_i = action_index_for_slot(config, slot)
    a_peak = policy_zoh_at(policy, policy_time, act_i, peak_t) if act_i >= 0 else float("nan")
    a_before = policy_zoh_at(policy, policy_time, act_i, t0) if act_i >= 0 else float("nan")
    return {
        "action_delta_before_peak": a_peak - a_before,
        "q_des_delta_before_peak": delta(f"{slot}_q_des"),
        "q_delta_at_peak": delta(f"{slot}_q"),
        "tau_delta_at_peak": delta(f"{slot}_tau_est"),
    }


def plot_leg_response(
    time_s: pd.Series,
    df: pd.DataFrame,
    policy: pd.DataFrame,
    policy_time: pd.Series,
    output: Path,
    markers: GestureMarkers,
    gesture_rows: int,
    xlabel: str,
) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
    for ax in axes:
        add_gap_shading(ax, markers)

    plot_series_broken(axes[0], time_s, df["left_leg_qd_norm"], "left_leg_qd_norm", gesture_rows)
    plot_series_broken(axes[0], time_s, df["right_leg_qd_norm"], "right_leg_qd_norm", gesture_rows)
    axes[0].set_ylabel("qd norm (rad/s)")
    axes[0].set_title("Leg motion")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    if not policy.empty and "left_action_rate" in policy.columns:
        axes[1].plot(policy_time, policy["left_action_rate"], label="left_action_rate", linewidth=1.2)
        axes[1].plot(policy_time, policy["right_action_rate"], label="right_action_rate", linewidth=1.2)
    axes[1].set_ylabel("Δa norm")
    axes[1].set_title("Policy action rate (50 Hz updates)")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    plot_series_broken(axes[2], time_s, df["left_leg_qerr_norm"], "left_leg_qerr_norm", gesture_rows)
    plot_series_broken(axes[2], time_s, df["right_leg_qerr_norm"], "right_leg_qerr_norm", gesture_rows)
    axes[2].set_ylabel("qerr norm (rad)")
    axes[2].legend(loc="best")
    axes[2].grid(True, alpha=0.3)

    plot_series_broken(axes[3], time_s, df["left_leg_tau_norm"], "left_leg_tau_norm", gesture_rows)
    plot_series_broken(axes[3], time_s, df["right_leg_tau_norm"], "right_leg_tau_norm", gesture_rows)
    axes[3].set_ylabel("tau_est norm (Nm)")
    axes[3].set_xlabel(xlabel)
    axes[3].legend(loc="best")
    axes[3].grid(True, alpha=0.3)

    for ax in axes:
        add_markers(ax, markers)
    fig.suptitle("Leg response diagnostics")
    save_fig(fig, output)


def plot_leg_peak_detail(
    time_s: pd.Series,
    df: pd.DataFrame,
    slots: tuple[str, ...],
    peak_t: float,
    side: str,
    phase: str,
    output: Path,
    xlabel: str,
    policy: pd.DataFrame,
    policy_time: pd.Series,
    config: pd.DataFrame,
    dominant_joint: str,
    qd_norm: float,
) -> bool:
    t = pd.to_numeric(time_s, errors="coerce").to_numpy(dtype=float)
    t0 = peak_t - PEAK_DETAIL_PRE_S
    t1 = peak_t + PEAK_DETAIL_POST_S
    mask = (t >= t0) & (t <= t1) & np.isfinite(t)
    if mask.sum() < 4:
        return False
    tw = t[mask]
    fig, axes = plt.subplots(5, 1, figsize=(14, 13), sharex=True)

    for slot in slots:
        thick = slot == dominant_joint
        lw = 2.2 if thick else 1.0
        z = 4 if thick else 2
        if f"{slot}_q" in df.columns:
            axes[0].plot(tw, df[f"{slot}_q"].to_numpy()[mask], label=slot, linewidth=lw, zorder=z)
        if f"{slot}_q_des" in df.columns:
            axes[1].plot(tw, df[f"{slot}_q_des"].to_numpy()[mask], label=slot, linewidth=lw, zorder=z)
        if f"{slot}_qd" in df.columns:
            axes[3].plot(tw, df[f"{slot}_qd"].to_numpy()[mask], label=slot, linewidth=lw, zorder=z)
        if f"{slot}_tau_est" in df.columns:
            axes[4].plot(tw, df[f"{slot}_tau_est"].to_numpy()[mask], label=slot, linewidth=lw, zorder=z)
        act_i = action_index_for_slot(config, slot)
        col = f"action_{act_i}"
        if act_i >= 0 and not policy.empty and col in policy.columns and not policy_time.empty:
            pt = pd.to_numeric(policy_time, errors="coerce").to_numpy(dtype=float)
            pa = pd.to_numeric(policy[col], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(pt) & np.isfinite(pa)
            if ok.any():
                pt = pt[ok]
                pa = pa[ok]
                order = np.argsort(pt)
                pt = pt[order]
                pa = pa[order]
                keep = (pt >= t0) & (pt <= t1)
                before = np.where(pt < t0)[0]
                if len(before):
                    keep[before[-1]] = True
                if keep.any():
                    axes[2].plot(
                        pt[keep],
                        pa[keep],
                        drawstyle="steps-post",
                        label=slot,
                        linewidth=lw,
                        zorder=z,
                    )

    for ax in axes:
        ax.axvline(peak_t, color="k", linestyle="--", linewidth=1.1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=7, ncol=2)

    axes[0].set_ylabel("q (rad)")
    axes[1].set_ylabel("q_des (rad)")
    axes[2].set_ylabel("policy action")
    axes[2].set_title("raw policy action (50 Hz, zero-order hold)")
    axes[3].set_ylabel("qd (rad/s)")
    axes[4].set_ylabel("tau_est (Nm)")
    axes[4].set_xlabel(xlabel)
    fig.suptitle(
        f"{side.capitalize()} leg {phase} peak @ {peak_t:.3f} s\n"
        f"qd_norm={qd_norm:.3f} rad/s, dominant_joint={dominant_joint}"
    )
    save_fig(fig, output)
    return True


def peak_is_clear(peaks: list[tuple[float, float, int]], y: pd.Series) -> bool:
    if not peaks:
        return False
    med = float(np.nanmedian(pd.to_numeric(y, errors="coerce")))
    return peaks[0][1] > med * 1.25 + 1e-4


def format_summary(
    segment_label: str,
    time_source: str,
    motion_end_t: float,
    plot_end_t: float,
    gesture_rows: int,
    total_rows: int,
    gesture_rows_phys: int,
    total_rows_phys: int,
    gap_s: float,
    phys: ProcessedPhysics,
    gesture_metrics: dict[str, float],
    post_metrics: dict[str, float | str],
    post_start_t: float | None = None,
    leg_gesture: dict[str, float | str] | None = None,
    leg_post: dict[str, float | str] | None = None,
    leg_peak_lines: list[str] | None = None,
    leg_causality_lines: list[str] | None = None,
) -> str:
    lines = [
        f"segment: {segment_label}",
        f"time_axis: {time_source}",
        f"motion_end_t: {motion_end_t:.6g}",
        f"plot_end_t: {plot_end_t:.6g}",
        f"gesture_rows_1khz: {gesture_rows}",
        f"total_rows_1khz: {total_rows}",
        f"gesture_rows_physics: {gesture_rows_phys}",
        f"total_rows_physics: {total_rows_phys}",
        f"physics_sample_rate_hz: {phys.fs_hz:.3g}",
        f"filter: {phys.filter_label}",
        f"gesture_post_gap_s: {gap_s:.6g}",
    ]
    if post_start_t is not None:
        lines.append(f"post_start_t: {post_start_t:.6g}")
    lines.append("")
    lines.append("[gesture]")
    for key, value in gesture_metrics.items():
        lines.append(f"{key}: {value:.6g}")
    lines.append("")
    lines.append("[post]")
    if post_metrics:
        for key, value in post_metrics.items():
            if isinstance(value, str):
                lines.append(f"{key}: {value}")
            else:
                lines.append(f"{key}: {value:.6g}")
    else:
        lines.append("(no post window)")
    if leg_gesture is not None:
        lines.append("")
        lines.append("[leg_gesture]")
        for key, value in leg_gesture.items():
            if key.startswith("_"):
                continue
            if isinstance(value, str):
                lines.append(f"{key}: {value}")
            else:
                lines.append(f"{key}: {value:.6g}")
        if leg_peak_lines:
            lines.append("")
            lines.append("[leg_peaks]")
            lines.extend(leg_peak_lines)
        lines.append("")
        lines.append("[leg_post]")
        if leg_post:
            for key, value in leg_post.items():
                if key.startswith("_"):
                    continue
                if isinstance(value, str):
                    lines.append(f"{key}: {value}")
                else:
                    lines.append(f"{key}: {value:.6g}")
        else:
            lines.append("(no post window)")
        if leg_causality_lines:
            lines.append("")
            lines.append("[leg_peak_causality]")
            lines.append("window: peak_time - 0.10 s → peak_time")
            lines.append("action_delta uses 50 Hz policy ZOH samples")
            lines.extend(leg_causality_lines)
    return "\n".join(lines) + "\n"


def analyze_segment(
    segment_dir: Path,
    output_dir: Path,
    session_dir: Path | None,
    key_frames: list[int] | None,
    plot_quat: bool,
    plot_pelvis_gyro_xyz: bool,
    post_max_s: float,
    lpf_cutoff_hz: float,
) -> list[Path]:
    segment_name = segment_dir.name
    kind = segment_dir.parent.name
    segment_label = f"{kind}/{segment_name}"
    policy_tag = policy_name_from_session(session_dir)
    out_dir = output_dir / f"{kind}_{segment_name}__{policy_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    id_token = _plot_id_tag.set(format_plot_id_tag(session_dir, segment_label))
    try:
        return _analyze_segment_impl(
            segment_dir,
            output_dir,
            session_dir,
            key_frames,
            plot_quat,
            plot_pelvis_gyro_xyz,
            post_max_s,
            lpf_cutoff_hz,
            segment_label,
            out_dir,
            policy_tag,
        )
    finally:
        _plot_id_tag.reset(id_token)


def _analyze_segment_impl(
    segment_dir: Path,
    output_dir: Path,
    session_dir: Path | None,
    key_frames: list[int] | None,
    plot_quat: bool,
    plot_pelvis_gyro_xyz: bool,
    post_max_s: float,
    lpf_cutoff_hz: float,
    segment_label: str,
    out_dir: Path,
    policy_tag: str,
) -> list[Path]:
    def op(name: str) -> Path:
        return out_dir / with_policy_name(name, policy_tag)

    waist = load_csv(segment_dir / "waist.csv")
    pelvis = load_csv(segment_dir / "pelvis.csv")
    torso = load_csv(segment_dir / "torso.csv")
    track = load_csv(segment_dir / "track.csv")
    leg_state = load_csv(segment_dir / "leg_state.csv")
    leg_cmd = load_csv(segment_dir / "leg_cmd.csv")
    leg_policy = load_csv(segment_dir / "leg_policy.csv")
    leg_config = load_leg_config(segment_dir)

    (
        waist,
        pelvis,
        torso,
        track,
        gesture_rows,
        leg_state,
        leg_cmd,
        leg_policy,
    ) = append_post_gesture_data(
        session_dir, segment_dir, waist, pelvis, torso, track, post_max_s,
        leg_state, leg_cmd, leg_policy,
    )

    if torso.empty:
        raise ValueError(f"{segment_dir}: torso.csv is required for chain analysis")

    df = merge_segment_tables(waist, pelvis, torso, track)
    for col in df.columns:
        if col not in {"phase", "segment_id", "fsm_state", "motion_name", "vel_cmd_source", "torso_src"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if df.empty:
        print(f"[skip] {segment_dir}: merged table empty")
        return []
    # Inner-merge can shorten df vs pelvis-based gesture_rows (e.g. short torso.csv).
    if gesture_rows > len(df):
        print(
            f"[warn] {segment_dir}: clamp gesture_rows {gesture_rows} -> {len(df)} "
            f"(merged shorter than pelvis)"
        )
        gesture_rows = len(df)
    if gesture_rows <= 0:
        print(f"[skip] {segment_dir}: gesture_rows=0")
        return []

    time_s, xlabel, motion_end_t = build_plot_time_axis(df, gesture_rows)
    post_end_t = float(time_s.iloc[-1]) if len(time_s) > gesture_rows else None
    post_start_t = float(time_s.iloc[gesture_rows]) if len(time_s) > gesture_rows else None
    gap_s = compute_boundary_gap(df, gesture_rows)
    df_gesture = df.iloc[:gesture_rows].copy()

    df_leg = merge_leg_tables(leg_state, leg_cmd)
    policy = policy_action_rates(leg_policy)
    leg_time = attach_plot_time(df_leg, df["timestamp"], time_s) if not df_leg.empty else pd.Series(dtype=float)
    policy_time = attach_plot_time(policy, df["timestamp"], time_s) if not policy.empty else pd.Series(dtype=float)
    last_g_ts = float(pd.to_numeric(df["timestamp"], errors="coerce").iloc[gesture_rows - 1])

    leg_gesture_metrics: dict[str, float | str] = {}
    leg_post_metrics: dict[str, float | str] = {}
    peak_lines: list[PeakMarker] = []
    peak_text_lines: list[str] = []
    causality_lines: list[str] = []
    left_peaks_g: list[tuple[float, float, int]] = []
    right_peaks_g: list[tuple[float, float, int]] = []
    left_peaks_p: list[tuple[float, float, int]] = []
    right_peaks_p: list[tuple[float, float, int]] = []
    leg_g_rows = 0

    if not df_leg.empty:
        for col in df_leg.columns:
            if col not in {"phase", "segment_id"}:
                df_leg[col] = pd.to_numeric(df_leg[col], errors="coerce")
        ts_leg = pd.to_numeric(df_leg["timestamp"], errors="coerce")
        g_mask = ts_leg <= last_g_ts + 1e-4
        leg_g_rows = int(g_mask.sum())
        pol_g = pd.DataFrame()
        pol_p = pd.DataFrame()
        if not policy.empty and "timestamp" in policy.columns:
            ts_p = pd.to_numeric(policy["timestamp"], errors="coerce")
            pol_g = policy.loc[ts_p <= last_g_ts + 1e-4].copy()
            pol_p = policy.loc[ts_p > last_g_ts + 1e-4].copy()

        df_leg_g = df_leg.loc[g_mask].copy()
        df_leg_p = df_leg.loc[~g_mask].copy()
        t_g = leg_time.loc[g_mask].reset_index(drop=True)
        t_p = leg_time.loc[~g_mask].reset_index(drop=True)
        df_leg_g = df_leg_g.reset_index(drop=True)
        df_leg_p = df_leg_p.reset_index(drop=True)

        # Fill derived columns on the full table for plotting, then copy metrics.
        _ = compute_leg_block_metrics(df_leg, policy, leg_config, leg_time)
        leg_gesture_metrics = compute_leg_block_metrics(df_leg_g, pol_g, leg_config, t_g)
        left_peaks_g = list(leg_gesture_metrics.pop("_left_peaks", []) or [])
        right_peaks_g = list(leg_gesture_metrics.pop("_right_peaks", []) or [])
        if not df_leg_p.empty:
            leg_post_metrics = compute_leg_block_metrics(df_leg_p, pol_p, leg_config, t_p)
            left_peaks_p = list(leg_post_metrics.pop("_left_peaks", []) or [])
            right_peaks_p = list(leg_post_metrics.pop("_right_peaks", []) or [])

        peak_text_lines.append("gesture left qd_norm peaks:")
        peak_text_lines.extend(format_leg_peaks(left_peaks_g, "left"))
        peak_text_lines.append("gesture right qd_norm peaks:")
        peak_text_lines.extend(format_leg_peaks(right_peaks_g, "right"))
        peak_text_lines.append("post left qd_norm peaks:")
        peak_text_lines.extend(format_leg_peaks(left_peaks_p, "left"))
        peak_text_lines.append("post right qd_norm peaks:")
        peak_text_lines.extend(format_leg_peaks(right_peaks_p, "right"))

        max_peaks = [
            ("GL", "gesture", "left", left_peaks_g, LEFT_LEG_SLOTS, df_leg_g, t_g, pol_g),
            ("GR", "gesture", "right", right_peaks_g, RIGHT_LEG_SLOTS, df_leg_g, t_g, pol_g),
            ("PL", "post", "left", left_peaks_p, LEFT_LEG_SLOTS, df_leg_p, t_p, pol_p),
            ("PR", "post", "right", right_peaks_p, RIGHT_LEG_SLOTS, df_leg_p, t_p, pol_p),
        ]
        for tag, phase, side, peaks, slots, df_blk, t_blk, pol_blk in max_peaks:
            if not peaks or df_blk.empty:
                continue
            peak_t, qd_norm, peak_idx = peaks[0]
            peak_lines.append(make_peak_marker(tag, peak_t, side, phase))
            detail = dominant_joint_at_index(df_blk, peak_idx, slots)
            slot = str(detail.get("dominant_joint", ""))
            pol_time_blk = attach_plot_time(pol_blk, df["timestamp"], time_s) if not pol_blk.empty else pd.Series(dtype=float)
            deltas = peak_causal_deltas(
                df_blk, t_blk, pol_blk, pol_time_blk, leg_config, peak_t, peak_idx, slot
            )
            causality_lines.append(
                f"{tag}: t={peak_t:.6g}s  side={side}  phase={phase}  "
                f"qd_norm={qd_norm:.6g}  dominant_joint={slot}"
            )
            causality_lines.append(
                f"{tag}_action_delta_before_peak: {deltas['action_delta_before_peak']:.6g}"
            )
            causality_lines.append(
                f"{tag}_q_des_delta_before_peak: {deltas['q_des_delta_before_peak']:.6g}"
            )
            causality_lines.append(
                f"{tag}_q_delta_at_peak: {deltas['q_delta_at_peak']:.6g}"
            )
            causality_lines.append(
                f"{tag}_tau_delta_at_peak: {deltas['tau_delta_at_peak']:.6g}"
            )

    markers = build_markers(
        time_s,
        motion_end_t,
        post_end_t,
        post_start_t,
        gap_s,
        key_frames,
        df_gesture,
        peak_lines=tuple(peak_lines),
    )

    phys = build_physics_processed(df, time_s, gesture_rows, lpf_cutoff_hz)
    time_phys = phys.time_s
    gesture_rows_phys = phys.gesture_rows

    # Attach plot time to post log slice for settling-time helper
    if gesture_rows < len(df):
        df_post = df.iloc[gesture_rows:].copy()
        time_post = time_s.iloc[gesture_rows:].reset_index(drop=True)
        df_post["plot_t"] = time_post.values
        df_phys_post = phys.df.iloc[gesture_rows_phys:].copy() if gesture_rows_phys < len(phys.df) else pd.DataFrame()
        time_phys_post = time_phys.iloc[gesture_rows_phys:].reset_index(drop=True) if gesture_rows_phys < len(time_phys) else pd.Series(dtype=float)
    else:
        df_post = pd.DataFrame()
        df_phys_post = pd.DataFrame()
        time_phys_post = pd.Series(dtype=float)

    pelvis_yaw_rel = df["pelvis_yaw"] - float(df["pelvis_yaw"].iloc[0])
    torso_yaw_rel = df["torso_yaw"] - float(df["torso_yaw"].iloc[0])

    saved: list[Path] = []

    specs = [
        (
            "01_pitch_chain.png",
            lambda: plot_chain(
                time_s,
                {
                    "pelvis_pitch": df["pelvis_pitch"],
                    "waist_pitch_q": df["waist_pitch_q"],
                    "torso_pitch": df["torso_pitch"],
                },
                "Pitch chain: pelvis → waist → torso",
                "Angle (rad)",
                op("01_pitch_chain.png"),
                markers,
                gesture_rows,
                ref_zero=True,
            ),
        ),
        (
            "02_roll_chain.png",
            lambda: plot_chain(
                time_s,
                {
                    "pelvis_roll": df["pelvis_roll"],
                    "waist_roll_q": df["waist_roll_q"],
                    "torso_roll": df["torso_roll"],
                },
                "Roll chain: pelvis → waist → torso",
                "Angle (rad)",
                op("02_roll_chain.png"),
                markers,
                gesture_rows,
            ),
        ),
        (
            "03_yaw_chain.png",
            lambda: plot_chain(
                time_s,
                {
                    "pelvis_yaw_rel": pelvis_yaw_rel,
                    "waist_yaw_q": df["waist_yaw_q"],
                    "torso_yaw_rel": torso_yaw_rel,
                },
                "Yaw response: pelvis → waist → torso",
                "Angle (rad)",
                op("03_yaw_chain.png"),
                markers,
                gesture_rows,
            ),
        ),
        (
            "04_waist_pitch_pd.png",
            lambda: plot_waist_pd(
                time_phys, phys, "pitch",
                f"Waist pitch PD (~{phys.fs_hz:.0f} Hz physics raw + filtered)",
                op("04_waist_pitch_pd.png"),
                markers, gesture_rows_phys, xlabel,
            ),
        ),
        (
            "05_waist_roll_pd.png",
            lambda: plot_waist_pd(
                time_phys, phys, "roll",
                f"Waist roll PD (~{phys.fs_hz:.0f} Hz physics raw + filtered)",
                op("05_waist_roll_pd.png"),
                markers, gesture_rows_phys, xlabel,
            ),
        ),
        (
            "06_waist_yaw_pd.png",
            lambda: plot_waist_pd(
                time_phys, phys, "yaw",
                f"Waist yaw PD (~{phys.fs_hz:.0f} Hz physics raw + filtered)",
                op("06_waist_yaw_pd.png"),
                markers, gesture_rows_phys, xlabel,
            ),
        ),
        (
            "07_pelvis_pitch_rate.png",
            lambda: plot_chain(
                time_s,
                {"pelvis_gyro_y": df["pelvis_gyro_y"]},
                "Pelvis pitch rate (1 kHz log)",
                "Angular velocity (rad/s)",
                op("07_pelvis_pitch_rate.png"),
                markers,
                gesture_rows,
            ),
        ),
        (
            "08_pitch_diagnosis.png",
            lambda: plot_pitch_diagnosis(
                time_s, df, phys,
                op("08_pitch_diagnosis.png"),
                markers, gesture_rows, gesture_rows_phys, xlabel,
            ),
        ),
        (
            "09_hf_diagnostics.png",
            lambda: plot_hf_diagnostics(
                time_phys, phys,
                op("09_hf_diagnostics.png"),
                markers, gesture_rows_phys, xlabel,
            ),
        ),
    ]

    for name, fn in specs:
        fn()
        path = op(name)
        saved.append(path)
        print(f"[ok] {path}")

    if plot_pelvis_gyro_xyz:
        path = op("pelvis_gyro_xyz.png")
        plot_chain(
            time_s,
            {
                "pelvis_gyro_x": df["pelvis_gyro_x"],
                "pelvis_gyro_y": df["pelvis_gyro_y"],
                "pelvis_gyro_z": df["pelvis_gyro_z"],
            },
            "Pelvis angular velocity (xyz)",
            "Angular velocity (rad/s)",
            path,
            markers,
            gesture_rows,
        )
        saved.append(path)
        print(f"[ok] {path}")

    if plot_quat:
        for prefix in ("pelvis", "torso"):
            path = op(f"{prefix}_quat.png")
            plot_optional_quat(time_s, df, prefix, path, markers, gesture_rows, xlabel)
            if path.exists():
                saved.append(path)
                print(f"[ok] {path}")

    if not df_leg.empty and "left_leg_qd_norm" in df_leg.columns:
        path = op("10_leg_response.png")
        plot_leg_response(
            leg_time.reset_index(drop=True),
            df_leg.reset_index(drop=True),
            policy.reset_index(drop=True) if not policy.empty else policy,
            policy_time.reset_index(drop=True) if not policy_time.empty else policy_time,
            path,
            markers,
            leg_g_rows,
            xlabel,
        )
        saved.append(path)
        print(f"[ok] {path}")

        for stale in ("11_left_leg_peak_detail.png", "12_right_leg_peak_detail.png"):
            old = out_dir / stale
            if old.exists():
                old.unlink()

        detail_specs = [
            (
                "11_left_leg_gesture_peak_detail.png",
                left_peaks_g,
                LEFT_LEG_SLOTS,
                "left",
                "gesture",
                str(leg_gesture_metrics.get("dominant_left_joint_at_peak", "")),
            ),
            (
                "12_right_leg_gesture_peak_detail.png",
                right_peaks_g,
                RIGHT_LEG_SLOTS,
                "right",
                "gesture",
                str(leg_gesture_metrics.get("dominant_right_joint_at_peak", "")),
            ),
            (
                "13_left_leg_post_peak_detail.png",
                left_peaks_p,
                LEFT_LEG_SLOTS,
                "left",
                "post",
                str(leg_post_metrics.get("dominant_left_joint_at_peak", "")),
            ),
            (
                "14_right_leg_post_peak_detail.png",
                right_peaks_p,
                RIGHT_LEG_SLOTS,
                "right",
                "post",
                str(leg_post_metrics.get("dominant_right_joint_at_peak", "")),
            ),
        ]
        lt = leg_time.reset_index(drop=True)
        ld = df_leg.reset_index(drop=True)
        pol = policy.reset_index(drop=True) if not policy.empty else policy
        pt = policy_time.reset_index(drop=True) if not policy_time.empty else policy_time
        for name, peaks, slots, side, phase, dominant in detail_specs:
            if not peaks:
                continue
            peak_t, qd_norm, _ = peaks[0]
            path = op(name)
            if plot_leg_peak_detail(
                lt,
                ld,
                slots,
                peak_t,
                side,
                phase,
                path,
                xlabel,
                pol,
                pt,
                leg_config,
                dominant,
                float(qd_norm),
            ):
                saved.append(path)
                print(f"[ok] {path}")

    df_phys_gesture = phys.df.iloc[:gesture_rows_phys]
    gesture_metrics = compute_gesture_metrics(df_gesture, df_phys_gesture)
    post_metrics = (
        compute_post_metrics(
            df_post, df_phys_post, time_post, time_phys_post, motion_end_t
        )
        if not df_post.empty
        else {}
    )

    summary_path = op("summary.txt")
    summary_text = format_summary(
        segment_label,
        xlabel,
        motion_end_t,
        float(time_s.iloc[-1]),
        gesture_rows,
        len(df),
        gesture_rows_phys,
        len(phys.df),
        gap_s,
        phys,
        gesture_metrics,
        post_metrics,
        post_start_t,
        leg_gesture_metrics or None,
        leg_post_metrics or None,
        peak_text_lines or None,
        causality_lines or None,
    )
    summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text)
    print(f"[ok] {summary_path}")

    motion_name = ""
    if "motion_name" in df_gesture.columns and df_gesture["motion_name"].notna().any():
        motion_name = str(df_gesture["motion_name"].dropna().iloc[0])
    gap_msg = f"  post_gap={gap_s:.3f}s"
    if post_start_t is not None:
        gap_msg += f"  post_start={post_start_t:.3f}s"
    print(
        f"time span: {float(time_s.iloc[0]):.3f} .. {float(time_s.iloc[-1]):.3f} s"
        f"  motion_end={motion_end_t:.3f}s"
        f"{gap_msg}"
        f"  post_rows={len(df) - gesture_rows}"
        f"  physics_rows={len(phys.df)} ({phys.fs_hz:.0f} Hz)"
        f"  motion_name={motion_name!r}"
    )

    return saved


def list_segments(session_dir: Path, kind: str | None) -> list[Path]:
    idx = load_segments_index(session_dir)
    if not idx.empty:
        if kind:
            idx = idx[idx["kind"] == kind]
        return [
            session_dir / rel
            for rel in idx["rel_dir"].astype(str)
            if (session_dir / rel).is_dir()
        ]

    search_kind = kind or "*"
    return sorted(
        p
        for p in session_dir.glob(f"{search_kind}/*")
        if p.is_dir() and (p / "pelvis.csv").exists()
    )


def parse_key_frames(text: str | None) -> list[int] | None:
    if not text:
        return None
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot pelvis→waist→torso gesture chain analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """
            Gesture source CSV names come from config motion_files stems, e.g.
            gesture1_stop_20260826.csv — not retarget segment names with coreXXXX.

            PD plots use ~500 Hz physics-rate raw (deduped) + zero-phase LPF trend.
            Chain plots remain on 1 kHz log data.
            """
        ),
    )
    parser.add_argument("--session", type=Path, help="Session root directory")
    parser.add_argument("--segment", type=Path, help="Single segment directory")
    parser.add_argument(
        "--kind",
        default="gesture",
        help="Segment kind when using --session (default: gesture). Use 'all' for every kind.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output root (default: <session or segment>/plots)",
    )
    parser.add_argument(
        "--key-frames",
        type=str,
        default=None,
        help="Optional comma-separated motion_frame values for extra vertical markers",
    )
    parser.add_argument(
        "--plot-quat",
        action="store_true",
        help="Also output pelvis_quat.png and torso_quat.png",
    )
    parser.add_argument(
        "--plot-pelvis-gyro-xyz",
        action="store_true",
        help="Also output pelvis_gyro_xyz.png auxiliary figure",
    )
    parser.add_argument(
        "--post-max",
        type=float,
        default=DEFAULT_POST_MAX_S,
        help="Max seconds of post-gesture stand data after motion end (default: 5.0)",
    )
    parser.add_argument(
        "--no-post",
        action="store_true",
        help="Disable appending post-gesture stand data",
    )
    parser.add_argument(
        "--lpf-cutoff-hz",
        type=float,
        default=DEFAULT_LPF_CUTOFF_HZ,
        help=(
            f"Zero-phase LPF cutoff for ~50 Hz trend (default: {DEFAULT_LPF_CUTOFF_HZ}). "
            "Written into plot titles and summary."
        ),
    )
    parser.add_argument(
        "--skip-checkpoint-summary",
        action="store_true",
        help="Do not write checkpoint_summary.csv / checkpoint_joint_summary.csv after --session",
    )
    args = parser.parse_args()

    if not args.session and not args.segment:
        parser.error("Provide --session or --segment")

    key_frames = parse_key_frames(args.key_frames)

    if args.segment:
        segment_dirs = [args.segment.resolve()]
        session_dir = session_dir_from_segment(segment_dirs[0])
        default_out = segment_dirs[0] / "plots"
    else:
        session_dir = args.session.resolve()
        kind = None if args.kind == "all" else args.kind
        segment_dirs = list_segments(session_dir, kind)
        default_out = session_dir / "plots"
        if not segment_dirs:
            raise SystemExit(f"No segments found under {session_dir} (kind={args.kind})")

    output_dir = (args.output_dir or default_out).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    post_max_s = 0.0 if args.no_post else args.post_max

    all_saved: list[Path] = []
    for seg_dir in segment_dirs:
        try:
            all_saved.extend(
                analyze_segment(
                    seg_dir,
                    output_dir,
                    session_dir,
                    key_frames,
                    args.plot_quat,
                    args.plot_pelvis_gyro_xyz,
                    post_max_s,
                    args.lpf_cutoff_hz,
                )
            )
        except Exception as exc:
            print(f"[warn] skip {seg_dir}: {exc}")

    if not all_saved:
        raise SystemExit("No plots generated.")
    print(f"Done. {len(all_saved)} file(s) under {output_dir}")

    # Keep per-segment summary.txt as-is; add small checkpoint HF tables.
    if (
        args.session
        and not args.skip_checkpoint_summary
        and session_dir is not None
    ):
        try:
            from checkpoint_policy_hf_summary import write_checkpoint_tables

            write_checkpoint_tables(
                [session_dir],
                output_dir,
                kind=args.kind,
                post_max_s=post_max_s,
                lpf_cutoff_hz=args.lpf_cutoff_hz,
            )
        except Exception as exc:
            print(f"[warn] checkpoint HF summary skipped: {exc}")


if __name__ == "__main__":
    main()
