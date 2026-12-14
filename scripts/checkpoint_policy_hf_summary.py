#!/usr/bin/env python3
"""Checkpoint-level policy HF diagnostics from g1_loco_traffic segment logs.

Keeps existing per-segment waist/pelvis/torso summary.txt untouched.
Writes only two small tables:
  checkpoint_summary.csv       — one row per checkpoint/session
  checkpoint_joint_summary.csv — one row per checkpoint × leg joint

Policy-action metrics use real 50 Hz updates from leg_policy.csv
(policy_step_id changes only), never 1 kHz ZOH repeats.
Also reports absolute HF band power/RMS (15-25 Hz) alongside HF ratio.
Physical qd / qerr / tau use 1 kHz leg_state + leg_cmd.
Gesture and post phases are scored separately.

Example:
  python scripts/checkpoint_policy_hf_summary.py \\
      --session deploy/robots/g1_loco_traffic/logs/LocoTraffic_2026-09-03_18-51-17_policy_0902_forward

  python scripts/checkpoint_policy_hf_summary.py \\
      --sessions-root deploy/robots/g1_loco_traffic/logs \\
      --glob 'LocoTraffic_*_policy_*' \\
      --output-dir /tmp/ckpt_compare
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from plot_segment_body_log import (
    DEFAULT_POST_MAX_S,
    LEG_SLOTS,
    LEFT_LEG_SLOTS,
    _max_abs,
    _rms,
    action_index_for_slot,
    append_post_gesture_data,
    build_physics_processed,
    build_plot_time_axis,
    compute_gesture_metrics,
    compute_post_metrics,
    list_segments,
    load_csv,
    load_leg_config,
    merge_leg_tables,
    merge_segment_tables,
)

POLICY_FS_HZ = 50.0
HF_BAND = (15.0, 25.0)
FULL_BAND = (0.5, 25.0)
MIN_PSD_SAMPLES = 16


def _nan() -> float:
    return float("nan")


def checkpoint_name_from_session(session_dir: Path) -> str:
    name = session_dir.name
    m = re.search(r"(policy_.+)$", name)
    return m.group(1) if m else name


def estimate_fs(ts: np.ndarray, default: float = POLICY_FS_HZ) -> float:
    if len(ts) < 3:
        return default
    dt = np.diff(ts)
    dt = dt[np.isfinite(dt) & (dt > 1e-4) & (dt < 0.2)]
    if len(dt) == 0:
        return default
    return float(1.0 / np.median(dt))


def band_power(freqs: np.ndarray, psd: np.ndarray, f0: float, f1: float) -> float:
    mask = (freqs >= f0) & (freqs <= f1) & np.isfinite(psd)
    if not mask.any():
        return _nan()
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(psd[mask], freqs[mask]))
    return float(np.trapz(psd[mask], freqs[mask]))


def action_hf_band_metrics(action: np.ndarray, fs: float) -> dict[str, float]:
    """Welch PSD on 50 Hz action: HF ratio (frozen) + absolute HF power/RMS."""
    out = {
        "action_hf_ratio_15_25hz": _nan(),
        "action_hf_power_15_25hz": _nan(),
        "action_hf_rms_15_25hz": _nan(),
    }
    x = np.asarray(action, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < MIN_PSD_SAMPLES or not np.isfinite(fs) or fs <= 0:
        return out
    x = x - np.mean(x)
    nperseg = min(len(x), max(MIN_PSD_SAMPLES, int(round(fs * 0.64))))
    nperseg = min(nperseg, len(x))
    freqs, psd = welch(x, fs=fs, nperseg=nperseg, detrend="constant")
    p_hf = band_power(freqs, psd, HF_BAND[0], HF_BAND[1])
    p_all = band_power(freqs, psd, FULL_BAND[0], FULL_BAND[1])
    out["action_hf_power_15_25hz"] = p_hf
    if np.isfinite(p_hf) and p_hf >= 0.0:
        out["action_hf_rms_15_25hz"] = float(np.sqrt(p_hf))
    if np.isfinite(p_hf) and np.isfinite(p_all) and p_all > 0:
        out["action_hf_ratio_15_25hz"] = float(p_hf / p_all)
    return out


def action_hf_ratio_15_25hz(action: np.ndarray, fs: float) -> float:
    """Frozen: P(15-25Hz) / P(0.5-25Hz). Absolute amplitude is NOT here."""
    return action_hf_band_metrics(action, fs)["action_hf_ratio_15_25hz"]


def action_rate_rms(action: np.ndarray) -> float:
    """RMS(a[t]-a[t-1]) over time (and joints if 2D)."""
    a = np.asarray(action, dtype=float)
    if a.ndim == 1:
        if len(a) < 2:
            return _nan()
        return _rms(pd.Series(np.diff(a)))
    if a.shape[0] < 2:
        return _nan()
    return _rms(pd.Series(np.diff(a, axis=0).reshape(-1)))


def action_acc_rms(action: np.ndarray) -> float:
    """RMS(a[t]-2a[t-1]+a[t-2]) over time (and joints if 2D)."""
    a = np.asarray(action, dtype=float)
    if a.ndim == 1:
        if len(a) < 3:
            return _nan()
        acc = a[2:] - 2.0 * a[1:-1] + a[:-2]
        return _rms(pd.Series(acc))
    if a.shape[0] < 3:
        return _nan()
    acc = a[2:] - 2.0 * a[1:-1] + a[:-2]
    return _rms(pd.Series(acc.reshape(-1)))


def dedupe_policy(policy: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per real policy update (policy_step_id)."""
    if policy.empty:
        return policy
    out = policy.copy()
    if "policy_step_id" in out.columns:
        out = out.sort_values("policy_step_id")
        out = out.drop_duplicates(subset=["policy_step_id"], keep="last")
    elif "timestamp" in out.columns:
        out = out.sort_values("timestamp")
        out = out.drop_duplicates(subset=["timestamp"], keep="last")
    return out.reset_index(drop=True)


def policy_action_matrix(policy: pd.DataFrame, n_actions: int = 12) -> tuple[np.ndarray, np.ndarray]:
    cols = [f"action_{i}" for i in range(n_actions) if f"action_{i}" in policy.columns]
    if not cols or policy.empty:
        return np.empty((0, 0)), np.array([])
    ts = (
        pd.to_numeric(policy["timestamp"], errors="coerce").to_numpy(dtype=float)
        if "timestamp" in policy.columns
        else np.arange(len(policy), dtype=float)
    )
    mat = policy[cols].to_numpy(dtype=float)
    ok = np.isfinite(ts) & np.isfinite(mat).all(axis=1)
    return mat[ok], ts[ok]


def split_by_gesture_ts(
    df: pd.DataFrame,
    last_gesture_ts: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty or "timestamp" not in df.columns:
        return df.copy(), pd.DataFrame()
    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    g = df.loc[ts <= last_gesture_ts + 1e-4].copy()
    p = df.loc[ts > last_gesture_ts + 1e-4].copy()
    return g.reset_index(drop=True), p.reset_index(drop=True)


def load_segment_bundle(
    segment_dir: Path,
    session_dir: Path,
    post_max_s: float,
) -> dict[str, object] | None:
    waist = load_csv(segment_dir / "waist.csv")
    pelvis = load_csv(segment_dir / "pelvis.csv")
    torso = load_csv(segment_dir / "torso.csv")
    track = load_csv(segment_dir / "track.csv")
    leg_state = load_csv(segment_dir / "leg_state.csv")
    leg_cmd = load_csv(segment_dir / "leg_cmd.csv")
    leg_policy = load_csv(segment_dir / "leg_policy.csv")
    leg_config = load_leg_config(segment_dir)

    if pelvis.empty:
        return None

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
        session_dir,
        segment_dir,
        waist,
        pelvis,
        torso,
        track,
        post_max_s,
        leg_state,
        leg_cmd,
        leg_policy,
    )

    if torso.empty or gesture_rows <= 0:
        return None

    df = merge_segment_tables(waist, pelvis, torso, track)
    for col in df.columns:
        if col not in {"phase", "segment_id", "fsm_state", "motion_name", "vel_cmd_source", "torso_src"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if df.empty:
        return None
    if gesture_rows > len(df):
        gesture_rows = len(df)
    if gesture_rows <= 0:
        return None

    last_g_ts = float(pd.to_numeric(df["timestamp"], errors="coerce").iloc[gesture_rows - 1])
    time_s, _, motion_end_t = build_plot_time_axis(df, gesture_rows)
    df_leg = merge_leg_tables(leg_state, leg_cmd)
    for col in df_leg.columns:
        if col not in {"phase", "segment_id"}:
            df_leg[col] = pd.to_numeric(df_leg[col], errors="coerce")

    policy = dedupe_policy(leg_policy)
    for col in policy.columns:
        if col not in {"phase", "segment_id"}:
            policy[col] = pd.to_numeric(policy[col], errors="coerce")

    pol_g, pol_p = split_by_gesture_ts(policy, last_g_ts)
    leg_g, leg_p = split_by_gesture_ts(df_leg, last_g_ts)

    return {
        "segment_dir": segment_dir,
        "gesture_rows": gesture_rows,
        "df": df,
        "time_s": time_s,
        "motion_end_t": motion_end_t,
        "leg_config": leg_config,
        "policy_gesture": pol_g,
        "policy_post": pol_p,
        "leg_gesture": leg_g,
        "leg_post": leg_p,
    }


def joint_phase_metrics(
    leg: pd.DataFrame,
    policy: pd.DataFrame,
    config: pd.DataFrame,
    slot: str,
    phase: str,
) -> dict[str, float]:
    act_i = action_index_for_slot(config, slot)
    col = f"action_{act_i}"
    prefix = f"{phase}_"

    out: dict[str, float] = {
        f"{prefix}action_rate_rms": _nan(),
        f"{prefix}action_acc_rms": _nan(),
        f"{prefix}action_hf_ratio_15_25hz": _nan(),
        f"{prefix}action_hf_power_15_25hz": _nan(),
        f"{prefix}action_hf_rms_15_25hz": _nan(),
        f"{prefix}qd_rms": _nan(),
        f"{prefix}max_abs_qd": _nan(),
        f"{prefix}qerr_rms": _nan(),
        f"{prefix}max_abs_qerr": _nan(),
        f"{prefix}tau_rms": _nan(),
        f"{prefix}max_abs_tau": _nan(),
    }

    if act_i >= 0 and not policy.empty and col in policy.columns:
        a = pd.to_numeric(policy[col], errors="coerce").to_numpy(dtype=float)
        ts = (
            pd.to_numeric(policy["timestamp"], errors="coerce").to_numpy(dtype=float)
            if "timestamp" in policy.columns
            else np.arange(len(a), dtype=float)
        )
        ok = np.isfinite(a) & np.isfinite(ts)
        a = a[ok]
        ts = ts[ok]
        fs = estimate_fs(ts, POLICY_FS_HZ)
        out[f"{prefix}action_rate_rms"] = action_rate_rms(a)
        out[f"{prefix}action_acc_rms"] = action_acc_rms(a)
        hf = action_hf_band_metrics(a, fs)
        out[f"{prefix}action_hf_ratio_15_25hz"] = hf["action_hf_ratio_15_25hz"]
        out[f"{prefix}action_hf_power_15_25hz"] = hf["action_hf_power_15_25hz"]
        out[f"{prefix}action_hf_rms_15_25hz"] = hf["action_hf_rms_15_25hz"]

    if not leg.empty:
        qd_col = f"{slot}_qd"
        q_col = f"{slot}_q"
        qdes_col = f"{slot}_q_des"
        tau_col = f"{slot}_tau_est"
        if qd_col in leg.columns:
            qd = pd.to_numeric(leg[qd_col], errors="coerce")
            out[f"{prefix}qd_rms"] = _rms(qd)
            out[f"{prefix}max_abs_qd"] = _max_abs(qd)
        if q_col in leg.columns and qdes_col in leg.columns:
            qerr = pd.to_numeric(leg[qdes_col], errors="coerce") - pd.to_numeric(
                leg[q_col], errors="coerce"
            )
            out[f"{prefix}qerr_rms"] = _rms(qerr)
            out[f"{prefix}max_abs_qerr"] = _max_abs(qerr)
        if tau_col in leg.columns:
            tau = pd.to_numeric(leg[tau_col], errors="coerce")
            out[f"{prefix}tau_rms"] = _rms(tau)
            out[f"{prefix}max_abs_tau"] = _max_abs(tau)
    return out


def phase_action_vector_metrics(policy: pd.DataFrame, phase: str) -> dict[str, float]:
    mat, ts = policy_action_matrix(policy)
    prefix = f"{phase}_"
    out = {
        f"{prefix}n_policy_samples": float(mat.shape[0]),
        f"{prefix}action_rate_rms": _nan(),
        f"{prefix}action_acc_rms": _nan(),
        f"{prefix}policy_fs_hz": _nan(),
    }
    if mat.size == 0:
        return out
    fs = estimate_fs(ts, POLICY_FS_HZ)
    out[f"{prefix}policy_fs_hz"] = fs
    out[f"{prefix}action_rate_rms"] = action_rate_rms(mat)
    out[f"{prefix}action_acc_rms"] = action_acc_rms(mat)
    return out


def waist_metrics_for_bundle(bundle: dict[str, object], lpf_cutoff_hz: float) -> dict[str, float]:
    df = bundle["df"]
    gesture_rows = int(bundle["gesture_rows"])
    time_s = bundle["time_s"]
    motion_end_t = float(bundle["motion_end_t"])

    phys = build_physics_processed(df, time_s, gesture_rows, lpf_cutoff_hz)
    df_gesture = df.iloc[:gesture_rows].copy()
    df_phys_g = phys.df.iloc[: phys.gesture_rows]
    g = compute_gesture_metrics(df_gesture, df_phys_g)

    out: dict[str, float] = {f"gesture_{k}": float(v) for k, v in g.items()}

    if gesture_rows < len(df) and phys.gesture_rows < len(phys.df):
        df_post = df.iloc[gesture_rows:].copy()
        time_post = time_s.iloc[gesture_rows:].reset_index(drop=True)
        df_phys_p = phys.df.iloc[phys.gesture_rows :].copy()
        time_phys_p = phys.time_s.iloc[phys.gesture_rows :].reset_index(drop=True)
        p = compute_post_metrics(df_post, df_phys_p, time_post, time_phys_p, motion_end_t)
        for k, v in p.items():
            if isinstance(v, str):
                continue
            key = k if str(k).startswith("post_") else f"post_{k}"
            out[key] = float(v)
    return out


def aggregate_mean(rows: list[dict[str, float]], keys: list[str] | None = None) -> dict[str, float]:
    if not rows:
        return {}
    if keys is None:
        keys = sorted({k for r in rows for k in r})
    out: dict[str, float] = {}
    for k in keys:
        vals = np.array([r[k] for r in rows if k in r], dtype=float)
        vals = vals[np.isfinite(vals)]
        out[k] = float(np.mean(vals)) if len(vals) else _nan()
    return out


def side_hf_power_aggregate(
    joint_rows: list[dict[str, object]],
    phase: str,
    side: str,
) -> dict[str, object]:
    """Sum per-joint HF powers on one leg; RMS = sqrt(sum). Dominant = max power joint."""
    power_key = f"{phase}_action_hf_power_15_25hz"
    candidates: list[tuple[str, float]] = []
    for row in joint_rows:
        if row.get("side") != side:
            continue
        p = float(row.get(power_key, _nan()))
        if np.isfinite(p):
            candidates.append((str(row["joint"]), p))
    if not candidates:
        return {
            f"{phase}_{side}_action_hf_power_15_25hz": _nan(),
            f"{phase}_{side}_action_hf_rms_15_25hz": _nan(),
            f"{phase}_dominant_{side}_action_hf_joint": "",
            f"{phase}_dominant_{side}_action_hf_power": _nan(),
        }
    total = float(sum(p for _, p in candidates))
    dom_joint, dom_power = max(candidates, key=lambda x: x[1])
    return {
        f"{phase}_{side}_action_hf_power_15_25hz": total,
        f"{phase}_{side}_action_hf_rms_15_25hz": float(np.sqrt(max(total, 0.0))),
        f"{phase}_dominant_{side}_action_hf_joint": dom_joint,
        f"{phase}_dominant_{side}_action_hf_power": float(dom_power),
    }


def summarize_session(
    session_dir: Path,
    *,
    kind: str = "gesture",
    post_max_s: float = DEFAULT_POST_MAX_S,
    lpf_cutoff_hz: float = 25.0,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    session_dir = session_dir.resolve()
    seg_kind = None if kind == "all" else kind
    segments = list_segments(session_dir, seg_kind)
    if not segments:
        raise FileNotFoundError(f"No segments under {session_dir} (kind={kind})")

    ckpt = checkpoint_name_from_session(session_dir)
    joint_rows: list[dict[str, object]] = []
    waist_rows: list[dict[str, float]] = []
    pol_g_parts: list[pd.DataFrame] = []
    pol_p_parts: list[pd.DataFrame] = []
    leg_g_parts: list[pd.DataFrame] = []
    leg_p_parts: list[pd.DataFrame] = []
    config = pd.DataFrame()
    n_ok = 0

    for seg in segments:
        bundle = load_segment_bundle(seg, session_dir, post_max_s)
        if bundle is None:
            continue
        n_ok += 1
        if config.empty and not bundle["leg_config"].empty:
            config = bundle["leg_config"]
        pol_g_parts.append(bundle["policy_gesture"])
        pol_p_parts.append(bundle["policy_post"])
        leg_g_parts.append(bundle["leg_gesture"])
        leg_p_parts.append(bundle["leg_post"])
        try:
            waist_rows.append(waist_metrics_for_bundle(bundle, lpf_cutoff_hz))
        except Exception as exc:
            print(f"[warn] waist metrics skip {seg.name}: {exc}")

    if n_ok == 0:
        raise RuntimeError(f"No usable segments in {session_dir}")

    pol_g = dedupe_policy(pd.concat(pol_g_parts, ignore_index=True)) if pol_g_parts else pd.DataFrame()
    pol_p = dedupe_policy(pd.concat(pol_p_parts, ignore_index=True)) if pol_p_parts else pd.DataFrame()
    leg_g = pd.concat(leg_g_parts, ignore_index=True) if leg_g_parts else pd.DataFrame()
    leg_p = pd.concat(leg_p_parts, ignore_index=True) if leg_p_parts else pd.DataFrame()

    summary: dict[str, object] = {
        "checkpoint": ckpt,
        "session": session_dir.name,
        "session_path": str(session_dir),
        "n_segments": n_ok,
    }
    summary.update(phase_action_vector_metrics(pol_g, "gesture"))
    summary.update(phase_action_vector_metrics(pol_p, "post"))

    joint_hf_g: list[float] = []
    joint_hf_p: list[float] = []

    for slot in LEG_SLOTS:
        act_i = action_index_for_slot(config, slot)
        row: dict[str, object] = {
            "checkpoint": ckpt,
            "session": session_dir.name,
            "joint": slot,
            "side": "left" if slot in LEFT_LEG_SLOTS else "right",
            "policy_action_index": act_i,
        }
        g_m = joint_phase_metrics(leg_g, pol_g, config, slot, "gesture")
        p_m = joint_phase_metrics(leg_p, pol_p, config, slot, "post")
        row.update(g_m)
        row.update(p_m)
        joint_rows.append(row)
        if np.isfinite(g_m["gesture_action_hf_ratio_15_25hz"]):
            joint_hf_g.append(g_m["gesture_action_hf_ratio_15_25hz"])
        if np.isfinite(p_m["post_action_hf_ratio_15_25hz"]):
            joint_hf_p.append(p_m["post_action_hf_ratio_15_25hz"])

    summary["gesture_action_hf_ratio_15_25hz_mean"] = (
        float(np.mean(joint_hf_g)) if joint_hf_g else _nan()
    )
    summary["gesture_action_hf_ratio_15_25hz_max"] = (
        float(np.max(joint_hf_g)) if joint_hf_g else _nan()
    )
    summary["post_action_hf_ratio_15_25hz_mean"] = (
        float(np.mean(joint_hf_p)) if joint_hf_p else _nan()
    )
    summary["post_action_hf_ratio_15_25hz_max"] = (
        float(np.max(joint_hf_p)) if joint_hf_p else _nan()
    )

    # Absolute HF aggregates: sum per-joint powers per side (not mean-then-PSD).
    for phase in ("gesture", "post"):
        for side in ("left", "right"):
            summary.update(side_hf_power_aggregate(joint_rows, phase, side))

    # Existing waist/pelvis/torso metrics (mean across segments); never dropped.
    summary.update(aggregate_mean(waist_rows))

    # Leg aggregate norms from joint file (max abs qd etc.) for quick scan.
    for phase in ("gesture", "post"):
        qd = [float(r[f"{phase}_max_abs_qd"]) for r in joint_rows]
        tau = [float(r[f"{phase}_max_abs_tau"]) for r in joint_rows]
        qerr = [float(r[f"{phase}_max_abs_qerr"]) for r in joint_rows]
        qd_f = [v for v in qd if np.isfinite(v)]
        tau_f = [v for v in tau if np.isfinite(v)]
        qerr_f = [v for v in qerr if np.isfinite(v)]
        summary[f"{phase}_leg_max_abs_qd"] = float(np.max(qd_f)) if qd_f else _nan()
        summary[f"{phase}_leg_max_abs_tau"] = float(np.max(tau_f)) if tau_f else _nan()
        summary[f"{phase}_leg_max_abs_qerr"] = float(np.max(qerr_f)) if qerr_f else _nan()

    return summary, joint_rows


def write_checkpoint_tables(
    sessions: list[Path],
    output_dir: Path,
    *,
    kind: str = "gesture",
    post_max_s: float = DEFAULT_POST_MAX_S,
    lpf_cutoff_hz: float = 25.0,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, object]] = []
    joints: list[dict[str, object]] = []

    for session in sessions:
        print(f"[ckpt] {session.name}")
        summary, joint_rows = summarize_session(
            session,
            kind=kind,
            post_max_s=post_max_s,
            lpf_cutoff_hz=lpf_cutoff_hz,
        )
        summaries.append(summary)
        joints.extend(joint_rows)
        print(
            f"  segments={summary['n_segments']}  "
            f"gesture_action_rate_rms={summary.get('gesture_action_rate_rms', float('nan')):.6g}  "
            f"gesture_hf_mean={summary.get('gesture_action_hf_ratio_15_25hz_mean', float('nan')):.6g}"
        )

    if len(sessions) == 1:
        pol = checkpoint_name_from_session(sessions[0])
        summary_path = output_dir / f"checkpoint_summary__{pol}.csv"
        joint_path = output_dir / f"checkpoint_joint_summary__{pol}.csv"
    else:
        summary_path = output_dir / "checkpoint_summary.csv"
        joint_path = output_dir / "checkpoint_joint_summary.csv"
    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    pd.DataFrame(joints).to_csv(joint_path, index=False)
    print(f"[ok] {summary_path}")
    print(f"[ok] {joint_path}")
    return summary_path, joint_path


def resolve_sessions(args: argparse.Namespace) -> list[Path]:
    sessions: list[Path] = []
    if args.session:
        sessions.extend(Path(p).resolve() for p in args.session)
    if args.sessions_root:
        root = Path(args.sessions_root).resolve()
        pattern = args.glob or "LocoTraffic_*"
        sessions.extend(sorted(p.resolve() for p in root.glob(pattern) if p.is_dir()))
    # unique preserve order
    seen: set[Path] = set()
    out: list[Path] = []
    for s in sessions:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write checkpoint_summary.csv + checkpoint_joint_summary.csv (policy HF @ 50 Hz)"
    )
    parser.add_argument(
        "--session",
        action="append",
        default=[],
        help="Session directory (repeatable). Each session = one checkpoint.",
    )
    parser.add_argument(
        "--sessions-root",
        type=Path,
        default=None,
        help="Parent logs directory; used with --glob",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="LocoTraffic_*",
        help="Glob under --sessions-root (default: LocoTraffic_*)",
    )
    parser.add_argument(
        "--kind",
        default="gesture",
        help="Segment kind (default: gesture). Use 'all' for every kind.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write the two CSVs (default: first session/plots or sessions-root)",
    )
    parser.add_argument("--post-max", type=float, default=DEFAULT_POST_MAX_S)
    parser.add_argument("--no-post", action="store_true")
    parser.add_argument("--lpf-cutoff-hz", type=float, default=25.0)
    args = parser.parse_args()

    sessions = resolve_sessions(args)
    if not sessions:
        parser.error("Provide --session and/or --sessions-root")

    if args.output_dir is not None:
        output_dir = args.output_dir.resolve()
    elif args.sessions_root is not None and len(sessions) > 1:
        output_dir = Path(args.sessions_root).resolve() / "checkpoint_compare"
    else:
        output_dir = sessions[0] / "plots"

    post_max_s = 0.0 if args.no_post else args.post_max
    write_checkpoint_tables(
        sessions,
        output_dir,
        kind=args.kind,
        post_max_s=post_max_s,
        lpf_cutoff_hz=args.lpf_cutoff_hz,
    )


if __name__ == "__main__":
    main()
