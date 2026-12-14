#!/usr/bin/env python3
"""Plot deploy track.csv logs from g1_loco_traffic (and compatible sessions)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARM_JOINT_IDS = list(range(15, 29))
ARM_COLS_TARGET = [f"target_q_{j}" for j in ARM_JOINT_IDS]
ARM_COLS_ACTUAL = [f"actual_q_{j}" for j in ARM_JOINT_IDS]
ARM_COLS_CSV = [f"target_csv_q_{i}" for i in range(14)]


def load_track(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("motion_id", "motion_frame"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def filter_phase(df: pd.DataFrame, phase: str | None) -> pd.DataFrame:
    if not phase:
        return df
    return df[df["phase"] == phase].copy()


def filter_arm_playing(df: pd.DataFrame) -> pd.DataFrame:
    if "phase" in df.columns:
        return df[df["phase"] == "arm_playing"].copy()
    return df


def join_on_motion(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    keys = ["motion_id", "motion_frame"]
    for k in keys:
        if k not in a.columns or k not in b.columns:
            raise ValueError(f"Both CSVs must contain columns: {keys}")
    merged = a.merge(b, on=keys, suffixes=("_a", "_b"), how="inner")
    if merged.empty:
        raise ValueError("No overlapping rows after join on motion_id + motion_frame")
    return merged


def compute_error(df: pd.DataFrame, mode: str, arm_only: bool = True) -> pd.DataFrame:
    out = df.copy()
    if mode == "vel_error":
        for name, cmd, act in [
            ("vx", "cmd_vx", "act_vx"),
            ("vy", "cmd_vy", "act_vy"),
            ("yaw", "cmd_yaw", "act_yaw"),
        ]:
            if cmd in out.columns and act in out.columns:
                out[f"err_{name}"] = out[cmd] - out[act]
        return out

    if mode == "arm_track_error":
        for i, (t_col, a_col) in enumerate(zip(ARM_COLS_TARGET, ARM_COLS_ACTUAL)):
            if t_col in out.columns and a_col in out.columns:
                out[f"err_arm_{i}"] = out[a_col] - out[t_col]
        return out

    if mode == "arm_csv_vs_interp":
        for i, (interp_col, csv_col) in enumerate(zip(ARM_COLS_TARGET, ARM_COLS_CSV)):
            if interp_col in out.columns and csv_col in out.columns:
                out[f"err_interp_csv_{i}"] = out[interp_col] - out[csv_col]
        return out

    if mode == "compare_actual":
        if not {"actual_q_15_a", "actual_q_15_b"}.issubset(out.columns):
            raise ValueError("compare_actual requires merged CSV with suffixes _a/_b")
        cols = ARM_COLS_ACTUAL if arm_only else [f"actual_q_{j}" for j in range(29)]
        for col in cols:
            ca = f"{col}_a"
            cb = f"{col}_b"
            if ca in out.columns and cb in out.columns:
                out[f"diff_{col}"] = out[cb] - out[ca]
        return out

    if mode == "compare_track_error":
        if not {"actual_q_15_a", "target_q_15_a"}.issubset(out.columns):
            raise ValueError("compare_track_error requires merged CSV with suffixes _a/_b")
        cols = ARM_COLS_TARGET if arm_only else [f"target_q_{j}" for j in range(29)]
        for t_col in cols:
            a_col = t_col.replace("target_q_", "actual_q_")
            ta, aa, tb, ab = f"{t_col}_a", f"{a_col}_a", f"{t_col}_b", f"{a_col}_b"
            if all(c in out.columns for c in (ta, aa, tb, ab)):
                out[f"diff_track_{t_col}"] = (out[ab] - out[tb]) - (out[aa] - out[ta])
        return out

    raise ValueError(f"Unknown mode: {mode}")


def pick_plot_columns(df: pd.DataFrame, mode: str) -> list[str]:
    if mode == "vel_error":
        return [c for c in df.columns if c.startswith("err_") and c in ("err_vx", "err_vy", "err_yaw")]
    if mode == "arm_track_error":
        return sorted(c for c in df.columns if c.startswith("err_arm_"))
    if mode == "arm_csv_vs_interp":
        return sorted(c for c in df.columns if c.startswith("err_interp_csv_"))
    if mode.startswith("compare_"):
        return sorted(c for c in df.columns if c.startswith("diff_"))
    return []


def plot_series(df: pd.DataFrame, cols: list[str], title: str, output: Path, x_col: str = "motion_frame") -> None:
    if not cols:
        raise ValueError("No columns selected for plotting")

    if x_col not in df.columns or df[x_col].isna().all():
        x_col = "step_id"
    if x_col not in df.columns:
        x_col = df.columns[0]

    x = df[x_col].to_numpy()
    fig, ax = plt.subplots(figsize=(12, 5))
    for col in cols:
        if col not in df.columns:
            continue
        y = df[col].to_numpy(dtype=float)
        ax.plot(x, y, label=col, linewidth=1.0)
    ax.set_xlabel(x_col)
    ax.set_ylabel("error")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot deploy track.csv logs")
    parser.add_argument("--csv", type=Path, help="Single track.csv path")
    parser.add_argument("--csv-a", type=Path, help="First track.csv for comparison")
    parser.add_argument("--csv-b", type=Path, help="Second track.csv for comparison")
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "vel_error",
            "arm_track_error",
            "arm_csv_vs_interp",
            "compare_actual",
            "compare_track_error",
        ],
    )
    parser.add_argument("--phase", default=None, help="Filter by phase, e.g. arm_playing")
    parser.add_argument("--output", type=Path, required=True, help="Output image path")
    parser.add_argument(
        "--compare-subtract",
        choices=["b_minus_a", "a_minus_b"],
        default="b_minus_a",
        help="For compare modes: which CSV minus which (default: b_minus_a)",
    )
    args = parser.parse_args()

    compare_modes = {"compare_actual", "compare_track_error"}
    if args.mode in compare_modes:
        if not args.csv_a or not args.csv_b:
            parser.error(f"--mode {args.mode} requires --csv-a and --csv-b")
        df_a = filter_phase(load_track(args.csv_a), args.phase)
        df_b = filter_phase(load_track(args.csv_b), args.phase)
        if args.mode.startswith("compare_"):
            df_a = filter_arm_playing(df_a) if "arm" in args.mode else df_a
            df_b = filter_arm_playing(df_b) if "arm" in args.mode else df_b
        merged = join_on_motion(df_a, df_b)
        err_df = compute_error(merged, args.mode)
        if args.compare_subtract == "a_minus_b":
            cols = pick_plot_columns(err_df, args.mode)
            for col in cols:
                if col in err_df.columns:
                    err_df[col] = -err_df[col]
        plot_cols = pick_plot_columns(err_df, args.mode)
        title = f"{args.mode}: {args.csv_a.name} vs {args.csv_b.name}"
        plot_series(err_df, plot_cols, title, args.output)
        return

    if not args.csv:
        parser.error(f"--mode {args.mode} requires --csv")
    df = filter_phase(load_track(args.csv), args.phase)
    if args.mode in {"arm_track_error", "arm_csv_vs_interp"}:
        df = filter_arm_playing(df)
    err_df = compute_error(df, args.mode)
    plot_cols = pick_plot_columns(err_df, args.mode)
    title = f"{args.mode}: {args.csv}"
    plot_series(err_df, plot_cols, title, args.output)


if __name__ == "__main__":
    main()
