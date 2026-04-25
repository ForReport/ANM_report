#!/usr/bin/env python3
"""
analyze_fiber_photometry.py

Fiber photometry analysis pipeline for mPFC PV-interneuron mtGCaMP6f recordings.

Expected input files
--------------------
1) photometry CSV
   Required:
       time                  time in seconds
       signal_465             calcium-dependent mtGCaMP6f channel
   Optional:
       reference_405          isosbestic / control channel for motion correction

2) events CSV
   Required:
       trial_id               trial identifier
       event                  event name, e.g., sample, delay, choice, rule_switch
       time                  event onset time in seconds
   Optional but useful:
       mouse_id, group, task, condition, correct

Main outputs
------------
- preprocessed_trace.csv
- event_aligned_traces.csv
- trial_metrics.csv
- summary_by_group_event.csv
- figures/event_average_<event>.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, signal, stats
import matplotlib.pyplot as plt


# -----------------------------
# Utility functions
# -----------------------------

def infer_column(df: pd.DataFrame, candidates: Iterable[str], required: bool = True) -> Optional[str]:
    """Return the first matching column name from candidates."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise ValueError(f"Missing required column. Tried: {list(candidates)}")
    return None


def estimate_sampling_rate(time: np.ndarray) -> float:
    """Estimate sampling rate from the median interval of the time vector."""
    dt = np.median(np.diff(time))
    if dt <= 0:
        raise ValueError("Time column must be strictly increasing.")
    return 1.0 / dt


def lowpass_filter(x: np.ndarray, fs: float, cutoff_hz: Optional[float]) -> np.ndarray:
    """Apply zero-phase low-pass Butterworth filtering."""
    if cutoff_hz is None or cutoff_hz <= 0:
        return x
    nyq = fs / 2.0
    if cutoff_hz >= nyq:
        return x
    b, a = signal.butter(3, cutoff_hz / nyq, btype="low")
    return signal.filtfilt(b, a, x)


def double_exponential(t: np.ndarray, a: float, tau1: float, b: float, tau2: float, c: float) -> np.ndarray:
    """Double exponential bleaching model."""
    return a * np.exp(-t / tau1) + b * np.exp(-t / tau2) + c


def fit_bleaching_baseline(time: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Fit a double exponential bleaching baseline.
    Falls back to a low-order polynomial if the fit fails.
    """
    t = time - time[0]
    x_clean = np.asarray(x, dtype=float)

    # Initial values are deliberately conservative.
    amp = np.nanpercentile(x_clean, 95) - np.nanpercentile(x_clean, 5)
    c0 = np.nanpercentile(x_clean, 10)
    p0 = [amp * 0.6, max(t[-1] / 10, 1.0), amp * 0.4, max(t[-1], 1.0), c0]

    bounds = (
        [-np.inf, 1e-3, -np.inf, 1e-3, -np.inf],
        [np.inf, np.inf, np.inf, np.inf, np.inf],
    )

    try:
        popt, _ = optimize.curve_fit(
            double_exponential,
            t,
            x_clean,
            p0=p0,
            bounds=bounds,
            maxfev=20000,
        )
        baseline = double_exponential(t, *popt)
        if np.any(~np.isfinite(baseline)):
            raise RuntimeError("Non-finite bleaching fit.")
        return baseline
    except Exception:
        # Robust fallback: polynomial baseline.
        deg = 3
        coeff = np.polyfit(t, x_clean, deg=deg)
        return np.polyval(coeff, t)


def reference_fit_dff(signal_465: np.ndarray, reference_405: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Motion/reference correction using linear fit of reference channel to signal channel.
    Returns dF/F (%) and fitted reference.
    """
    valid = np.isfinite(signal_465) & np.isfinite(reference_405)
    slope, intercept = np.polyfit(reference_405[valid], signal_465[valid], deg=1)
    fitted_reference = slope * reference_405 + intercept

    eps = np.finfo(float).eps
    dff = (signal_465 - fitted_reference) / np.maximum(np.abs(fitted_reference), eps) * 100.0
    return dff, fitted_reference


def baseline_fit_dff(time: np.ndarray, signal_465: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bleaching correction without reference channel.
    Returns dF/F (%) and fitted baseline.
    """
    baseline = fit_bleaching_baseline(time, signal_465)
    eps = np.finfo(float).eps
    dff = (signal_465 - baseline) / np.maximum(np.abs(baseline), eps) * 100.0
    return dff, baseline


def robust_zscore(x: np.ndarray) -> np.ndarray:
    """Robust z-score using median absolute deviation."""
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if mad == 0 or not np.isfinite(mad):
        sd = np.nanstd(x)
        return (x - med) / sd if sd > 0 else np.zeros_like(x)
    return 0.6745 * (x - med) / mad


# -----------------------------
# Core pipeline
# -----------------------------

def preprocess_photometry(
    photometry_path: Path,
    output_dir: Path,
    lowpass_hz: Optional[float] = 10.0,
    zscore: bool = False,
) -> pd.DataFrame:
    """
    Load and preprocess photometry data.
    """
    df = pd.read_csv(photometry_path)

    time_col = infer_column(df, ["time", "timestamp", "t"])
    signal_col = infer_column(df, ["signal_465", "465", "gcamp", "mtgcamp6f", "signal"])
    ref_col = infer_column(df, ["reference_405", "405", "isosbestic", "reference", "control"], required=False)

    time = df[time_col].to_numpy(dtype=float)
    raw_signal = df[signal_col].to_numpy(dtype=float)
    fs = estimate_sampling_rate(time)

    filtered_signal = lowpass_filter(raw_signal, fs, lowpass_hz)

    out = pd.DataFrame({
        "time": time,
        "raw_signal_465": raw_signal,
        "filtered_signal_465": filtered_signal,
    })

    if ref_col is not None:
        raw_ref = df[ref_col].to_numpy(dtype=float)
        filtered_ref = lowpass_filter(raw_ref, fs, lowpass_hz)
        dff, fitted = reference_fit_dff(filtered_signal, filtered_ref)

        out["raw_reference_405"] = raw_ref
        out["filtered_reference_405"] = filtered_ref
        out["fitted_reference"] = fitted
        out["correction_method"] = "linear_reference_fit"
    else:
        dff, fitted = baseline_fit_dff(time, filtered_signal)
        out["fitted_baseline"] = fitted
        out["correction_method"] = "double_exponential_or_polynomial_bleaching_fit"

    out["dff_percent"] = dff
    out["dff_z"] = robust_zscore(dff) if zscore else np.nan

    output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_dir / "preprocessed_trace.csv", index=False)

    metadata = {
        "sampling_rate_hz": fs,
        "lowpass_hz": lowpass_hz,
        "reference_channel_used": ref_col is not None,
        "zscore_computed": zscore,
    }
    with open(output_dir / "preprocessing_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return out


def align_to_events(
    trace_df: pd.DataFrame,
    events_path: Path,
    output_dir: Path,
    signal_column: str = "dff_percent",
    window: Tuple[float, float] = (-2.0, 5.0),
    baseline_window: Tuple[float, float] = (-2.0, -0.5),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align dF/F trace to behavioral events and calculate trial-level metrics.

    Metrics:
    - baseline_mean
    - response_peak
    - response_mean
    - response_auc
    """
    events = pd.read_csv(events_path)

    trial_col = infer_column(events, ["trial_id", "trial", "trial_num"])
    event_col = infer_column(events, ["event", "event_name", "epoch"])
    time_col = infer_column(events, ["time", "timestamp", "event_time"])

    time = trace_df["time"].to_numpy(dtype=float)
    y = trace_df[signal_column].to_numpy(dtype=float)

    pre, post = window
    rel_time = np.arange(pre, post + np.median(np.diff(time)) / 2, np.median(np.diff(time)))

    aligned_rows: List[pd.DataFrame] = []
    metric_rows: List[Dict] = []

    for _, ev in events.iterrows():
        ev_time = float(ev[time_col])
        aligned_time = ev_time + rel_time

        # Interpolate photometry signal around event.
        aligned_signal = np.interp(aligned_time, time, y, left=np.nan, right=np.nan)

        # Baseline correction within event-aligned window.
        baseline_mask = (rel_time >= baseline_window[0]) & (rel_time <= baseline_window[1])
        response_mask = rel_time >= 0

        baseline_mean = np.nanmean(aligned_signal[baseline_mask])
        baseline_corrected = aligned_signal - baseline_mean

        response = baseline_corrected[response_mask]
        response_time = rel_time[response_mask]

        response_peak = np.nanmax(response)
        response_mean = np.nanmean(response)
        response_auc = np.trapz(np.nan_to_num(response, nan=0.0), response_time)

        meta = ev.to_dict()
        row = pd.DataFrame({
            "trial_id": ev[trial_col],
            "event": ev[event_col],
            "event_time": ev_time,
            "relative_time": rel_time,
            signal_column: aligned_signal,
            "baseline_corrected": baseline_corrected,
        })

        # Preserve optional metadata columns.
        for col in events.columns:
            if col not in row.columns and col not in [trial_col, event_col, time_col]:
                row[col] = ev[col]

        aligned_rows.append(row)

        metric = {
            "trial_id": ev[trial_col],
            "event": ev[event_col],
            "event_time": ev_time,
            "baseline_mean": baseline_mean,
            "response_peak": response_peak,
            "response_mean": response_mean,
            "response_auc": response_auc,
        }
        for col in events.columns:
            if col not in [trial_col, event_col, time_col]:
                metric[col] = ev[col]
        metric_rows.append(metric)

    aligned_df = pd.concat(aligned_rows, ignore_index=True)
    metrics_df = pd.DataFrame(metric_rows)

    aligned_df.to_csv(output_dir / "event_aligned_traces.csv", index=False)
    metrics_df.to_csv(output_dir / "trial_metrics.csv", index=False)

    return aligned_df, metrics_df


def summarize_metrics(metrics_df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """
    Generate summary table by available grouping columns.
    Preferred grouping: group, task, event.
    """
    candidate_group_cols = ["group", "task", "condition", "event"]
    group_cols = [c for c in candidate_group_cols if c in metrics_df.columns]

    if not group_cols:
        group_cols = ["event"]

    summary = (
        metrics_df
        .groupby(group_cols, dropna=False)
        .agg(
            n_trials=("response_peak", "size"),
            peak_mean=("response_peak", "mean"),
            peak_sem=("response_peak", lambda x: stats.sem(x, nan_policy="omit")),
            auc_mean=("response_auc", "mean"),
            auc_sem=("response_auc", lambda x: stats.sem(x, nan_policy="omit")),
            mean_response=("response_mean", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(output_dir / "summary_by_group_event.csv", index=False)
    return summary


def plot_event_averages(
    aligned_df: pd.DataFrame,
    output_dir: Path,
    signal_column: str = "baseline_corrected",
) -> None:
    """
    Plot event-aligned average traces.
    If a group column exists, traces are split by group.
    """
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    group_cols = ["group"] if "group" in aligned_df.columns else []
    events = sorted(aligned_df["event"].dropna().unique())

    for ev in events:
        ev_df = aligned_df[aligned_df["event"] == ev].copy()
        plt.figure(figsize=(7, 4))

        if group_cols:
            for group_name, gdf in ev_df.groupby("group"):
                pivot = gdf.pivot_table(
                    index="relative_time",
                    columns="trial_id",
                    values=signal_column,
                    aggfunc="mean",
                )
                mean = pivot.mean(axis=1)
                sem = pivot.sem(axis=1)
                t = pivot.index.to_numpy()

                plt.plot(t, mean, label=str(group_name))
                plt.fill_between(t, mean - sem, mean + sem, alpha=0.2)
        else:
            pivot = ev_df.pivot_table(
                index="relative_time",
                columns="trial_id",
                values=signal_column,
                aggfunc="mean",
            )
            mean = pivot.mean(axis=1)
            sem = pivot.sem(axis=1)
            t = pivot.index.to_numpy()

            plt.plot(t, mean, label=str(ev))
            plt.fill_between(t, mean - sem, mean + sem, alpha=0.2)

        plt.axvline(0, linestyle="--", linewidth=1)
        plt.xlabel("Time from event (s)")
        plt.ylabel("Baseline-corrected dF/F (%)")
        plt.title(f"Event-aligned photometry: {ev}")
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(fig_dir / f"event_average_{ev}.png", dpi=300)
        plt.close()


def run_pipeline(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trace = preprocess_photometry(
        photometry_path=Path(args.photometry_csv),
        output_dir=output_dir,
        lowpass_hz=args.lowpass_hz,
        zscore=args.zscore,
    )

    aligned, metrics = align_to_events(
        trace_df=trace,
        events_path=Path(args.events_csv),
        output_dir=output_dir,
        signal_column="dff_percent",
        window=(args.pre_event, args.post_event),
        baseline_window=(args.baseline_start, args.baseline_end),
    )

    summarize_metrics(metrics, output_dir)
    plot_event_averages(aligned, output_dir)

    print("Analysis complete.")
    print(f"Outputs saved to: {output_dir.resolve()}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze fiber photometry data from mtGCaMP6f recordings."
    )

    parser.add_argument("--photometry_csv", required=True, help="Path to photometry CSV.")
    parser.add_argument("--events_csv", required=True, help="Path to behavioral events CSV.")
    parser.add_argument("--output_dir", default="photometry_output", help="Output directory.")

    parser.add_argument("--lowpass_hz", type=float, default=10.0, help="Low-pass filter cutoff in Hz.")
    parser.add_argument("--pre_event", type=float, default=-2.0, help="Start of event window in seconds.")
    parser.add_argument("--post_event", type=float, default=5.0, help="End of event window in seconds.")
    parser.add_argument("--baseline_start", type=float, default=-2.0, help="Baseline window start in seconds.")
    parser.add_argument("--baseline_end", type=float, default=-0.5, help="Baseline window end in seconds.")
    parser.add_argument("--zscore", action="store_true", help="Also compute robust z-scored dF/F.")

    return parser


if __name__ == "__main__":
    parser = build_argparser()
    run_pipeline(parser.parse_args())
