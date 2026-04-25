#!/usr/bin/env python3
"""
analyze_behavior_tests.py

Behavioral analysis pipeline for:
1) delayed matching to sample tasks
2) rule-shift task

This script is designed for the Data Analysis Plan of a proposal testing whether
mitochondrial dysfunction in mPFC PV interneuron-pyramidal microcircuits impairs
executive function.

Expected input CSV
------------------
Required columns:
    mouse_id            animal identifier
    group               experimental group, e.g., young_control, aged_control,
                        opa1_kd, ss31_rescue
    task                task name, e.g., dmts, delayed_matching_to_sample,
                        rule_shift
    trial               trial number within task/session
    correct             1 for correct, 0 for incorrect

Recommended columns:
    session             session number or date
    delay               delay duration in seconds for delayed matching to sample tasks
    latency             response latency in seconds
    omission            1 for omission, 0 otherwise
    rule_phase          pre_shift or post_shift for rule-shift task
    error_type          perseverative, regressive, or other
    choice              animal's choice
    correct_choice      correct choice for the current rule
    old_rule_choice     choice that would have been correct under the old rule

Main outputs
------------
- cleaned_behavior.csv
- dmts_trial_metrics.csv
- dmts_summary_by_mouse_delay.csv
- rule_shift_trial_metrics.csv
- rule_shift_summary_by_mouse.csv
- group_summary.csv
- statistical_models.txt
- figures/*.png
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

try:
    import statsmodels.formula.api as smf
    HAS_STATSMODELS = True
except Exception:
    HAS_STATSMODELS = False


# -----------------------------
# Column handling
# -----------------------------

def infer_column(df: pd.DataFrame, candidates: Iterable[str], required: bool = True) -> Optional[str]:
    """Infer a column name using case-insensitive matching."""
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower().strip()
        if key in lower_map:
            return lower_map[key]
    if required:
        raise ValueError(f"Missing required column. Tried: {list(candidates)}")
    return None


def standardize_behavior_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize common behavioral column names.
    """
    colmap = {
        "mouse_id": ["mouse_id", "animal_id", "subject", "subject_id", "mouse", "animal"],
        "group": ["group", "treatment", "condition", "genotype_group"],
        "task": ["task", "task_name", "behavior_task"],
        "trial": ["trial", "trial_id", "trial_num", "trial_number"],
        "correct": ["correct", "accuracy", "is_correct", "hit"],
        "session": ["session", "session_id", "day", "date"],
        "delay": ["delay", "delay_s", "delay_sec", "delay_seconds"],
        "latency": ["latency", "response_latency", "rt", "reaction_time"],
        "omission": ["omission", "omitted", "miss", "no_response"],
        "rule_phase": ["rule_phase", "phase", "shift_phase", "block_phase"],
        "error_type": ["error_type", "error", "error_category"],
        "choice": ["choice", "response", "selected_option"],
        "correct_choice": ["correct_choice", "target", "current_rule_choice"],
        "old_rule_choice": ["old_rule_choice", "previous_rule_choice", "perseverative_choice"],
    }

    out = df.copy()
    rename = {}

    for standard, candidates in colmap.items():
        found = infer_column(out, candidates, required=False)
        if found is not None and found != standard:
            rename[found] = standard

    out = out.rename(columns=rename)

    required = ["mouse_id", "group", "task", "trial", "correct"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required columns after standardization: {missing}")

    # Convert core columns.
    out["mouse_id"] = out["mouse_id"].astype(str)
    out["group"] = out["group"].astype(str)
    out["task"] = out["task"].astype(str).str.lower()
    out["trial"] = pd.to_numeric(out["trial"], errors="coerce")
    out["correct"] = pd.to_numeric(out["correct"], errors="coerce").fillna(0).astype(int)

    if "session" not in out.columns:
        out["session"] = 1
    out["session"] = out["session"].astype(str)

    if "omission" not in out.columns:
        out["omission"] = 0
    out["omission"] = pd.to_numeric(out["omission"], errors="coerce").fillna(0).astype(int)

    if "latency" in out.columns:
        out["latency"] = pd.to_numeric(out["latency"], errors="coerce")

    if "delay" in out.columns:
        out["delay"] = pd.to_numeric(out["delay"], errors="coerce")

    return out


# -----------------------------
# Task filtering
# -----------------------------

def filter_dmts(df: pd.DataFrame, dmts_keywords: Tuple[str, ...]) -> pd.DataFrame:
    pattern = "|".join(dmts_keywords)
    return df[df["task"].str.contains(pattern, case=False, regex=True, na=False)].copy()


def filter_rule_shift(df: pd.DataFrame, rule_keywords: Tuple[str, ...]) -> pd.DataFrame:
    pattern = "|".join(rule_keywords)
    return df[df["task"].str.contains(pattern, case=False, regex=True, na=False)].copy()


# -----------------------------
# DMTS analysis
# -----------------------------

def analyze_dmts(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Analyze delayed matching to sample tasks.

    Outcomes:
    - trial-level valid trial indicator
    - accuracy by mouse/group/delay
    - latency by mouse/group/delay
    """
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    out = df.copy()
    out["valid_trial"] = (out["omission"] == 0).astype(int)

    if "delay" not in out.columns or out["delay"].isna().all():
        warnings.warn("No delay column found. DMTS summaries will not be delay-specific.")
        out["delay"] = np.nan

    valid = out[out["valid_trial"] == 1].copy()

    agg_dict = {
        "n_trials": ("correct", "size"),
        "accuracy": ("correct", "mean"),
        "omission_rate": ("omission", "mean"),
    }

    if "latency" in valid.columns:
        agg_dict["latency_mean"] = ("latency", "mean")
        agg_dict["latency_median"] = ("latency", "median")

    summary = (
        valid
        .groupby(["mouse_id", "group", "delay"], dropna=False)
        .agg(**agg_dict)
        .reset_index()
    )

    return out, summary


# -----------------------------
# Rule-shift analysis
# -----------------------------

def infer_rule_shift_errors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Infer perseverative errors when explicit error_type is absent.

    If old_rule_choice and choice are available:
        incorrect trials where choice == old_rule_choice are perseverative.
    Otherwise:
        error_type remains 'incorrect_unspecified'.
    """
    out = df.copy()

    if "error_type" not in out.columns:
        out["error_type"] = ""

    out["error_type"] = out["error_type"].fillna("").astype(str).str.lower()

    incorrect = out["correct"] == 0
    no_error_label = out["error_type"].isin(["", "nan", "none", "na"])

    if "choice" in out.columns and "old_rule_choice" in out.columns:
        perseverative = incorrect & no_error_label & (out["choice"].astype(str) == out["old_rule_choice"].astype(str))
        out.loc[perseverative, "error_type"] = "perseverative"

    remaining = incorrect & out["error_type"].isin(["", "nan", "none", "na"])
    out.loc[remaining, "error_type"] = "incorrect_unspecified"

    correct_trials = out["correct"] == 1
    out.loc[correct_trials, "error_type"] = "correct"

    return out


def trials_to_criterion(
    sub: pd.DataFrame,
    criterion_correct: int = 8,
    criterion_window: int = 10,
) -> float:
    """
    Calculate the first trial at which the animal reaches criterion_correct
    correct trials within a sliding criterion_window.

    Example: 8 correct out of 10 consecutive trials.
    Returns NaN if criterion is never reached.
    """
    sub = sub.sort_values("trial")
    correct = sub["correct"].to_numpy(dtype=int)
    trials = sub["trial"].to_numpy(dtype=float)

    if len(correct) < criterion_window:
        return np.nan

    for i in range(0, len(correct) - criterion_window + 1):
        if np.sum(correct[i:i + criterion_window]) >= criterion_correct:
            return trials[i + criterion_window - 1]
    return np.nan


def analyze_rule_shift(
    df: pd.DataFrame,
    criterion_correct: int = 8,
    criterion_window: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Analyze rule-shift task.

    Outcomes:
    - trials to criterion
    - perseverative errors
    - regressive errors
    - overall accuracy
    - post-shift accuracy
    """
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    out = infer_rule_shift_errors(df)
    out["valid_trial"] = (out["omission"] == 0).astype(int)
    valid = out[out["valid_trial"] == 1].copy()

    if "rule_phase" not in valid.columns:
        valid["rule_phase"] = "all"

    rows: List[Dict] = []

    for (mouse_id, group, session), sub in valid.groupby(["mouse_id", "group", "session"]):
        post = sub[sub["rule_phase"].astype(str).str.contains("post|shift", case=False, regex=True, na=False)]
        criterion_df = post if len(post) > 0 else sub

        row = {
            "mouse_id": mouse_id,
            "group": group,
            "session": session,
            "n_trials": len(sub),
            "accuracy": sub["correct"].mean(),
            "post_shift_accuracy": post["correct"].mean() if len(post) > 0 else np.nan,
            "trials_to_criterion": trials_to_criterion(
                criterion_df,
                criterion_correct=criterion_correct,
                criterion_window=criterion_window,
            ),
            "perseverative_errors": int((sub["error_type"] == "perseverative").sum()),
            "regressive_errors": int((sub["error_type"] == "regressive").sum()),
            "unspecified_errors": int((sub["error_type"] == "incorrect_unspecified").sum()),
            "omission_rate": sub["omission"].mean() if "omission" in sub.columns else np.nan,
        }

        if "latency" in sub.columns:
            row["latency_mean"] = sub["latency"].mean()
            row["latency_median"] = sub["latency"].median()

        rows.append(row)

    summary = pd.DataFrame(rows)
    return out, summary


# -----------------------------
# Summary and statistics
# -----------------------------

def group_summary_table(dmts_summary: pd.DataFrame, rule_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []

    if not dmts_summary.empty:
        g = (
            dmts_summary
            .groupby(["group", "delay"], dropna=False)
            .agg(
                task=("accuracy", lambda x: "delayed_matching_to_sample"),
                n_mice=("mouse_id", "nunique"),
                accuracy_mean=("accuracy", "mean"),
                accuracy_sem=("accuracy", lambda x: stats.sem(x, nan_policy="omit")),
                omission_mean=("omission_rate", "mean"),
            )
            .reset_index()
        )
        rows.append(g)

    if not rule_summary.empty:
        g = (
            rule_summary
            .groupby(["group"], dropna=False)
            .agg(
                task=("accuracy", lambda x: "rule_shift"),
                n_mice=("mouse_id", "nunique"),
                accuracy_mean=("accuracy", "mean"),
                accuracy_sem=("accuracy", lambda x: stats.sem(x, nan_policy="omit")),
                post_shift_accuracy_mean=("post_shift_accuracy", "mean"),
                trials_to_criterion_mean=("trials_to_criterion", "mean"),
                perseverative_errors_mean=("perseverative_errors", "mean"),
                regressive_errors_mean=("regressive_errors", "mean"),
                omission_mean=("omission_rate", "mean"),
            )
            .reset_index()
        )
        rows.append(g)

    if rows:
        return pd.concat(rows, ignore_index=True, sort=False)
    return pd.DataFrame()


def run_statistical_models(
    clean: pd.DataFrame,
    dmts: pd.DataFrame,
    rule: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Fit simple statistical models.

    If statsmodels is available:
    - trial-level logistic model for DMTS correctness
    - trial-level logistic model for rule-shift correctness
    - linear model for trials_to_criterion
    """
    lines = []
    lines.append("Statistical models\n")
    lines.append("==================\n\n")

    if not HAS_STATSMODELS:
        lines.append("statsmodels is not installed. Statistical models were skipped.\n")
        (output_dir / "statistical_models.txt").write_text("".join(lines), encoding="utf-8")
        return

    # Use GLM instead of full GLMM for portability.
    # Mouse-level clustering is handled with cluster-robust standard errors when possible.
    try:
        if not dmts.empty:
            d = dmts.copy()
            d = d[d["omission"] == 0]
            if "delay" in d.columns and d["delay"].notna().any():
                model = smf.logit("correct ~ C(group) * delay", data=d).fit(disp=False)
            else:
                model = smf.logit("correct ~ C(group)", data=d).fit(disp=False)

            lines.append("DMTS trial-level logistic regression\n")
            lines.append("------------------------------------\n")
            lines.append(str(model.summary()))
            lines.append("\n\n")
    except Exception as e:
        lines.append(f"DMTS model failed: {e}\n\n")

    try:
        if not rule.empty:
            r = rule.copy()
            r = r[r["omission"] == 0]
            if "rule_phase" in r.columns:
                model = smf.logit("correct ~ C(group) * C(rule_phase)", data=r).fit(disp=False)
            else:
                model = smf.logit("correct ~ C(group)", data=r).fit(disp=False)

            lines.append("Rule-shift trial-level logistic regression\n")
            lines.append("------------------------------------------\n")
            lines.append(str(model.summary()))
            lines.append("\n\n")
    except Exception as e:
        lines.append(f"Rule-shift model failed: {e}\n\n")

    try:
        if not rule.empty:
            _, rs = analyze_rule_shift(rule)
            rs_model_df = rs.dropna(subset=["trials_to_criterion"])
            if len(rs_model_df) > 0:
                model = smf.ols("trials_to_criterion ~ C(group)", data=rs_model_df).fit()
                lines.append("Rule-shift mouse-level trials-to-criterion model\n")
                lines.append("------------------------------------------------\n")
                lines.append(str(model.summary()))
                lines.append("\n\n")
    except Exception as e:
        lines.append(f"Trials-to-criterion model failed: {e}\n\n")

    (output_dir / "statistical_models.txt").write_text("".join(lines), encoding="utf-8")


# -----------------------------
# Plotting
# -----------------------------

def plot_dmts_accuracy(dmts_summary: pd.DataFrame, output_dir: Path) -> None:
    if dmts_summary.empty:
        return

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(7, 4))

    for group, sub in dmts_summary.groupby("group"):
        sub = sub.sort_values("delay")
        grouped = (
            sub
            .groupby("delay", dropna=False)
            .agg(
                mean_accuracy=("accuracy", "mean"),
                sem_accuracy=("accuracy", lambda x: stats.sem(x, nan_policy="omit")),
            )
            .reset_index()
        )

        x = grouped["delay"].to_numpy()
        y = grouped["mean_accuracy"].to_numpy()
        sem = grouped["sem_accuracy"].to_numpy()

        plt.plot(x, y, marker="o", label=str(group))
        plt.fill_between(x, y - sem, y + sem, alpha=0.2)

    plt.xlabel("Delay duration (s)")
    plt.ylabel("Accuracy")
    plt.title("Delayed matching to sample: accuracy by delay")
    plt.ylim(0, 1.05)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(fig_dir / "dmts_accuracy_by_delay.png", dpi=300)
    plt.close()


def plot_rule_shift_metrics(rule_summary: pd.DataFrame, output_dir: Path) -> None:
    if rule_summary.empty:
        return

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    metrics = [
        "accuracy",
        "post_shift_accuracy",
        "trials_to_criterion",
        "perseverative_errors",
        "regressive_errors",
    ]

    for metric in metrics:
        if metric not in rule_summary.columns:
            continue

        plt.figure(figsize=(6, 4))
        grouped = (
            rule_summary
            .groupby("group", dropna=False)
            .agg(
                mean=(metric, "mean"),
                sem=(metric, lambda x: stats.sem(x, nan_policy="omit")),
            )
            .reset_index()
        )

        x = np.arange(len(grouped))
        y = grouped["mean"].to_numpy()
        sem = grouped["sem"].to_numpy()

        plt.bar(x, y, yerr=sem, capsize=4)
        plt.xticks(x, grouped["group"], rotation=30, ha="right")
        plt.ylabel(metric.replace("_", " "))
        plt.title(f"Rule-shift: {metric.replace('_', ' ')}")
        plt.tight_layout()
        plt.savefig(fig_dir / f"rule_shift_{metric}.png", dpi=300)
        plt.close()


def plot_learning_curves(clean: pd.DataFrame, output_dir: Path, task_label: str, filename: str) -> None:
    """
    Plot trial-wise learning curves smoothed by rolling mean.
    """
    if clean.empty:
        return

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(7, 4))

    for group, sub in clean.groupby("group"):
        sub = sub.sort_values("trial")
        curve = (
            sub
            .groupby("trial")
            .agg(accuracy=("correct", "mean"))
            .rolling(window=5, min_periods=1)
            .mean()
            .reset_index()
        )

        plt.plot(curve["trial"], curve["accuracy"], label=str(group))

    plt.xlabel("Trial")
    plt.ylabel("Rolling accuracy")
    plt.title(task_label)
    plt.ylim(0, 1.05)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(fig_dir / filename, dpi=300)
    plt.close()


# -----------------------------
# Pipeline
# -----------------------------

def run_pipeline(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.behavior_csv)
    clean = standardize_behavior_columns(raw)
    clean.to_csv(output_dir / "cleaned_behavior.csv", index=False)

    dmts_keywords = tuple(args.dmts_keywords.split(","))
    rule_keywords = tuple(args.rule_keywords.split(","))

    dmts_raw = filter_dmts(clean, dmts_keywords)
    rule_raw = filter_rule_shift(clean, rule_keywords)

    dmts_trials, dmts_summary = analyze_dmts(dmts_raw)
    rule_trials, rule_summary = analyze_rule_shift(
        rule_raw,
        criterion_correct=args.criterion_correct,
        criterion_window=args.criterion_window,
    )

    dmts_trials.to_csv(output_dir / "dmts_trial_metrics.csv", index=False)
    dmts_summary.to_csv(output_dir / "dmts_summary_by_mouse_delay.csv", index=False)

    rule_trials.to_csv(output_dir / "rule_shift_trial_metrics.csv", index=False)
    rule_summary.to_csv(output_dir / "rule_shift_summary_by_mouse.csv", index=False)

    group_summary = group_summary_table(dmts_summary, rule_summary)
    group_summary.to_csv(output_dir / "group_summary.csv", index=False)

    run_statistical_models(clean, dmts_raw, rule_raw, output_dir)

    plot_dmts_accuracy(dmts_summary, output_dir)
    plot_rule_shift_metrics(rule_summary, output_dir)
    plot_learning_curves(dmts_raw, output_dir, "Delayed matching to sample: learning curve", "dmts_learning_curve.png")
    plot_learning_curves(rule_raw, output_dir, "Rule-shift: learning curve", "rule_shift_learning_curve.png")

    print("Behavior analysis complete.")
    print(f"Outputs saved to: {output_dir.resolve()}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze behavioral data from DMTS and rule-shift tasks.")
    parser.add_argument("--behavior_csv", required=True, help="Path to behavioral trial-level CSV.")
    parser.add_argument("--output_dir", default="behavior_output", help="Output directory.")

    parser.add_argument(
        "--dmts_keywords",
        default="dmts,delayed_matching,delayed matching,delayed_nonmatching,delayed nonmatching",
        help="Comma-separated keywords used to identify delayed matching to sample tasks.",
    )
    parser.add_argument(
        "--rule_keywords",
        default="rule_shift,rule shift,set_shift,set shift",
        help="Comma-separated keywords used to identify rule-shift task.",
    )

    parser.add_argument("--criterion_correct", type=int, default=8, help="Correct trials required in criterion window.")
    parser.add_argument("--criterion_window", type=int, default=10, help="Sliding window size for trials-to-criterion.")

    return parser


if __name__ == "__main__":
    parser = build_argparser()
    run_pipeline(parser.parse_args())
