# Neurophysiology Analysis Code

This repository contains Python scripts for analyzing fiber photometry, behavioral task performance, and statistical outcomes for a research proposal on mitochondrial dysfunction in mPFC PV interneuron–pyramidal microcircuits.

## Project purpose

The analysis pipeline is designed to test whether mitochondrial dysfunction in the medial prefrontal cortex contributes to age-related impairment in executive-function-related circuit dynamics and cognitive behavior.

The code supports three main analysis components:

1. Fiber photometry analysis of mtGCaMP6f signals
2. Behavioral analysis of delayed matching to sample tasks and rule-shift tasks
3. Statistical analysis linking mitochondrial signals, behavioral outcomes, and experimental groups

## Files

### `analyze_fiber_photometry.py`

Analyzes mtGCaMP6f fiber photometry data.

Main functions:
- motion or reference correction using a 405 nm channel when available
- bleaching correction
- dF/F calculation
- event alignment
- trial-level response metrics
- group/event summary
- event-aligned plots

Expected input files:
- `photometry.csv`
- `events.csv`

Example:

```bash
python analyze_fiber_photometry.py \
  --photometry_csv photometry.csv \
  --events_csv events.csv \
  --output_dir photometry_output
```

### `analyze_behavior_tests.py`

Analyzes behavioral task data.

Supported tasks:
- delayed matching to sample tasks
- rule-shift task

Main outcomes:
- accuracy
- omission rate
- response latency
- delay-dependent performance
- trials to criterion
- perseverative errors
- regressive errors
- learning curves

Expected input file:
- `behavior_trials.csv`

Example:

```bash
python analyze_behavior_tests.py \
  --behavior_csv behavior_trials.csv \
  --output_dir behavior_output
```

### `run_statistical_analysis.py`

Runs statistical models using the outputs from the photometry and behavior scripts.

Main analyses:
- photometry response metrics by group and event
- delayed matching to sample accuracy by group and delay
- rule-shift performance by group and rule phase
- trials to criterion and error-type comparisons

Example:

```bash
python run_statistical_analysis.py \
  --photometry_metrics photometry_output/trial_metrics.csv \
  --behavior_trials behavior_output/cleaned_behavior.csv \
  --dmts_summary behavior_output/dmts_summary_by_mouse_delay.csv \
  --rule_summary behavior_output/rule_shift_summary_by_mouse.csv \
  --output_dir statistics_output
```

## Recommended input formats

### Photometry CSV

Required columns:

```text
time, signal_465
```

Optional column:

```text
reference_405
```

### Events CSV

Required columns:

```text
trial_id, event, time
```

Recommended columns:

```text
mouse_id, group, task, condition, correct
```

### Behavior CSV

Required columns:

```text
mouse_id, group, task, trial, correct
```

Recommended columns:

```text
session, delay, latency, omission, rule_phase, error_type, choice, correct_choice, old_rule_choice
```

## Dependencies

Install dependencies with:

```bash
pip install -r requirements.txt
```

Required packages:
- numpy
- pandas
- scipy
- matplotlib
- statsmodels

## Reproducibility

To reproduce the analyses:

1. Place raw photometry data, event files, and behavioral trial-level data in the repository folder.
2. Run `analyze_fiber_photometry.py` for mtGCaMP6f photometry data.
3. Run `analyze_behavior_tests.py` for behavioral task data.
4. Run `run_statistical_analysis.py` using the outputs generated from the first two scripts.
5. Use the generated CSV files and figures in the final report.

## Notes

This code is intended for proposal-style data analysis planning and reproducible workflow demonstration. It assumes standard CSV-formatted data and may require minor column-name adjustments depending on the actual acquisition system.
