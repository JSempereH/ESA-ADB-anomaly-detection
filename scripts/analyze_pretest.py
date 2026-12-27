#!/usr/bin/env python3
"""Held-out replication on Mission 1's pre-test period (2000-2007).

The shortlist (WindowKNN-typed-knnlid, WindowKNN-generic-knn, WindowKNN-typed-knn) was chosen by
looking at the Mission 1 test-period and Mission 2 results, so those numbers are contaminated by
selection. The pre-test period was never evaluated by any run before this one.

DEVIATION (declared): the ECOD/HeterogeneousFusion run was stopped by the user, so ECOD only exists at
budgets 5 and 10 here; the comparison is therefore run with `--budgets 5,10` for every model.

Rule, fixed BEFORE running (mean over budgets 5/10/20/50, anomalies-only macro F0.5):
  a candidate is CONFIRMED iff its paired fold-bootstrap P(> PyOD-ECOD) >= 0.90 on this period
  AND it spends <= 10 % of the timeline in alarm. Otherwise it is NOT confirmed. No tuning
  and no new candidates are added after seeing these results.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_leaderboard as A

ROOT = Path(__file__).resolve().parent.parent
REF = "PyOD-ECOD"
CANDIDATES = ["WindowKNN-typed-knnlid", "WindowKNN-generic-knn", "WindowKNN-typed-knn"]


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default="5,10,20,50")
    budgets = tuple(float(b) for b in ap.parse_args().budgets.split(","))
    A.BUDGETS = budgets
    runs = {k: v for k, v in A.load_runs(1, period="pretest").items() if k[1] in budgets}
    table = A.bootstrap_table(runs, 5000, 0)
    ref = table["boot"][REF]
    lines = [
        "# Held-out replication: Mission 1 pre-test period", "",
        f"{table['n_anomaly_folds']} folds with a real anomaly. Reference `{REF}`. Candidate is **confirmed** iff P(>ref) >= 0.90 and <= 10 % time in alarm.", "",
        f"Budgets compared: {', '.join(str(int(b)) for b in budgets)} (every model on the same budgets).", "",
        "| Model | mean over budgets [95% CI] | % in alarm | P(>ref) | confirmed |", "|---|---|---|---|---|",
    ]
    for n, s in sorted(table["models"].items(), key=lambda kv: -kv[1]["mean_over_budgets"]):
        p = None if n == REF else float(np.mean(table["boot"][n] > ref))
        ok = n in CANDIDATES and p is not None and p >= 0.90 and s["alarm_time_fraction"] <= 0.10
        lines.append(
            f"| `{n}` | {s['mean_over_budgets']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}] | {100 * s['alarm_time_fraction']:.1f}% | "
            f"{'-' if p is None else f'{p:.2f}'} | {'**yes**' if ok else ('no' if n in CANDIDATES else '')} |"
        )
    text = "\n".join(lines) + "\n"
    (ROOT / "docs/pretest_replication.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
