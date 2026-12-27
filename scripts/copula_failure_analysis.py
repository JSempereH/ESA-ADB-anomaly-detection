#!/usr/bin/env python3
"""Why do the copula detectors collapse on Mission 1?

Reuses the walk-forward engine's fold construction, fit/calibration split, budget
calibration and metric, but scores every fold in a way that exposes WHICH stage breaks:

* ranking quality   -- threshold-free AUROC of the row scores, anomaly rows vs clean nominal rows
* calibration transfer -- alarm time-fraction / segments at the threshold chosen on the
                       calibration window (<= 2% by construction) vs what the held-out month gets
* oracle calibration -- same budget rule applied to the EVALUATION month's own scores
* F0.5 (anomalies only, event-wise corrected) for both the honest and the oracle threshold

Variants isolate one hypothesis each (see `VARIANTS`). Results are written as JSON; nothing
is appended to `data/experiments/results.jsonl` (this is a diagnostic, not a leaderboard run).

Usage:
    python scripts/copula_failure_analysis.py --mission 1 --variants TCopula,Kalman --out data/experiments/copula_diag/m1_tcopula.json
    python scripts/copula_failure_analysis.py --mission 2 --diag-channels --out ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import esa_adb.benchmark as B
from _processed_loader import load_from_processed
from esa_adb.evaluation import anomalies_only, evaluate_event_wise_corrected
from esa_adb.models.base import channel_matrix
from esa_adb.models.lightweight.gaussian_copula import GaussianCopulaDetector
from esa_adb.models.lightweight.t_copula import TCopulaDetector
from esa_adb.models.postprocess import PostprocessSpec
from esa_adb.models.runners import ScoreRunner, build_runners
from esa_adb.models.walk_forward import generate_walk_forward_folds
from esa_adb.preprocessing.labeling import filter_nominal_rows

BUDGETS = (5.0, 10.0, 20.0, 50.0)


class CopulaVariant(ScoreRunner):
    """A copula runner with one knob turned.

    df            None -> Gaussian copula, else Student-t with that df
    corr_reg      shrinkage toward the identity (1.0 == independence copula == ECOD-like sum of z^2)
    n_keep        score only a random subset of this many channels (dimensionality test)
    subset_seed   which random subset
    recenter      ORACLE diagnostic: shift each channel of calib/eval so its median matches the
                  fit window's median (uses the scored month's own median -> not deployable)
    ref_rows      max reference rows for the empirical CDF
    """

    def __init__(self, name, df=6.0, corr_reg=0.1, n_keep=None, subset_seed=0, recenter=False, ref_rows=20_000):
        super().__init__()
        self.name, self.df, self.corr_reg = name, df, corr_reg
        self.n_keep, self.subset_seed, self.recenter, self.ref_rows = n_keep, subset_seed, recenter, ref_rows
        self.cols = None
        self.fit_median = None

    def _select(self, X):
        if self.n_keep is None:
            return X
        if self.cols is None:
            rng = np.random.default_rng(self.subset_seed)
            self.cols = np.sort(rng.choice(X.shape[1], size=min(self.n_keep, X.shape[1]), replace=False))
        return X[:, self.cols]

    def update(self, fit_values):
        X = self._select(fit_values)
        cls = GaussianCopulaDetector if self.df is None else TCopulaDetector
        kw = {} if self.df is None else {"df": self.df}
        self.online_model = cls(corr_reg=self.corr_reg, max_reference_rows=self.ref_rows, **kw).fit(X)
        self.fit_median = np.median(X, axis=0)

    def score_rows(self, values):
        X = self._select(values)
        if self.recenter:
            X = X - (np.median(X, axis=0) - self.fit_median)
        return self.online_model.score(X)


def make_runner(name: str, n_channels: int):
    if name == "TCopula":
        return CopulaVariant(name, df=6.0)
    if name == "GaussCopula":
        return CopulaVariant(name, df=None)
    if name == "Indep":  # copula machinery with the correlation switched off
        return CopulaVariant(name, df=None, corr_reg=1.0)
    if name.startswith("GaussReg"):  # GaussReg0.5
        return CopulaVariant(name, df=None, corr_reg=float(name.removeprefix("GaussReg")))
    if name.startswith("TReg"):
        return CopulaVariant(name, df=6.0, corr_reg=float(name.removeprefix("TReg")))
    if name.startswith("GaussSub"):  # GaussSub47s0 -> 47 random channels, subset seed 0
        k, s = name.removeprefix("GaussSub").split("s")
        return CopulaVariant(name, df=None, n_keep=int(k), subset_seed=int(s))
    if name == "GaussRecenter":
        return CopulaVariant(name, df=None, recenter=True)
    if name == "Kalman":
        return build_runners(["KalmanLocalTrend"], n_channels, {}, None)["KalmanLocalTrend"]
    if name == "ECOD":
        return build_runners(["PyOD-ECOD"], n_channels, {}, None)["PyOD-ECOD"]
    raise ValueError(name)


def _row_flags(data, times: np.ndarray):
    """(anomaly_rows, clean_nominal_rows) boolean masks over `times`, any target channel."""
    lab = data.labels_long.filter(pl.col("channel").is_in(data.target_channels))
    anom_t = lab.filter(pl.col("category_code") == 1)["time"].unique().to_numpy()
    any_t = lab["time"].unique().to_numpy()
    return np.isin(times, anom_t), ~np.isin(times, any_t)


def _auroc(score: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> float | None:
    if pos.sum() == 0 or neg.sum() == 0:
        return None
    s = np.concatenate([score[pos], score[neg]])
    r = rankdata(s)
    n1, n0 = int(pos.sum()), int(neg.sum())
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _alarm_stats(scores, times, thr, alpha, pp):
    pred = B._predict(scores, thr, alpha, pp)
    from esa_adb.models.postprocess import _segments

    return pred, float(pred.mean()), int(len(_segments(pred)[0]))


def _fold_start(data, args):
    """Match the protocol of the logged runs: Mission 2 walks the full history (41 folds), the
    Mission 1 out-of-domain runs walk only the designated test period (83 folds)."""
    mode = args.history or ("full" if data.mission == 2 else "test")
    return data.config.split.train_start if mode == "full" else data.config.split.test_start


def run(args) -> dict:
    B.log_experiment = lambda **k: "nolog"
    data = load_from_processed(args.mission)
    n_ch = len(data.input_channels)
    pp = PostprocessSpec()
    anom_events = anomalies_only(data.events)
    runners = {v: make_runner(v, n_ch) for v in args.variants}
    folds = list(
        generate_walk_forward_folds(
            _fold_start(data, args), data.config.split.test_end,
            step_months=1, window="sliding", sliding_window_months=1,
        )
    )
    if args.max_folds:
        folds = folds[: args.max_folds]
    out: dict = {"mission": args.mission, "variants": {v: [] for v in runners}, "n_channels": n_ch}
    t_all = time.time()
    for fold in folds:
        train_df = B._load_slice(data, fold.train_start, fold.train_end)
        eval_df = B._load_slice(data, fold.eval_start, fold.eval_end)
        if train_df.height < 300 or eval_df.height < 200:
            continue
        split_point = train_df["time"].min() + (train_df["time"].max() - train_df["time"].min()) * 2 / 3
        fit_df = train_df.filter(pl.col("time") < split_point)
        calib_df = train_df.filter(pl.col("time") >= split_point)
        if fit_df.height < 300 or calib_df.height < 200:
            continue
        fit_v = channel_matrix(fit_df, data.input_channels)
        calib_v = channel_matrix(calib_df, data.input_channels)
        eval_v = channel_matrix(eval_df, data.input_channels)
        calib_t, eval_t = calib_df["time"].to_numpy(), eval_df["time"].to_numpy()
        pos, neg = _row_flags(data, eval_t)
        n_anom_events = anom_events.filter(
            (pl.col("EndTime") >= eval_t.min()) & (pl.col("StartTime") <= eval_t.max())
        ).height
        for name, runner in runners.items():
            t0 = time.time()
            calib_s, eval_s = runner.online_scores(fit_v, calib_v, eval_v)
            rec = {
                "fold": fold.fold_index, "eval_start": str(fold.eval_start.date()),
                "n_anom_events": n_anom_events, "n_anom_rows": int(pos.sum()),
                "auroc": _auroc(eval_s, pos, neg), "auroc_calib_vs_eval_shift": None,
                "score_med_calib": float(np.median(calib_s)), "score_med_eval": float(np.median(eval_s)),
                "score_p99_calib": float(np.quantile(calib_s, 0.99)), "score_p99_eval": float(np.quantile(eval_s, 0.99)),
                "budgets": {},
            }
            for b in BUDGETS:
                thr, alpha = B._calibrate(calib_s, calib_t, None, data.events, pp, "budget", b)
                pred, frac, nseg = _alarm_stats(eval_s, eval_t, thr, alpha, pp)
                _, cfrac, cseg = _alarm_stats(calib_s, calib_t, thr, alpha, pp)
                ewc = evaluate_event_wise_corrected(pred, eval_t, anom_events, beta=0.5)
                othr, oalpha = B._calibrate(eval_s, eval_t, None, data.events, pp, "budget", b)
                opred, ofrac, oseg = _alarm_stats(eval_s, eval_t, othr, oalpha, pp)
                oewc = evaluate_event_wise_corrected(opred, eval_t, anom_events, beta=0.5)
                rec["budgets"][str(int(b))] = {
                    "calib_frac": cfrac, "calib_seg": cseg, "eval_frac": frac, "eval_seg": nseg,
                    "f": ewc["f_beta"], "recall": ewc["recall"], "precision": ewc["precision"], "n_events": ewc["n_events"],
                    "oracle_frac": ofrac, "oracle_seg": oseg, "oracle_f": oewc["f_beta"], "oracle_recall": oewc["recall"],
                }
            rec["sec"] = time.time() - t0
            out["variants"][name].append(rec)
        if args.verbose:
            print(f"fold {fold.fold_index} {fold.eval_start.date()} done [{time.time() - t_all:.0f}s]", flush=True)
    out["summary"] = {v: summarize(recs) for v, recs in out["variants"].items()}
    return out


def summarize(recs: list[dict]) -> dict:
    s: dict = {"n_folds": len(recs)}
    aucs = [r["auroc"] for r in recs if r["auroc"] is not None]
    s["auroc_mean"] = float(np.mean(aucs)) if aucs else None
    s["auroc_median"] = float(np.median(aucs)) if aucs else None
    s["n_auroc_folds"] = len(aucs)
    for b in ("5", "10", "20", "50"):
        sc = [r["budgets"][b] for r in recs if r["budgets"][b]["n_events"] > 0]
        s[f"b{b}"] = {
            "macro_f": float(np.mean([x["f"] for x in sc])) if sc else None,
            "macro_oracle_f": float(np.mean([x["oracle_f"] for x in sc])) if sc else None,
            "recall": float(np.mean([x["recall"] for x in sc])) if sc else None,
            "mean_eval_frac_all_folds": float(np.mean([r["budgets"][b]["eval_frac"] for r in recs])),
            "mean_calib_frac_all_folds": float(np.mean([r["budgets"][b]["calib_frac"] for r in recs])),
            "mean_oracle_frac_all_folds": float(np.mean([r["budgets"][b]["oracle_frac"] for r in recs])),
            "frac_folds_eval_frac_gt_10pct": float(np.mean([r["budgets"][b]["eval_frac"] > 0.10 for r in recs])),
            "n_scored_folds": len(sc),
        }
    return s


# ----------------------------------------------------------------------------------------------
# Per-channel / matrix diagnostics for the copula itself
# ----------------------------------------------------------------------------------------------
def diag_channels(args) -> dict:
    data = load_from_processed(args.mission)
    chans = data.input_channels
    folds = list(
        generate_walk_forward_folds(
            _fold_start(data, args), data.config.split.test_end,
            step_months=1, window="sliding", sliding_window_months=1,
        )
    )
    rows = []
    for fold in folds:
        train_df = B._load_slice(data, fold.train_start, fold.train_end)
        eval_df = B._load_slice(data, fold.eval_start, fold.eval_end)
        if train_df.height < 300 or eval_df.height < 200:
            continue
        sp = train_df["time"].min() + (train_df["time"].max() - train_df["time"].min()) * 2 / 3
        fit_df = train_df.filter(pl.col("time") < sp)
        calib_df = train_df.filter(pl.col("time") >= sp)
        if fit_df.height < 300 or calib_df.height < 200:
            continue
        fit_v = channel_matrix(fit_df, chans)
        calib_v = channel_matrix(calib_df, chans)
        eval_v = channel_matrix(eval_df, chans)
        m = GaussianCopulaDetector().fit(fit_v)
        r = m.reference_.shape[0]
        # correlation matrix actually used (recompute: corr_inv_ is its inverse)
        corr = np.linalg.inv(m.corr_inv_)
        eig = np.linalg.eigvalsh(corr)
        uniq = np.array([len(np.unique(m.reference_[:, c])) for c in range(len(chans))])

        def saturation(X):
            u = m._pit_u(X)
            return ((u <= 1.0 / r + 1e-12) | (u >= 1 - 1e-6)).mean(axis=0)

        def contrib(X):
            z = m._pit_z(X)
            w = z @ m.corr_inv_
            return (z * w)  # per-row, per-channel contribution to d2 (sums to d2)

        c_eval = contrib(eval_v)
        d2 = c_eval.sum(axis=1)
        top = d2 >= np.quantile(d2, 0.98)
        rows.append({
            "fold": fold.fold_index, "eval_start": str(fold.eval_start.date()),
            "eig_min": float(eig.min()), "eig_max": float(eig.max()),
            "eff_rank": float(eig.sum() ** 2 / (eig ** 2).sum()),
            "cond_inv": float(m.corr_inv_.diagonal().max()),
            "median_d2_over_d_fit": float(np.median(m.score(fit_v)) ),
            "median_d2_calib": float(np.median(m.score(calib_v))), "median_d2_eval": float(np.median(m.score(eval_v))),
            "n_const_ref_channels": int((uniq <= 1).sum()), "n_low_card_channels(<=20)": int((uniq <= 20).sum()),
            "sat_fit": saturation(fit_v).tolist(), "sat_calib": saturation(calib_v).tolist(), "sat_eval": saturation(eval_v).tolist(),
            "top2pct_contrib_share": (c_eval[top].sum(axis=0) / c_eval[top].sum()).tolist(),
            "corr_offdiag_abs_mean": float(np.abs(corr[np.triu_indices(len(chans), 1)]).mean()),
        })
        if args.verbose:
            print(f"diag fold {fold.fold_index} {fold.eval_start.date()}", flush=True)
    return {"mission": args.mission, "channels": chans, "folds": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mission", type=int, required=True, choices=[1, 2])
    ap.add_argument("--variants", default="TCopula")
    ap.add_argument("--max-folds", type=int, default=None)
    ap.add_argument("--history", choices=["full", "test"], default=None, help="default: full for M2, test for M1 (as logged)")
    ap.add_argument("--diag-channels", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    args.variants = [v for v in args.variants.split(",") if v]
    res = diag_channels(args) if args.diag_channels else run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=str))
    if "summary" in res:
        print(json.dumps(res["summary"], indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
