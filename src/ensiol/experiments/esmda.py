"""Standard iterative ensemble inversion (ES-MDA) on the synthetic test set, scored like Table I."""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Sequence

import numpy as np

from ..config import EnsIOLConfig
from ..context import ExperimentContext
from ..esmda import ESMDA, ESMDAConfig
from ..forward import SerialExecutor
from .base import Experiment

INITS = ("random", "nearest")


class ESMDABaseline(Experiment):
    """One result file per test sample. ES-MDA never changes the catalog, so every sample starts from the same
    catalog (members identical to the sample's truth removed, as in the other experiments). The original-catalog
    arm (a single backward EnsCGP update) is recomputed here so that the comparison is self-contained."""

    def __init__(self, ctx: ExperimentContext, out_dir: str, es: ESMDAConfig = ESMDAConfig(), **kw):
        super().__init__(out_dir, **kw)
        assert ctx.test is not None, "context was built without a test set"
        self.ctx, self.es = ctx, es
        self.runners = {init: ESMDA(ctx.forward, ctx.config, ctx.enscgp, ESMDAConfig(es.n_members, es.alphas, init))
                        for init in INITS}
        os.makedirs(f"{out_dir}/per_sample", exist_ok=True)

    def item_path(self, idx) -> str:
        return f"{self.out_dir}/per_sample/sample_{idx:03d}.npz"

    def run_item(self, idx: int) -> dict:
        t0, ctx = time.time(), self.ctx
        case = ctx.test.case(idx)
        obs, truth = case.observation, case.truth_log10
        seed = ctx.config.base_seed + idx
        ex = SerialExecutor()
        base, _ = ctx.starting_catalog(case.truth_linear)
        out = dict(sample_idx=idx, seed=seed)
        s = ctx.scorer.score_catalog(base, obs, truth, seed, ex)
        out.update(orig_rms=s["rms"], orig_nrms_mor=s["nrms_mor"], orig_U=s["U"], orig_cov95=s["cov95"])
        for init, runner in self.runners.items():
            est, calls = runner.run(obs, base, seed, ex)
            sc = ctx.scorer.score_mean_model(est.Labels_est.mean(axis=1), obs, truth, nrms_mor=est.nRMS)
            sc.update(ctx.scorer.spread_metrics(est.Labels_est, truth))
            out.update({f"{init}_calls": calls, f"{init}_rms": sc["rms"], f"{init}_nrms_mor": sc["nrms_mor"],
                        f"{init}_nrms_rom": sc["nrms_rom"], f"{init}_U": sc["U"], f"{init}_cov95": sc["cov95"]})
        out["runtime_s"] = time.time() - t0
        return out

    def summary_line(self, r: dict) -> str:
        return (f"sample {int(r['sample_idx']):3d}  RMS original {float(r['orig_rms']):.3f} | ES-MDA random "
                f"{float(r['random_rms']):.3f} nearest {float(r['nearest_rms']):.3f}  ({float(r['runtime_s']):.0f} s)")

    def collect(self, items: Sequence[int]) -> None:
        recs = [dict(np.load(self.item_path(i))) for i in items if os.path.exists(self.item_path(i))]
        if not recs:
            print("no finished samples to collect", flush=True)
            return
        g = lambda k: np.array([float(r[k]) for r in recs])
        print(f"\ncollected {len(recs)} samples; ES-MDA: {self.es.n_members} members, alphas "
              f"{tuple(round(a, 3) for a in self.es.alphas)}", flush=True)
        print(f"{'arm':22s} {'calls':>6s} {'RMS':>6s} {'nRMS':>6s} {'U':>5s} {'cov95':>6s} {'RMS better than original':>26s}")
        rows = [["arm", "forward_calls", "RMS_mean", "RMS_median", "nRMS_mean", "nRMS_median", "U_mean", "cov95_mean",
                 "pct_RMS_better_than_original"]]
        arms = [("original catalog", "orig", np.zeros(len(recs)))] + \
               [(f"ES-MDA ({i} start)", i, g(f"{i}_calls")) for i in INITS]
        for name, key, calls in arms:
            rms, nr = g(f"{key}_rms"), g(f"{key}_nrms_mor")
            u, c = g(f"{key}_U"), g(f"{key}_cov95")
            better = 100 * np.mean(rms < g("orig_rms"))
            print(f"{name:22s} {calls.mean():6.0f} {rms.mean():6.3f} {nr.mean():6.2f} {u.mean():5.2f} {c.mean():6.2f} {better:25.0f}%")
            rows.append([name, calls.mean(), rms.mean(), np.median(rms), nr.mean(), np.median(nr), u.mean(), c.mean(), better])
        with open(f"{self.out_dir}/summary.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description="ES-MDA baseline on the synthetic test set.")
    p.add_argument("--data-dir", default="data/kilauea")
    p.add_argument("--out-dir", default="outputs/esmda")
    p.add_argument("--n-members", type=int, default=ESMDAConfig().n_members)
    p.add_argument("--samples", type=int, nargs="*", default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--collect-only", action="store_true")
    a = p.parse_args(argv)
    es = ESMDAConfig(n_members=a.n_members)
    ctx = ExperimentContext.from_data_dir(a.data_dir, with_test=True)
    os.makedirs(a.out_dir, exist_ok=True)
    exp = ESMDABaseline(ctx, a.out_dir, es, resume=not a.no_resume, workers=a.workers)
    items = list(range(len(ctx.test))) if a.samples is None else a.samples
    with open(f"{a.out_dir}/run_config.json", "w") as f:
        json.dump(dict(data_dir=a.data_dir, esmda=es.to_dict(), config=ctx.config.to_dict(),
                       ESTIMATOR="final ES-MDA ensemble"), f, indent=2)
    if not a.collect_only:
        exp.run(items)
    exp.collect(items)
    print(f"Done. Outputs in: {a.out_dir}/", flush=True)


if __name__ == "__main__":
    main()
