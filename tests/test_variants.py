"""The ablation switches and the ES-MDA baseline."""
import dataclasses

import numpy as np
import pytest

from ensiol import EnsIOLConfig, ExperimentContext, SerialExecutor
from ensiol.esmda import ESMDA, ESMDAConfig


def _ctx(ctx, **changes):
    c = ExperimentContext(ctx.grid, ctx.prior, dataclasses.replace(ctx.config, **changes), verbose=False)
    c.test = ctx.test
    return c


def test_defaults_are_the_manuscript_settings():
    cfg = EnsIOLConfig()
    assert cfg.neighbor_metric == "cosine" and cfg.use_correction is True


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "noise_weighted"])
def test_neighbor_metrics_pick_the_requested_number(ctx, metric):
    c = _ctx(ctx, neighbor_metric=metric)
    case = c.test.case(0)
    cat, _ = c.starting_catalog()
    idx, _, _ = c.enscgp.neighbors(case.observation, cat, 60)
    assert idx.size == 60 and len(set(idx.tolist())) == 60


def test_unknown_metric_is_rejected(ctx):
    c = _ctx(ctx, neighbor_metric="manhattan")
    case = c.test.case(0)
    cat, _ = c.starting_catalog()
    with pytest.raises(ValueError):
        c.enscgp.neighbors(case.observation, cat, 10)


def test_growth_without_correction_runs_and_never_uses_the_surrogate(ctx):
    c = _ctx(ctx, use_correction=False)
    case = c.test.case(0)
    r = c.augment(case.observation, 0, truth_linear=case.truth_linear)
    assert r.n_added > 0 and np.all(np.isnan([h.nRMS_approx for h in r.growth.history]))


@pytest.mark.parametrize("init", ["random", "nearest"])
def test_esmda_cost_and_bounds(ctx, init):
    case = ctx.test.case(0)
    cat, _ = ctx.starting_catalog()
    es = ESMDAConfig(n_members=60, init=init)
    est, calls = ESMDA(ctx.forward, ctx.config, ctx.enscgp, es).run(case.observation, cat, 1, SerialExecutor())
    lo, hi = ctx.config.log_bounds
    assert calls == 60 * (len(es.alphas) - 1)
    assert est.Labels_est.shape[1] == 60 and est.Labels_est.min() >= lo and est.Labels_est.max() <= hi
    assert np.isfinite(est.nRMS)


def test_esmda_inflation_factors_must_sum_to_one_in_reciprocal():
    with pytest.raises(ValueError):
        ESMDAConfig(alphas=(2.0, 2.0, 2.0))
