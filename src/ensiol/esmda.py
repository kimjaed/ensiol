"""Standard iterative ensemble inversion (ES-MDA) as a baseline.

The ensemble smoother with multiple data assimilation (Emerick and Reynolds, 2013) assimilates the observation
``n_a`` times with the noise covariance inflated by ``alpha_i`` (``sum(1 / alpha_i) = 1``). It starts from a fixed
ensemble of ``n_members`` catalog models and never adds anything to the catalog. The first iteration needs the
responses of the starting members, which the catalog already stores, so only iterations 2..n_a call the forward
operator: ``n_members * (n_a - 1)`` calls. With ``n_members = 500`` and ``n_a = 4`` that is 1,500 calls, the cost of
EnsIOL. The responses of the final ensemble are simulated only to report the misfit, as for every other method.

Updated log resistivities are clipped to the physical bounds, as the other methods keep models within them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple

import numpy as np
from scipy.linalg import solve

from .catalog import Catalog
from .config import EnsIOLConfig
from .data import Observation
from .enscgp import EnsCGP, Estimate
from .forward import MTForward1D


@dataclass(frozen=True)
class ESMDAConfig:
    n_members: int = 500
    alphas: Tuple[float, ...] = (28.0 / 3.0, 7.0, 4.0, 2.0)     # Emerick and Reynolds' choice for four assimilations
    init: str = "random"        # "random": members drawn at random from the catalog; "nearest": the members closest
                                # to the observation (the ensemble the EnsCGP update uses)
    seed_offset: int = 20_000_000

    def __post_init__(self):
        if not np.isclose(sum(1.0 / a for a in self.alphas), 1.0):
            raise ValueError("the inflation factors must satisfy sum(1/alpha) = 1")
        if self.init not in ("random", "nearest"):
            raise ValueError(self.init)

    def to_dict(self) -> dict:
        return asdict(self)


class ESMDA:
    def __init__(self, forward: MTForward1D, config: EnsIOLConfig, enscgp: EnsCGP, es: ESMDAConfig = ESMDAConfig()):
        self.forward, self.config, self.enscgp, self.es = forward, config, enscgp, es

    def run(self, obs: Observation, catalog: Catalog, seed: int, executor) -> Tuple[Estimate, int]:
        """Returns the final ensemble as an :class:`Estimate` and the number of forward calls the method needed."""
        es, noise = self.es, self.config.noise
        rng = np.random.default_rng(seed + es.seed_offset)
        N = min(es.n_members, catalog.n)
        cat_A, cat_P = catalog.interp_to_real(obs.freqs)
        if es.init == "nearest":
            idx = self.enscgp.neighbors(obs, catalog, N)[0]
        else:
            idx = rng.choice(catalog.n, size=N, replace=False)
        X = catalog.Labels[:, idx].copy()
        D = np.vstack([cat_A[:, idx], cat_P[:, idx]])
        lo, hi = self.config.log_bounds
        sigma = np.concatenate([noise.app_res_sigma * np.ones(obs.n_freqs), noise.phase_sigma * np.ones(obs.n_freqs)])
        y = obs.stacked[:, None]
        calls = 0
        for i, alpha in enumerate(es.alphas):
            if i > 0:
                _, _, A_obs, P_obs = self.forward.simulate_two_grids(X, catalog.ens_freqs, obs.freqs, executor)
                D = np.vstack([A_obs, P_obs])
                calls += N
            Y = y + np.sqrt(alpha) * sigma[:, None] * rng.standard_normal(D.shape)
            dM = X - X.mean(axis=1, keepdims=True)
            dD = D - D.mean(axis=1, keepdims=True)
            C_md = dM @ dD.T / (N - 1)
            C_dd = dD @ dD.T / (N - 1)
            A = C_dd + np.diag(alpha * sigma ** 2 + 1e-12)
            X = np.clip(X + C_md @ solve(A, Y - D), lo, hi)
        _, _, A_obs, P_obs = self.forward.simulate_two_grids(X, catalog.ens_freqs, obs.freqs, executor)
        nrms = self.enscgp.nrms(obs, A_obs.mean(axis=1), P_obs.mean(axis=1))
        return Estimate(X, A_obs, P_obs, nrms, N), calls
