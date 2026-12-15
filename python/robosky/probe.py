"""Zero-Failure-Data VLA Support Probe & Statistical Audit Primitives.

Implements RoboSky's core representation & motor commitment probe:
  OOD(o) = (d_VLM(o) > tau_vlm_q95) OR (m1(o) < tau_m1_q05) OR (m1(o) > tau_m1_q95)

All thresholds are calibrated strictly from normal demonstrations / in-distribution
trajectories using finite-sample conformal quantile adjustment (0 failure labels).
Includes paired DeLong ROC-AUC tests, exact McNemar tests, Holm-Bonferroni correction,
multi-bandwidth RBF STAC-MMD baseline, and expected cost modeling E[Cost(C)].
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


def cosine_knn_distance(ref_feats: np.ndarray, query_feats: np.ndarray, k: int = 5, loo: bool = False) -> np.ndarray:
    """Mean cosine distance to k nearest neighbors in the normal reference manifold."""
    rn = ref_feats / np.maximum(np.linalg.norm(ref_feats, axis=1, keepdims=True), 1e-8)
    qn = query_feats / np.maximum(np.linalg.norm(query_feats, axis=1, keepdims=True), 1e-8)
    sim = qn @ rn.T
    if loo:
        np.fill_diagonal(sim, -2.0)
    kk = max(1, min(k, rn.shape[0] - (1 if loo else 0)))
    return 1.0 - np.partition(sim, -kk, axis=1)[:, -kk:].mean(axis=1)


def single_pass_motor_commitment(actions: np.ndarray, horizon: int = 16, arm_dims: int = 14) -> np.ndarray:
    """Single-pass (k=0) action-chunk path length over first `horizon` arm joint steps.

    Captures both support-escape mode collapse (m1 -> 0) and contact-jam thrashing (m1 spikes).
    Accepts shape (N, H, D) or (N, K, H, D).
    """
    a = np.asarray(actions, dtype=np.float64)
    if a.ndim == 4:
        a = a[:, 0]
    sub = a[:, :horizon, :arm_dims]
    return np.linalg.norm(sub[:, 1:, :] - sub[:, :-1, :], axis=-1).sum(axis=-1)


def conformal_quantile(values: np.ndarray, q: float, upper: bool = True) -> float:
    """Finite-sample conformal quantile adjustment on n normal calibration samples."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if upper:
        level = min(1.0, math.ceil((n + 1) * q) / n)
    else:
        level = max(0.0, math.floor((n + 1) * q) / n)
    return float(np.quantile(arr, level))


@dataclass
class ProbeThresholds:
    tau_vlm: float
    tau_m1_low: float
    tau_m1_high: float
    m1_median: float
    m1_iqr: float


class ZeroFailureSupportProbe:
    """Calibrates and evaluates the bimodal zero-failure support probe."""

    def __init__(self, k_neighbors: int = 5, q_high: float = 0.95, q_low: float = 0.05, use_vlm: bool = True):
        self.k_neighbors = k_neighbors
        self.q_high = q_high
        self.q_low = q_low
        self.use_vlm = use_vlm
        self.ref_vlm: np.ndarray | None = None
        self.thresholds: ProbeThresholds | None = None

    def fit(self, demo_vlm_feats: np.ndarray, demo_m1: np.ndarray) -> ProbeThresholds:
        """Fit strictly on normal demonstration / pre-attempt frames (0 failure data)."""
        self.ref_vlm = np.asarray(demo_vlm_feats, dtype=np.float32)
        m_ref = np.asarray(demo_m1, dtype=np.float64)
        v_loo = cosine_knn_distance(self.ref_vlm, self.ref_vlm, k=self.k_neighbors, loo=True)
        self.thresholds = ProbeThresholds(
            tau_vlm=conformal_quantile(v_loo, self.q_high, upper=True),
            tau_m1_low=conformal_quantile(m_ref, self.q_low, upper=False),
            tau_m1_high=conformal_quantile(m_ref, self.q_high, upper=True),
            m1_median=float(np.median(m_ref)),
            m1_iqr=float(max(np.quantile(m_ref, 0.75) - np.quantile(m_ref, 0.25), 1e-4)),
        )
        return self.thresholds

    def score(self, query_vlm_feats: np.ndarray, query_m1: np.ndarray) -> dict[str, np.ndarray]:
        assert self.ref_vlm is not None and self.thresholds is not None, "Call fit() first."
        d_vlm = cosine_knn_distance(self.ref_vlm, np.asarray(query_vlm_feats, dtype=np.float32), k=self.k_neighbors)
        m1 = np.asarray(query_m1, dtype=np.float64)
        t = self.thresholds
        vlm_ood = (d_vlm > t.tau_vlm) if self.use_vlm else np.zeros(len(m1), dtype=bool)
        m1_low = m1 < t.tau_m1_low
        m1_high = m1 > t.tau_m1_high
        ood = vlm_ood | m1_low | m1_high
        two_sided_m1 = np.abs(m1 - t.m1_median) / t.m1_iqr
        return {
            "d_vlm": d_vlm,
            "m1": m1,
            "two_sided_m1": two_sided_m1,
            "vlm_ood": vlm_ood,
            "m1_freeze": m1_low,
            "m1_thrash": m1_high,
            "ood": ood,
        }


def rbf_mmd2_unbiased(X: np.ndarray, Y: np.ndarray, sigmas=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0)) -> float:
    """Multi-bandwidth unbiased RBF MMD^2 for trajectory-level STAC comparison."""
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    k = X.shape[0]
    dxx = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    dyy = np.sum((Y[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
    dxy = np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
    scale = max(float(np.median(dxy)), 1e-6)
    dxx_n, dyy_n, dxy_n = dxx / scale, dyy / scale, dxy / scale
    mmd2 = 0.0
    for s in sigmas:
        g = 1.0 / (2.0 * s * s)
        Kxx, Kyy, Kxy = np.exp(-g * dxx_n), np.exp(-g * dyy_n), np.exp(-g * dxy_n)
        np.fill_diagonal(Kxx, 0.0)
        np.fill_diagonal(Kyy, 0.0)
        mmd2 += (Kxx.sum() + Kyy.sum()) / (k * (k - 1)) - 2.0 * Kxy.mean()
    return float(max(mmd2 / len(sigmas), 0.0))


def delong_paired_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> tuple[float, float, float]:
    """Exact paired DeLong test for two correlated ROC-AUCs (returns diff, z, two-sided p)."""
    y = np.asarray(y_true, dtype=int)
    sa, sb = np.asarray(score_a, dtype=float), np.asarray(score_b, dtype=float)
    pos, neg = y == 1, y == 0
    mp, nn = int(pos.sum()), int(neg.sum())
    if mp < 2 or nn < 2:
        return float("nan"), float("nan"), float("nan")

    def _struct(s):
        c = (s[pos][:, None] > s[neg][None, :]).astype(float) + 0.5 * (s[pos][:, None] == s[neg][None, :]).astype(float)
        return float(c.mean()), c.mean(1), c.mean(0)

    aa, v10a, v01a = _struct(sa)
    ab, v10b, v01b = _struct(sb)
    var = float(np.var(v10a - v10b, ddof=1) / mp + np.var(v01a - v01b, ddof=1) / nn)
    if var <= 1e-15:
        return aa - ab, 0.0, 1.0
    z = (aa - ab) / math.sqrt(var)
    return aa - ab, z, math.erfc(abs(z) / math.sqrt(2.0))


def mcnemar_exact_p(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0)


def holm_bonferroni(pvals: list[float] | np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - rank)))
        adj[idx] = val
        prev = val
    return adj


def expected_cost(success_rate: float, mean_recovery_s: float, human_cost_s: float) -> float:
    """Expected total cost per failure: E[Cost(C)] = E[T_rec] + (1 - Succ) * C."""
    return float(mean_recovery_s + (1.0 - success_rate) * human_cost_s)
