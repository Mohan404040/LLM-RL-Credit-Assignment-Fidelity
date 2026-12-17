"""
fidelity.py — Credit-attribution estimators + ground-truth fidelity metrics.

The question this module answers: given trajectories from some policy, each
attribution method produces per-turn advantages A_t. The environments know
which turns are ACTUALLY causal. How well does each method's |A_t| identify
the causal turns, at what environment-call cost?

Attribution methods (all critic-free):
  * attribute_traj_uniform : GRPO-style smearing — one group-normalised return
                             broadcast to every turn. Zero extra env calls.
  * attribute_lambda_decay : lambda^(H-1-t) * normalised return. Zero extra calls.
  * attribute_mc_branch    : counterfactual branching. At each (selected) turn,
                             resample B alternative actions from the policy,
                             replay each branch to termination, and use the
                             branch-mean return as a counterfactual baseline:
                             A_t = R_traj - mean_b R_branch(t, b).
                             Costs ~ B * (H - t) extra env calls per branched
                             turn — reported explicitly.

Fidelity metrics (per trajectory, aggregated with means over a batch):
  * causal_auc     : AUC of |A_t| separating causal vs non-causal turns
                     (Mann-Whitney with tie correction). 0.5 = uninformative.
  * mass_on_causal : sum |A_t| over causal turns / sum |A_t| over all turns.
                     Compared against the chance level (#causal / H).
  * sign_accuracy  : on causal turns, sign(A_t) should be + when the taken
                     action was the good one and - otherwise.

All pure numpy — runs on CPU, no LLM required (pair with ScriptedPolicy for
fast unit tests; pass an LLM-backed `sample_action_fn` for the real thing).
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from credit_env import CreditEnv, BudgetMeter, TrajectoryLite


# ----------------------------------------------------------------------------
# Group utilities (GRPO-style normalisation)
# ----------------------------------------------------------------------------

def group_normalise(returns: Sequence[float]) -> np.ndarray:
    r = np.asarray(returns, dtype=np.float64)
    mu, sd = r.mean(), r.std()
    if sd < 1e-8:
        return np.zeros_like(r)
    return (r - mu) / sd


# ----------------------------------------------------------------------------
# Attribution methods -> per-turn advantage matrix  [n_traj, H]
# ----------------------------------------------------------------------------

def attribute_traj_uniform(trajs: List[TrajectoryLite], H: int) -> np.ndarray:
    A = group_normalise([tr.R for tr in trajs])
    return np.repeat(A[:, None], H, axis=1)


def attribute_lambda_decay(trajs: List[TrajectoryLite], H: int,
                           lam: float = 0.7) -> np.ndarray:
    A = group_normalise([tr.R for tr in trajs])
    w = np.array([lam ** (H - 1 - t) for t in range(H)])
    return A[:, None] * w[None, :]


def attribute_mc_branch(
    trajs: List[TrajectoryLite],
    H: int,
    env_factory: Callable[[int, Optional[BudgetMeter]], CreditEnv],
    sample_action_fn: Callable[[CreditEnv, str, int, int, int], str],
    B: int = 4,
    turns: Optional[Sequence[int]] = None,
    frozen_continuation: bool = True,
    paired_noise: bool = True,
    meter: Optional[BudgetMeter] = None,
    normalise: bool = True,
) -> np.ndarray:
    """Counterfactual branching attribution.

    sample_action_fn(env, obs, episode_seed, turn, branch_salt, hist) -> str.
      Samples the ALTERNATIVE action at the branch point (and, if
      frozen_continuation=False, the continuation too). `hist` is the list of
      (observation, action) pairs of the replayed prefix, so LLM-backed
      samplers can rebuild the full conversation. The salt lets stochastic
      policies decorrelate branches reproducibly.

    frozen_continuation:
      True  -> after the counterfactual action at turn t, REPLAY the agent's
               own actual actions for turns t+1..H-1 ("fixed-continuation
               replay", a la C3 / Exact-Is-Easier). Isolates the causal effect
               of the single action a_t: non-causal turns get exactly A_t = 0.
               Can be biased when later actual actions stop making sense in
               the counterfactual state — that bias is itself a research knob.
      False -> continuation is resampled from the policy. This estimates the
               advantage of the whole suffix from t (VinePPO-style state-value
               baseline): unbiased for state values, but smears outcome signal
               onto every turn BEFORE the pivotal one. Keep for ablations.

    turns: which turns to branch (None = all). Restricting this is exactly the
      "budgeted allocation" knob for Part II experiments.

    paired_noise: if True (default), branches share the trajectory's outcome-
      noise draw (common random numbers) so noise cancels inside A_t — a
      variance-reduction trick worth quantifying. If False, each branch
      redraws its noise (the realistic setting when the env noise cannot be
      replayed).

    Returns A[n_traj, H]; un-branched turns get 0 (i.e. no learning signal).
    """
    branch_turns = list(range(H)) if turns is None else sorted(set(turns))
    A = np.zeros((len(trajs), H), dtype=np.float64)

    for i, tr in enumerate(trajs):
        for t in branch_turns:
            branch_returns = []
            for b in range(B):
                env = env_factory(tr.seed, meter)
                salt0 = 10_000 * (t + 1) + 100 * (b + 1)
                if not paired_noise and getattr(env, "eps", 0.0) > 0.0:
                    env.resample_noise(salt0)
                # replay the shared prefix (charged: these are real env calls)
                obs = env.reset()
                hist = []
                for u in range(t):
                    hist.append((obs, tr.actions[u]))
                    obs = env.step(tr.actions[u]).obs
                # counterfactual action at turn t
                salt = salt0
                a = sample_action_fn(env, obs, tr.seed, t, salt, hist)
                hist.append((obs, a))
                res = env.step(a)
                obs, R = res.obs, res.reward
                u = t + 1
                while not res.done:
                    if frozen_continuation:
                        a = tr.actions[u]
                    else:
                        a = sample_action_fn(env, obs, tr.seed, u, salt, hist)
                    hist.append((obs, a))
                    res = env.step(a)
                    obs, R = res.obs, res.reward
                    u += 1
                branch_returns.append(R)
            A[i, t] = tr.R - float(np.mean(branch_returns))

    if normalise:
        sd = A.std()
        if sd > 1e-8:
            A = A / sd  # scale only: A_t = 0 must keep meaning "no causal effect"
    return A


# ----------------------------------------------------------------------------
# Fidelity metrics
# ----------------------------------------------------------------------------

def _auc_mannwhitney(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUC via rank-sum with average ranks for ties. 0.5 = chance."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    all_v = np.concatenate([pos, neg])
    order = np.argsort(all_v, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # average ranks for ties
    sv = all_v[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0  # 1-based avg rank
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


@dataclass
class FidelityReport:
    method: str
    causal_auc: float
    mass_on_causal: float
    mass_chance: float
    sign_accuracy: float
    extra_env_calls: int

    def row(self):
        return (f"{self.method:<18} AUC={self.causal_auc:5.3f}  "
                f"mass={self.mass_on_causal:5.3f} (chance {self.mass_chance:5.3f})  "
                f"sign={self.sign_accuracy:5.3f}  extra_calls={self.extra_env_calls}")


def fidelity(
    method_name: str,
    A: np.ndarray,                       # [n, H]
    trajs: List[TrajectoryLite],
    env_factory: Callable[[int, Optional[BudgetMeter]], CreditEnv],
    extra_env_calls: int = 0,
) -> FidelityReport:
    n, H = A.shape
    aucs, masses, chances, signs = [], [], [], []
    for i, tr in enumerate(trajs):
        env = env_factory(tr.seed, None)
        mask = np.array(env.causal_mask(), dtype=bool)
        mag = np.abs(A[i])
        aucs.append(_auc_mannwhitney(mag[mask], mag[~mask]))
        tot = mag.sum()
        masses.append(float(mag[mask].sum() / tot) if tot > 1e-12 else np.nan)
        chances.append(mask.mean())
        # sign accuracy on causal turns with a non-trivial signal
        for t in np.where(mask)[0]:
            if abs(A[i, t]) < 1e-9:
                continue
            took_good = (tr.parsed[t] == env.good_action(int(t)))
            signs.append(float((A[i, t] > 0) == took_good))
    return FidelityReport(
        method=method_name,
        causal_auc=float(np.nanmean(aucs)),
        mass_on_causal=float(np.nanmean(masses)),
        mass_chance=float(np.mean(chances)),
        sign_accuracy=float(np.mean(signs)) if signs else float("nan"),
        extra_env_calls=extra_env_calls,
    )


# ----------------------------------------------------------------------------
# Extra helpers for ablations & statistics notebooks
# ----------------------------------------------------------------------------

def per_traj_auc(A: np.ndarray, trajs, env_factory) -> np.ndarray:
    """Per-trajectory causal AUC values (for bootstrap CIs)."""
    out = []
    for i, tr in enumerate(trajs):
        env = env_factory(tr.seed, None)
        mask = np.array(env.causal_mask(), dtype=bool)
        mag = np.abs(A[i])
        out.append(_auc_mannwhitney(mag[mask], mag[~mask]))
    return np.asarray(out, dtype=np.float64)


def _rank_avg(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sv = x[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    rx, ry = _rank_avg(x), _rank_avg(y)
    sx, sy = rx.std(), ry.std()
    if sx < 1e-12 or sy < 1e-12:
        return float("nan")
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))


def magnitude_fidelity(A: np.ndarray, trajs, env_factory) -> float:
    """For graded-credit envs exposing causal_weights(): mean PER-EPISODE
    Spearman correlation between |A_t| on causal turns and the true weight.
    NOTE: at small branch counts B this is intrinsically noisy — |A_t| =
    w_t * X with X a binomial fraction — so per-episode Spearman plateaus
    well below 1 even for an exact counterfactual estimator. Use
    magnitude_fidelity_pooled for the clean protocol (E|A_t| is exactly
    proportional to w_t, so averaging over repeat episodes recovers order)."""
    vals = []
    for i, tr in enumerate(trajs):
        env = env_factory(tr.seed, None)
        if not hasattr(env, "causal_weights"):
            return float("nan")
        ct = env.causal_turns()
        w = np.array([env.causal_weights()[t] for t in ct])
        vals.append(spearman(np.abs(A[i, ct]), w))
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def magnitude_fidelity_pooled(A: np.ndarray, trajs, env_factory) -> float:
    """Pooled magnitude protocol: group episodes by env seed, average |A_t|
    within each group (E|A_t| = 2p(1-p) * w_t for additive graded envs, so
    the average is proportional to the true weight), then Spearman vs w_t
    per seed and mean across seeds. Requires repeat episodes per seed."""
    groups = {}
    for i, tr in enumerate(trajs):
        groups.setdefault(tr.seed, []).append(i)
    vals = []
    for seed, idxs in groups.items():
        env = env_factory(seed, None)
        if not hasattr(env, "causal_weights"):
            return float("nan")
        ct = env.causal_turns()
        w = np.array([env.causal_weights()[t] for t in ct])
        pooled = np.abs(A[idxs][:, ct]).mean(axis=0)
        vals.append(spearman(pooled, w))
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))
