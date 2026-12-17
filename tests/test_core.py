import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib"))

import numpy as np
from credit_env import (PivotalChoiceEnv, KeyDoorEnv, ScriptedPolicy,
                        run_scripted_episode, BudgetMeter)
from fidelity import (attribute_traj_uniform, attribute_lambda_decay,
                      attribute_mc_branch, fidelity)

H = 6
N_EP = 300


def test_determinism_and_replay():
    for cls in (PivotalChoiceEnv, KeyDoorEnv):
        pol = ScriptedPolicy(p_good=0.6)
        tr1 = run_scripted_episode(cls, seed=42, policy=pol, H=H)
        tr2 = run_scripted_episode(cls, seed=42, policy=pol, H=H)
        assert tr1.actions == tr2.actions and tr1.R == tr2.R, cls.__name__
        env = cls(seed=42, H=H)
        tr3 = env.rollout(tr1.actions)
        assert tr3.R == tr1.R and tr3.parsed == tr1.parsed, cls.__name__
    print("PASS determinism + replay")


def test_analytic_success_pivotal():
    for p in (0.3, 0.7):
        pol = ScriptedPolicy(p_good=p)
        # scripted policy picks the GOOD action w.p. p; on PivotalChoice the
        # good action == correct arm, so P(success) = p exactly.
        wins = np.mean([run_scripted_episode(PivotalChoiceEnv, s, pol, H=H).R
                        for s in range(N_EP)])
        assert abs(wins - p) < 0.08, (p, wins)
    print("PASS PivotalChoice analytic success rate")


def test_keydoor_success_rate():
    p = 0.7
    pol = ScriptedPolicy(p_good=p)
    wins = np.mean([run_scripted_episode(KeyDoorEnv, s, pol, H=H).R
                    for s in range(N_EP)])
    assert abs(wins - p * p) < 0.08, wins  # need both causal actions
    print(f"PASS KeyDoor success ~ p^2 ({wins:.3f} vs {p*p:.3f})")


def test_budget_meter():
    meter = BudgetMeter(limit=H * 3)
    pol = ScriptedPolicy(p_good=0.5)
    for s in range(3):
        run_scripted_episode(KeyDoorEnv, s, pol, H=H, meter=meter)
    assert meter.used == H * 3
    try:
        run_scripted_episode(KeyDoorEnv, 99, pol, H=H, meter=meter)
        raise AssertionError("budget should have tripped")
    except RuntimeError:
        pass
    print("PASS budget accounting + enforcement")


def _fidelity_suite(env_cls, eps=0.0, n=120, B=4):
    pol = ScriptedPolicy(p_good=0.6)
    trajs = [run_scripted_episode(env_cls, s, pol, H=H, eps=eps)
             for s in range(n)]

    def env_factory(seed, meter):
        return env_cls(seed=seed, H=H, eps=eps, meter=meter)

    def sampler(env, obs, seed, t, salt, hist=None):
        return ScriptedPolicy(p_good=0.6, salt=salt).act(env, obs, seed, t)

    meter = BudgetMeter()
    A_u = attribute_traj_uniform(trajs, H)
    A_l = attribute_lambda_decay(trajs, H, lam=0.7)
    A_b = attribute_mc_branch(trajs, H, env_factory, sampler, B=B, meter=meter)

    r_u = fidelity("traj_uniform", A_u, trajs, env_factory, 0)
    r_l = fidelity("lambda_decay", A_l, trajs, env_factory, 0)
    r_b = fidelity("mc_branch", A_b, trajs, env_factory, meter.used)
    return r_u, r_l, r_b


def test_fidelity_ordering():
    # NOTE on expectations: frozen-continuation branching measures REALIZED
    # causality. In KeyDoor, "take key" truly has zero effect on trajectories
    # where the agent never opens the door, so those causal-turn labels get
    # A_t = 0 by design -> per-row AUC dilutes toward ~0.78 even for a perfect
    # estimator. PivotalChoice has a single always-realized causal turn, so
    # AUC should be near 1 there. lambda-decay only looks good on KeyDoor
    # because one causal turn IS the final turn (its favourite position);
    # on PivotalChoice (uniformly placed pivot) it collapses to chance.
    thresholds = {PivotalChoiceEnv: 0.90, KeyDoorEnv: 0.75}
    for cls in (PivotalChoiceEnv, KeyDoorEnv):
        r_u, r_l, r_b = _fidelity_suite(cls)
        print(f"  [{cls.__name__}]")
        for r in (r_u, r_l, r_b):
            print("   ", r.row())
        assert abs(r_u.causal_auc - 0.5) < 0.02           # smearing = chance
        assert r_b.causal_auc > thresholds[cls]           # branching finds it
        assert r_b.causal_auc >= r_l.causal_auc           # never worse than heuristic
        assert r_b.mass_on_causal > r_b.mass_chance + 0.2
        assert r_b.sign_accuracy > 0.95
    # lambda's position bias exposed on PivotalChoice:
    r_u, r_l, r_b = _fidelity_suite(PivotalChoiceEnv)
    assert r_b.causal_auc > r_l.causal_auc + 0.3
    print("PASS fidelity ordering (branch >= lambda > uniform; lambda position-biased)")


def test_fidelity_under_noise():
    r_u, r_l, r_b = _fidelity_suite(KeyDoorEnv, eps=0.15)
    print("  [KeyDoor eps=0.15]")
    for r in (r_u, r_l, r_b):
        print("   ", r.row())
    # paired common-random-number noise: branching should stay well above chance
    assert r_b.causal_auc > 0.72
    print("PASS fidelity under outcome noise")




# ---------------------------------------------------------------------------
# Extended tests: graded env, magnitude metric, paired noise, bootstrap stats
# ---------------------------------------------------------------------------
from credit_env import WeightedPivotsEnv
from fidelity import per_traj_auc, spearman, magnitude_fidelity
from stats import bootstrap_ci, paired_diff_ci


def test_weighted_pivots_basics():
    env = WeightedPivotsEnv(seed=3, H=10, k=5)
    assert len(env.causal_turns()) == 5
    assert abs(sum(env.causal_weights().values()) - 1.0) < 1e-9
    tr1 = env.rollout([env.good_action(t) for t in range(10)])
    assert abs(tr1.R - 1.0) < 1e-9          # all pivots correct -> R = 1
    # replay determinism
    env2 = WeightedPivotsEnv(seed=3, H=10, k=5)
    tr2 = env2.rollout(tr1.actions)
    assert abs(tr2.R - tr1.R) < 1e-12
    # analytic mean: each pivot correct w.p. p independently -> E[R] = p
    p = 0.6
    pol = ScriptedPolicy(p_good=p)
    Rs = [run_scripted_episode(WeightedPivotsEnv, s, pol, H=10).R
          for s in range(400)]
    assert abs(np.mean(Rs) - p) < 0.05, np.mean(Rs)
    print("PASS WeightedPivots basics + analytic mean")


def test_magnitude_fidelity():
    H, k = 10, 5
    n_seeds, m_reps = 25, 8               # m repeat episodes per seed
    fac = lambda seed, meter=None: WeightedPivotsEnv(seed=seed, H=H, k=k,
                                                     meter=meter)
    sampler = lambda env, obs, seed, t, salt, hist=None: \
        ScriptedPolicy(0.6, salt).act(env, obs, seed, t)
    trajs = [run_scripted_episode(WeightedPivotsEnv, s,
                                  ScriptedPolicy(0.6, salt=j), H=H)
             for s in range(n_seeds) for j in range(m_reps)]
    A_b = attribute_mc_branch(trajs, H, fac, sampler, B=6)
    A_u = attribute_traj_uniform(trajs, H)
    from fidelity import magnitude_fidelity_pooled
    m_b1 = magnitude_fidelity(A_b, trajs, fac)          # per-episode (noisy)
    m_bp = magnitude_fidelity_pooled(A_b, trajs, fac)   # pooled protocol
    m_up = magnitude_fidelity_pooled(A_u, trajs, fac)
    print(f"  magnitude Spearman: branch per-episode={m_b1:.3f}  "
          f"branch pooled={m_bp:.3f}  uniform pooled={m_up}")
    assert m_bp > 0.75                     # pooled protocol recovers ordering
    assert m_bp > m_b1 + 0.1               # pooling is the point
    assert not (m_up > 0.2)                # smearing has no magnitude info
    print("PASS magnitude fidelity (graded credit, pooled protocol)")


def test_paired_noise_variance_reduction():
    H, n, eps = 6, 120, 0.2
    pol = ScriptedPolicy(p_good=0.6)
    trajs = [run_scripted_episode(KeyDoorEnv, s, pol, H=H, eps=eps)
             for s in range(n)]
    fac = lambda seed, meter=None: KeyDoorEnv(seed=seed, H=H, eps=eps,
                                              meter=meter)
    sampler = lambda env, obs, seed, t, salt, hist=None: \
        ScriptedPolicy(0.6, salt).act(env, obs, seed, t)
    A_p = attribute_mc_branch(trajs, H, fac, sampler, B=4, paired_noise=True,
                              normalise=False)
    A_r = attribute_mc_branch(trajs, H, fac, sampler, B=4, paired_noise=False,
                              normalise=False)
    # on NON-causal turns the true effect is 0; unpaired noise leaks variance
    nc_var_p, nc_var_r = [], []
    for i, tr in enumerate(trajs):
        mask = np.array(fac(tr.seed).causal_mask(), dtype=bool)
        nc_var_p += list(A_p[i, ~mask]); nc_var_r += list(A_r[i, ~mask])
    sp, sr = np.std(nc_var_p), np.std(nc_var_r)
    print(f"  non-causal |A| std: paired={sp:.4f}  resampled={sr:.4f}")
    assert sp < 1e-9 and sr > 0.05         # CRN kills spurious credit exactly
    print("PASS paired-noise variance reduction")


def test_bootstrap_stats():
    rng = np.random.default_rng(0)
    x = rng.normal(0.7, 0.1, size=200)
    m, lo, hi = bootstrap_ci(x)
    assert lo < 0.7 < hi and (hi - lo) < 0.06
    # paired comparison on real per-traj AUCs: branch vs uniform on Pivotal
    pol = ScriptedPolicy(p_good=0.6)
    trajs = [run_scripted_episode(PivotalChoiceEnv, s, pol, H=H)
             for s in range(120)]
    fac = lambda seed, meter=None: PivotalChoiceEnv(seed=seed, H=H, meter=meter)
    sampler = lambda env, obs, seed, t, salt, hist=None: \
        ScriptedPolicy(0.6, salt).act(env, obs, seed, t)
    a = per_traj_auc(attribute_mc_branch(trajs, H, fac, sampler, B=4),
                     trajs, fac)
    b = per_traj_auc(attribute_traj_uniform(trajs, H), trajs, fac)
    d, lo, hi, ppos = paired_diff_ci(a, b)
    print(f"  paired AUC diff branch-uniform: {d:.3f} [{lo:.3f},{hi:.3f}] "
          f"P(>0)={ppos:.3f}")
    assert lo > 0.2 and ppos > 0.99        # decisively better, with CI
    print("PASS bootstrap statistics")


if __name__ == "__main__":
    test_determinism_and_replay()
    test_analytic_success_pivotal()
    test_keydoor_success_rate()
    test_budget_meter()
    test_fidelity_ordering()
    test_fidelity_under_noise()
    test_weighted_pivots_basics()
    test_magnitude_fidelity()
    test_paired_noise_variance_reduction()
    test_bootstrap_stats()
    print("\nALL CORE TESTS PASSED")
