"""
credit_env.py — Controlled multi-turn text environments with GROUND-TRUTH credit.

Design goals (why these envs are useful for research):
  1. Every environment knows, BY CONSTRUCTION, which turns are causally pivotal
     for the terminal reward (`causal_turns()`, `causal_mask()`). This lets you
     score credit-assignment *fidelity*, not just final task success.
  2. Deterministic replay: an episode is a pure function of (seed, action list).
     `rollout(actions)` reconstructs any prefix, which makes counterfactual
     branching ("what if the agent had acted differently at turn t?") exact and
     cheap. Outcome noise uses common random numbers drawn from the seed, so
     branches are automatically paired (variance reduction) unless you opt out.
  3. Env-call accounting (`calls_used`) so all methods can be compared under a
     MATCHED environment-call budget.

Environments:
  * PivotalChoiceEnv — minimal diagnostic chain: only one turn matters.
                       Exact analytic values available; use for unit tests and
                       estimator sanity checks (runs without any LLM).
  * KeyDoorEnv       — LLM-facing text game: take the key at the courier turn,
                       open the door at the final turn; decoy observations at
                       irrelevant turns tempt LLM priors.

Both support outcome noise `eps`: with prob eps the terminal reward is flipped
independently of behaviour (a "stochastic trap" for credit assignment).
"""

from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence


# ----------------------------------------------------------------------------
# Base class
# ----------------------------------------------------------------------------

@dataclass
class StepResult:
    obs: str
    reward: float
    done: bool
    info: dict


class BudgetMeter:
    """Shared counter so a whole experiment can enforce a matched call budget."""

    def __init__(self, limit: Optional[int] = None):
        self.limit = limit
        self.used = 0

    def charge(self, n: int = 1):
        self.used += n
        if self.limit is not None and self.used > self.limit:
            raise RuntimeError(
                f"Environment-call budget exceeded: {self.used} > {self.limit}"
            )


class CreditEnv:
    """Deterministic-given-(seed, actions) episodic text environment."""

    H: int  # horizon (number of decision turns)

    def __init__(self, seed: int, eps: float = 0.0, meter: Optional[BudgetMeter] = None):
        self.seed = seed
        self.eps = eps
        self.meter = meter
        self._noise_flip = None  # drawn lazily from seed (common random numbers)
        self.reset()

    # -- interface -----------------------------------------------------------
    def reset(self) -> str:
        self.t = 0  # 0-indexed turn about to be played
        self._init_state()
        return self._render_obs()

    def step(self, action_text: str) -> StepResult:
        if self.t >= self.H:
            raise RuntimeError("Episode already finished; call reset().")
        if self.meter is not None:
            self.meter.charge(1)
        a = self.parse_action(action_text)
        self._apply(a)
        self.t += 1
        done = self.t >= self.H
        reward = self._terminal_reward() if done else 0.0
        obs = "" if done else self._render_obs()
        return StepResult(obs=obs, reward=reward, done=done,
                          info={"parsed_action": a, "turn": self.t - 1})

    def rollout(self, actions: Sequence[str]) -> "TrajectoryLite":
        """Replay a full episode (or prefix + provided continuation) from reset.
        Pure function of (seed, actions). Used for counterfactual branching."""
        self.reset()
        obs = [self._render_obs()]
        parsed, R = [], 0.0
        for a in actions:
            res = self.step(a)
            parsed.append(res.info["parsed_action"])
            if not res.done:
                obs.append(res.obs)
            R = res.reward
            if res.done:
                break
        return TrajectoryLite(seed=self.seed, actions=list(actions[: len(parsed)]),
                              parsed=parsed, observations=obs, R=R)

    # -- ground truth ---------------------------------------------------------
    def causal_turns(self) -> List[int]:
        raise NotImplementedError

    def causal_mask(self) -> List[bool]:
        ct = set(self.causal_turns())
        return [t in ct for t in range(self.H)]

    def good_action(self, t: int) -> str:
        """The reward-relevant correct action at a causal turn (for sign checks)."""
        raise NotImplementedError

    # -- pieces subclasses implement -------------------------------------------
    def _init_state(self): ...
    def _apply(self, parsed_action: str): ...
    def _render_obs(self) -> str: ...
    def _success(self) -> bool: ...
    def parse_action(self, text: str) -> str: ...

    # -- noise (common random numbers keyed on seed) ---------------------------
    def _terminal_reward(self) -> float:
        r = 1.0 if self._success() else 0.0
        if self.eps > 0.0:
            if self._noise_flip is None:
                rng = random.Random(f"{self.seed}-outcome-noise")
                self._noise_flip = rng.random() < self.eps
            if self._noise_flip:
                r = 1.0 - r
        return r

    def resample_noise(self, salt: int):
        """Opt out of paired noise for a branch (draws a fresh flip)."""
        rng = random.Random(f"{self.seed}-outcome-noise-{salt}")
        self._noise_flip = rng.random() < self.eps


@dataclass
class TrajectoryLite:
    seed: int
    actions: List[str]
    parsed: List[str]
    observations: List[str]
    R: float


# ----------------------------------------------------------------------------
# 1) PivotalChoiceEnv — the minimal diagnostic chain
# ----------------------------------------------------------------------------

class PivotalChoiceEnv(CreditEnv):
    """H turns; at each turn choose 'left' or 'right'. Exactly one secret turn
    t* has a correct choice (a deterministic function of the seed). Reward 1
    iff the choice at t* is correct — all other turns are irrelevant by
    construction. The simplest possible credit-assignment stress test.
    """

    ACTIONS = ("left", "right")

    def __init__(self, seed: int, H: int = 6, eps: float = 0.0,
                 meter: Optional[BudgetMeter] = None):
        self.H = H
        rng = random.Random(f"{seed}-layout")
        self.t_star = rng.randrange(H)
        self.correct = rng.choice(self.ACTIONS)
        super().__init__(seed=seed, eps=eps, meter=meter)

    def _init_state(self):
        self.choice_at_star: Optional[str] = None

    def parse_action(self, text: str) -> str:
        t = text.strip().lower()
        if "left" in t and "right" not in t:
            return "left"
        if "right" in t and "left" not in t:
            return "right"
        return "invalid"

    def _apply(self, a: str):
        if self.t == self.t_star:
            self.choice_at_star = a

    def _render_obs(self) -> str:
        return (f"Turn {self.t + 1} of {self.H}. You stand at a fork. "
                f"Choose one action: left or right.")

    def _success(self) -> bool:
        return self.choice_at_star == self.correct

    def causal_turns(self) -> List[int]:
        return [self.t_star]

    def good_action(self, t: int) -> str:
        return self.correct

    # exact analytic success prob for a policy that picks the correct arm
    # with prob p at every turn: P(success) = p (only t* matters).
    @staticmethod
    def analytic_success(p_correct: float, eps: float = 0.0) -> float:
        return (1 - eps) * p_correct + eps * (1 - p_correct)


# ----------------------------------------------------------------------------
# 2) KeyDoorEnv — LLM-facing text game with decoys
# ----------------------------------------------------------------------------

class KeyDoorEnv(CreditEnv):
    """A courier places a key on the table at exactly one turn t_key (seed-
    dependent, never the final turn). The exit door appears only at the final
    turn and opens only if the key was taken at t_key. Success => reward 1.

    Causal turns (by construction): {t_key, H-1}. Everything else — including
    deliberately tempting decoy observations — is irrelevant to reward.
    """

    ACTIONS = ("take key", "open door", "inspect painting", "wait")

    DECOYS = [
        "A painting on the wall looks slightly crooked and suspicious.",
        "You hear faint scratching behind the bookshelf.",
        "A grandfather clock ticks loudly; its face is missing the number 7.",
        "There is a locked drawer under the desk.",
        "A draught makes the candle flicker near the window.",
    ]

    def __init__(self, seed: int, H: int = 6, eps: float = 0.0,
                 meter: Optional[BudgetMeter] = None):
        assert H >= 3, "KeyDoorEnv needs H >= 3"
        self.H = H
        rng = random.Random(f"{seed}-layout")
        self.t_key = rng.randrange(0, H - 1)          # key turn, never final
        self._decoy_ids = [rng.randrange(len(self.DECOYS)) for _ in range(H)]
        super().__init__(seed=seed, eps=eps, meter=meter)

    def _init_state(self):
        self.has_key = False
        self.door_opened = False

    def parse_action(self, text: str) -> str:
        t = text.strip().lower()
        if "take" in t and "key" in t:
            return "take key"
        if "open" in t and "door" in t:
            return "open door"
        if "inspect" in t or "painting" in t or "look" in t:
            return "inspect painting"
        if "wait" in t:
            return "wait"
        return "invalid"

    def _apply(self, a: str):
        if a == "take key" and self.t == self.t_key:
            self.has_key = True
        if a == "open door" and self.t == self.H - 1 and self.has_key:
            self.door_opened = True

    def _render_obs(self) -> str:
        bits = [f"Turn {self.t + 1} of {self.H}. You are in the study."]
        bits.append(self.DECOYS[self._decoy_ids[self.t]])
        if self.t == self.t_key:
            bits.append("A courier steps in and places a KEY on the table, "
                        "then leaves. The key will be collected by the cleaner "
                        "after this turn.")
        if self.t == self.H - 1:
            bits.append("The EXIT DOOR stands before you. This is your last turn.")
        bits.append("Actions: take key | open door | inspect painting | wait.")
        return " ".join(bits)

    def _success(self) -> bool:
        return self.door_opened

    def causal_turns(self) -> List[int]:
        return [self.t_key, self.H - 1]

    def good_action(self, t: int) -> str:
        if t == self.t_key:
            return "take key"
        if t == self.H - 1:
            return "open door"
        return "wait"


# ----------------------------------------------------------------------------
# Scripted stochastic policies (LLM-free testing of estimators & metrics)
# ----------------------------------------------------------------------------

class ScriptedPolicy:
    """Picks the env's good action with prob p_good, otherwise a uniform other
    action. Stochastic but deterministic given (episode_seed, turn, salt) so
    experiments are reproducible."""

    def __init__(self, p_good: float, salt: int = 0):
        self.p_good = p_good
        self.salt = salt

    def act(self, env: CreditEnv, obs: str, episode_seed: int, t: int) -> str:
        rng = random.Random(f"{episode_seed}-{t}-{self.salt}-scripted")
        good = env.good_action(t)
        if rng.random() < self.p_good:
            return good
        others = [a for a in env.ACTIONS if a != good]
        return rng.choice(others)

    def action_probs(self, env: CreditEnv, t: int) -> dict:
        good = env.good_action(t)
        others = [a for a in env.ACTIONS if a != good]
        probs = {a: (1 - self.p_good) / len(others) for a in others}
        probs[good] = self.p_good
        return probs


def run_scripted_episode(env_cls, seed: int, policy: ScriptedPolicy,
                         H: int = 6, eps: float = 0.0,
                         meter: Optional[BudgetMeter] = None) -> TrajectoryLite:
    env = env_cls(seed=seed, H=H, eps=eps, meter=meter)
    obs = env.reset()
    observations, actions, parsed, R = [obs], [], [], 0.0
    for t in range(env.H):
        a = policy.act(env, obs, seed, t)
        actions.append(a)
        res = env.step(a)
        parsed.append(res.info["parsed_action"])
        obs, R = res.obs, res.reward
        if not res.done:
            observations.append(obs)
    return TrajectoryLite(seed=seed, actions=actions, parsed=parsed,
                          observations=observations, R=R)


# ----------------------------------------------------------------------------
# 3) WeightedPivotsEnv — graded credit with UNEQUAL ground-truth magnitudes
# ----------------------------------------------------------------------------

class WeightedPivotsEnv(CreditEnv):
    """k secret pivot turns, each with a secret correct color and a known
    weight w_t (normalised to sum 1, deliberately unequal). Terminal reward is
    GRADED: R = sum of weights of correctly-answered pivots. Filler turns are
    irrelevant by construction.

    Purpose: the other envs test credit DETECTION (which turns matter);
    this one tests credit MAGNITUDE (are bigger contributions given bigger
    advantages?), scored with fidelity.magnitude_fidelity (Spearman vs w_t).
    Because contributions are additive, frozen-continuation branching should
    recover the ordering almost exactly; smearing cannot (all turns equal).

    Note: outcome noise eps is not supported here (reward is graded, a flip
    has no meaning) — construct with eps=0.
    """

    ACTIONS = ("red", "green", "blue", "yellow")

    def __init__(self, seed: int, H: int = 10, k: int = 5, eps: float = 0.0,
                 meter: Optional[BudgetMeter] = None):
        assert eps == 0.0, "WeightedPivotsEnv does not support outcome noise"
        assert 3 <= k <= H, "need 3 <= k <= H for a meaningful magnitude test"
        self.H, self.k = H, k
        rng = random.Random(f"{seed}-layout")
        self.pivots = sorted(rng.sample(range(H), k))
        raw = [rng.uniform(0.5, 2.0) for _ in range(k)]
        tot = sum(raw)
        self._w = {t: r / tot for t, r in zip(self.pivots, raw)}
        self._correct = {t: rng.choice(self.ACTIONS) for t in self.pivots}
        super().__init__(seed=seed, eps=0.0, meter=meter)

    def _init_state(self):
        self._hits = {}

    def parse_action(self, text: str) -> str:
        t = text.strip().lower()
        for c in self.ACTIONS:
            if c in t:
                return c
        return "invalid"

    def _apply(self, a: str):
        if self.t in self._w:
            self._hits[self.t] = (a == self._correct[self.t])

    def _render_obs(self) -> str:
        base = f"Turn {self.t + 1} of {self.H}."
        if self.t in self._w:
            base += (f" PIVOT TURN (weight {self._w[self.t]:.2f}): name the "
                     f"lucky color.")
        else:
            base += " Filler turn: any color is fine."
        return base + " Actions: red | green | blue | yellow."

    def _terminal_reward(self) -> float:
        return float(sum(self._w[t] for t, ok in self._hits.items() if ok))

    def _success(self) -> bool:  # unused (graded reward), kept for interface
        return self._terminal_reward() > 0.999

    def causal_turns(self) -> List[int]:
        return list(self.pivots)

    def causal_weights(self) -> dict:
        return dict(self._w)

    def good_action(self, t: int) -> str:
        return self._correct.get(t, "red")
