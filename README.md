# Credit Fidelity | Multi-Turn LLM Reinforcement Learning

<div align="center">

<a href="https://github.com/Mohan404040"><img src="https://github.com/Mohan404040.png?size=110" width="92" alt="Mohan V S GitHub profile avatar" /></a>

**Mohan V S** · AI & Robotics · Dayananda Sagar University

[![Typing SVG](https://readme-typing-svg.demolab.com?font=Inter&size=19&duration=3400&pause=1000&color=2F81F7&center=true&vCenter=true&width=730&lines=LLM%20Reinforcement%20Learning;Causal%20Credit%20Assignment%20and%20Counterfactual%20Replay)](https://git.io/typing-svg)

[GitHub](https://github.com/Mohan404040) · [LinkedIn](https://www.linkedin.com/in/mohan077/) · [Portfolio](https://mohan-v-s-aiml-portfolio.lovable.app/)

</div>

---

**[Mohan V S](https://github.com/Mohan404040)** — research co-author, Dayananda Sagar University. Official co-author names are preserved below.

Can an LLM agent solve a task while assigning learning credit to the wrong actions? This research evaluates that question using controlled environments with known causal turns, reproducible replay and quantitative attribution metrics.

[![Python](https://img.shields.io/badge/Python-Reproducible_Research-3776AB?logo=python&logoColor=white)](src/) [![Method](https://img.shields.io/badge/Methods-GRPO_%7C_LoRA_%7C_Replay-7957D5)](notebooks/) [![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**[Source code](src/credit_fidelity/)** · **[Experiments](notebooks/)** · **[Paper files](paper/)**

## Results at a glance

| GRPO causal AUC | Counterfactual AUC (controlled) | Counterfactual AUC (trained) |
|---|---|---|
| 0.500 | 0.78–0.93 | 0.635 |

## Experimental workflow

Controlled environments → agent rollouts → per-turn attribution → causal fidelity metrics → comparison against ground truth.

![Fidelity benchmark methodology](figures/fig1_method.png)

## Experimental findings

- **GRPO trajectory smearing is chance-level.** Broadcasting one scalar return to every turn yields causal AUC = 0.500 (zero variance) even at 100% task success — success and credit-correctness are decoupled.
- **λ-decay's competence is position bias.** It scores above chance only when the causal turn is terminal (KeyDoor) and collapses to chance when the causal turn is uniformly placed (PivotalChoice).
- **Counterfactual branching recovers true credit** wherever outcomes vary (AUC 0.78–0.93 scripted; 0.635 trained). Common random numbers drive spurious credit to exactly zero.
- **A measurability limit:** outcome-based attribution needs outcome variance, so it degenerates to chance at convergence — credit is measurable only during learning.
- **A credit-injection probe** shows misallocated credit is largely inert on these tasks (which is *why* success hides credit-correctness), while anti-correct credit prevents learning entirely.

## Implementation guide

```
src/credit_fidelity/   Tested library
  credit_env.py          Environments (PivotalChoice, KeyDoor, WeightedPivots) + deterministic replay + budget meter
  fidelity.py            Attribution methods + fidelity metrics (causal AUC, mass, sign)
  train_grpo.py          Memory-safe multi-turn GRPO trainer (fp16 + LoRA, vocab-safe loss)
  llm_agent.py           Model loading + batched rollout + branch sampler
  stats.py               Bootstrap CIs
notebooks/             Self-contained Kaggle/Colab notebooks (each writes its own lib copy)
figures/               All paper figures
paper/                 Manuscript (.tex + .pdf)
tests/                 Unit tests (run: PYTHONPATH=src/credit_fidelity python tests/test_core.py)
```

## Quickstart

```bash
pip install -r requirements.txt
PYTHONPATH=src/credit_fidelity python tests/test_core.py   # verify install
```

Minimal fidelity audit (CPU, no GPU needed):

```python
import sys; sys.path.insert(0, "src/credit_fidelity")
from credit_env import PivotalChoiceEnv, ScriptedPolicy, run_scripted_episode
from fidelity import attribute_traj_uniform, fidelity

H, N = 6, 60
trajs = [run_scripted_episode(PivotalChoiceEnv, s, ScriptedPolicy(0.6), H=H) for s in range(N)]
fac = lambda s, m=None: PivotalChoiceEnv(seed=s, H=H, meter=m)
A = attribute_traj_uniform(trajs, H)          # GRPO smearing
print("causal AUC:", fidelity("smearing", A, trajs, fac).causal_auc)   # ~0.500
```

The notebooks reproduce the full paper: training runs (02, 06, 07), fidelity evaluation (03), ablations (04), study aggregation (08), the fixed Study-2 branching audit (12), and the credit-injection probe (09). Each is self-contained and runs on a free-tier dual-T4 (Kaggle/Colab).

## Reproducing the paper

- **Environments / metrics / smoke test:** `notebooks/01_env_and_smoketest.ipynb`
- **GRPO training (the audited policies):** `notebooks/02_train_grpo_baseline.ipynb`, `06_seeds_and_scale.ipynb`
- **Position-bias & λ sweeps:** `notebooks/07_lambda_and_noise.ipynb`
- **Counterfactual branching (Study 2):** `notebooks/12_study2_fixed.ipynb`
- **Credit-injection probe (§5.6):** `notebooks/09_credit_injection_probe.ipynb`
- **Figures:** `notebooks/08_aggregate_studies.ipynb`

## Research scope and limitations

This repository accompanies a collaborative research manuscript. Several trained-policy conditions are single- or two-seed (see the paper's Limitations); the environments are deliberately controlled. Results were obtained on free-tier GPUs.

## Citation

See `CITATION.cff`. Use the manuscript title and author list in the citation metadata. No publication DOI is asserted here.

## License

MIT — see `LICENSE`.


## Research authors

Shubhanandan T Y, Mohan V S, Aarush Kandukoori, Akanksh Gowda M R, Jeevan H M, Bharath Kumar Shanmugam, Puneeth N.

## Author contact

[Mohan V S — GitHub](https://github.com/Mohan404040)

[Collaborative Springer manuscript](paper/Springer_manuscript.docx). The archived TeX/PDF may represent an earlier draft.
