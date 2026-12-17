"""
train_grpo.py — Minimal multi-turn GRPO for the credit environments.

What this is: a deliberately boring, auditable REINFORCE/GRPO loop.
  * Groups: G stochastic rollouts per environment seed; group-normalised
    returns are the trajectory advantage (GRPO-style, no critic, no KL term
    in v0 — add one later if you observe drift).
  * Per-turn credit is pluggable: method="traj" (smearing) or "lambda"
    (decay). This trainer is the *subject* of the fidelity audit: it dumps
    advantage snapshots (A matrix + seeds) every `snap_every` steps so
    notebook 03 can score how well its credit matches ground truth.
  * Loss touches ONLY the exact action-token spans recorded during rollout.
  * Checkpoint/resume built for Kaggle's 12h sessions.

Memory notes (T4 = 14.5 GiB usable):
  * Base model fp16 (~1 GiB); peft keeps LoRA adapters fp32 automatically ->
    AdamW on fp32 params = stable, no GradScaler machinery needed.
  * The loss NEVER materialises a full-vocab log-softmax (Qwen vocab is 152k;
    32 episodes x H=12 would be >16 GiB). Per-token logprob = gathered_logit
    - logsumexp (max-subtracted, fp16-safe), episodes processed in micro-
    batches with gradient accumulation (cfg.micro_bs). NOTE: backward through
    logsumexp/gather still transiently allocates ~2-3 logits-sized tensors
    PER CHUNK, so micro_bs must stay small (default 2) on a 14.5 GiB T4.
Compute sanity (Qwen-0.5B fp16, single T4, KeyDoor H=6):
  one step = 32 episodes x 6 short generations + accumulated fwd/bwd
  ~= 12-25s  =>  ~150-300 steps/hour. Budget accordingly.
"""

from __future__ import annotations
import csv
import json
import os
import time
from dataclasses import dataclass, asdict
from typing import List

import numpy as np

try:                       # torch only needed to TRAIN; config/grid planning
    import torch           # must work on CPU-only machines without torch
except ImportError:
    torch = None

from credit_env import PivotalChoiceEnv, KeyDoorEnv
from fidelity import group_normalise

ENVS = {"keydoor": KeyDoorEnv, "pivotal": PivotalChoiceEnv}


@dataclass
class TrainConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    env_kind: str = "keydoor"
    H: int = 6
    eps: float = 0.0
    method: str = "traj"          # "traj" | "lambda"
    lam: float = 0.7
    group_size: int = 8           # G rollouts per seed
    groups_per_step: int = 4      # distinct seeds per step (batch = G*groups)
    steps: int = 60
    lr: float = 1e-5
    grad_clip: float = 1.0
    temperature: float = 1.0
    max_new_tokens: int = 10
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    base_dtype: str = "float16"   # "float32" = debugging fallback
    micro_bs: int = 2             # episodes per fwd/bwd chunk. The backward
                                  # transiently holds 2-3 full-vocab logits
                                  # tensors (152k vocab), so keep this SMALL:
                                  # 2 fits a T4 at H=6-12; use 1 if OOM.
    seed: int = 0
    eval_every: int = 10
    eval_episodes: int = 32
    snap_every: int = 10          # advantage snapshots for fidelity audit
    ckpt_every: int = 10
    out_dir: str = "runs/run_keydoor_traj"


def make_env_factory(cfg: TrainConfig):
    cls = ENVS[cfg.env_kind]
    def factory(seed, meter=None):
        return cls(seed=seed, H=cfg.H, eps=cfg.eps, meter=meter)
    return factory


def attach_lora(model, cfg: TrainConfig):
    from peft import LoraConfig, get_peft_model
    lconf = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    try:
        model = get_peft_model(model, lconf)
    except ImportError as e:
        if "torchao" not in str(e):
            raise
        # Kaggle's image ships an old torchao; recent peft RAISES on it inside
        # its LoRA dispatcher chain instead of skipping. We never use torchao
        # layers, so treat it as absent and retry.
        import peft.import_utils as _piu
        import peft.tuners.lora.torchao as _pt
        for _m in (_piu, _pt):
            try:
                _m.is_torchao_available.cache_clear()
            except AttributeError:
                pass
            _m.is_torchao_available = lambda: False
        print("[attach_lora] old torchao detected -> disabled peft's torchao "
              "dispatcher and retried")
        model = get_peft_model(model, lconf)
    model.print_trainable_parameters()
    return model


def per_turn_advantages(cfg: TrainConfig, returns_by_group: List[List[float]]
                        ) -> np.ndarray:
    """[n_episodes, H] advantage matrix, episodes ordered group-major."""
    rows = []
    for g in returns_by_group:
        A = group_normalise(g)                       # [G]
        if cfg.method == "traj":
            rows.append(np.repeat(A[:, None], cfg.H, axis=1))
        elif cfg.method == "lambda":
            w = np.array([cfg.lam ** (cfg.H - 1 - t) for t in range(cfg.H)])
            rows.append(A[:, None] * w[None, :])
        else:
            raise ValueError(cfg.method)
    return np.concatenate(rows, axis=0)


def policy_backward(model, tok, device, records, A: np.ndarray,
                    micro_bs: int = 8):
    """-sum_t A_t * logpi(action tokens at turn t) / total_action_tokens,
    accumulated over micro-batches (calls .backward() per chunk; caller does
    zero_grad before and clip+step after). Memory-safe: per-token logprob is
    gathered_logit - logsumexp in the model dtype — never a [B, L, vocab]
    log-softmax. Returns (loss_value, mean_action_logprob)."""
    pad = tok.pad_token_id
    total_tokens = max(1, sum(max(0, e - s) for r in records
                              for (s, e) in r.action_spans))
    loss_sum, lp_sum, lp_n = 0.0, 0.0, 0
    for c0 in range(0, len(records), micro_bs):
        chunk = records[c0:c0 + micro_bs]
        maxlen = max(len(r.ids) for r in chunk)
        ids = torch.full((len(chunk), maxlen), pad, dtype=torch.long)
        attn = torch.zeros_like(ids)
        for i, r in enumerate(chunk):
            ids[i, :len(r.ids)] = torch.tensor(r.ids)
            attn[i, :len(r.ids)] = 1
        ids, attn = ids.to(device), attn.to(device)

        logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1]
        lse = torch.logsumexp(logits, dim=-1)                    # [b, L-1]
        tgt = logits.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        tok_lp = (tgt - lse).float()                             # [b, L-1]

        terms = []
        for i, r in enumerate(chunk):
            gi = c0 + i
            for t, (s, e) in enumerate(r.action_spans):
                if e <= s:
                    continue
                # token ids[s:e] are predicted at logit positions s-1 .. e-2
                span_lp = tok_lp[i, s - 1:e - 1]
                terms.append(-float(A[gi, t]) * span_lp.sum())
                lp_sum += float(span_lp.detach().sum())
                lp_n += (e - s)
        if terms:
            chunk_loss = torch.stack(terms).sum() / total_tokens
            try:
                chunk_loss.backward()
            except torch.cuda.OutOfMemoryError as e:
                raise RuntimeError(
                    f"CUDA OOM during backward with micro_bs={micro_bs}. "
                    "Set micro_bs=1 in your TrainConfig (the 152k-vocab "
                    "backward is the memory peak) and re-run.") from e
            loss_sum += float(chunk_loss.item())
        del logits, lse, tgt, tok_lp
    return loss_sum, lp_sum / max(lp_n, 1)


def evaluate(model, tok, device, cfg: TrainConfig, env_factory, step: int):
    from llm_agent import batched_rollout
    seeds = [1_000_000 + step * 999 + i for i in range(cfg.eval_episodes)]
    recs = batched_rollout(model, tok, device, env_factory, seeds,
                           cfg.env_kind, cfg.H,
                           max_new_tokens=cfg.max_new_tokens,
                           temperature=cfg.temperature)
    succ = float(np.mean([r.R for r in recs]))
    inval = float(np.mean([p == "invalid" for r in recs for p in r.parsed]))
    return succ, inval


def save_ckpt(model, optim, step, cfg: TrainConfig):
    d = os.path.join(cfg.out_dir, "ckpt")
    os.makedirs(d, exist_ok=True)
    model.save_pretrained(os.path.join(d, "adapter"))
    torch.save({"optim": optim.state_dict(), "step": step},
               os.path.join(d, "state.pt"))


def try_resume(model, optim, cfg: TrainConfig) -> int:
    st = os.path.join(cfg.out_dir, "ckpt", "state.pt")
    ad = os.path.join(cfg.out_dir, "ckpt", "adapter")
    if os.path.exists(st) and os.path.exists(ad):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        sd_path = os.path.join(ad, "adapter_model.safetensors")
        set_peft_model_state_dict(model, load_file(sd_path))
        blob = torch.load(st, map_location="cpu")
        optim.load_state_dict(blob["optim"])
        print(f"[resume] restored step {blob['step']}")
        return int(blob["step"])
    return 0


def train(cfg: TrainConfig):
    if torch is None:
        raise RuntimeError("PyTorch is required to train (config planning is "
                           "torch-free, training is not).")
    from llm_agent import load_model_and_tokenizer, batched_rollout
    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    from llm_agent import free_stale_gpu
    if torch.cuda.is_available():
        free = free_stale_gpu()
        total = torch.cuda.mem_get_info()[1] / 2 ** 30
        print(f"[gpu] {free:.2f} GiB free of {total:.2f} after stale-ref cleanup")
        if free < 4.0:
            raise RuntimeError(
                f"Preflight abort: only {free:.2f} GiB free before loading "
                "(training needs ~4). Something in this kernel still pins old "
                "models even after cleanup. RESTART THE KERNEL (Run -> Restart "
                "& clear cell outputs) and run the notebook top to bottom.")
    model, tok, device = load_model_and_tokenizer(cfg.model_name,
                                                  dtype=cfg.base_dtype)
    model = attach_lora(model, cfg)
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    start = try_resume(model, optim, cfg)
    env_factory = make_env_factory(cfg)

    log_path = os.path.join(cfg.out_dir, "metrics.csv")
    if start == 0 or not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(
                ["step", "train_success", "eval_success", "invalid_rate",
                 "loss", "mean_logp", "seconds"])

    seed_counter = cfg.seed * 10_000 + start * cfg.groups_per_step
    for step in range(start, cfg.steps):
        t0 = time.time()
        group_seeds = [seed_counter + k for k in range(cfg.groups_per_step)]
        seed_counter += cfg.groups_per_step
        all_seeds = [s for s in group_seeds for _ in range(cfg.group_size)]

        recs = batched_rollout(model, tok, device, env_factory, all_seeds,
                               cfg.env_kind, cfg.H,
                               max_new_tokens=cfg.max_new_tokens,
                               temperature=cfg.temperature)
        G = cfg.group_size
        returns_by_group = [[recs[g * G + j].R for j in range(G)]
                            for g in range(cfg.groups_per_step)]
        A = per_turn_advantages(cfg, returns_by_group)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()   # release rollout/KV blocks for the loss pass
        model.train()
        optim.zero_grad(set_to_none=True)
        loss_val, mean_lp = policy_backward(model, tok, device, recs, A,
                                            micro_bs=cfg.micro_bs)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
        optim.step()

        train_succ = float(np.mean([r.R for r in recs]))
        ev_s, inval = (float("nan"), float("nan"))
        if (step + 1) % cfg.eval_every == 0:
            ev_s, inval = evaluate(model, tok, device, cfg, env_factory, step)
        if (step + 1) % cfg.snap_every == 0:
            np.savez(os.path.join(cfg.out_dir, f"adv_snapshot_{step+1}.npz"),
                     A=A, seeds=np.array(all_seeds),
                     returns=np.array([r.R for r in recs]),
                     parsed=np.array([r.parsed for r in recs], dtype=object),
                     actions=np.array([r.actions for r in recs], dtype=object),
                     method=np.array(cfg.method), step=np.array(step + 1))
        if (step + 1) % cfg.ckpt_every == 0:
            save_ckpt(model, optim, step + 1, cfg)

        row = [step + 1, round(train_succ, 4), ev_s, inval,
               round(loss_val, 5), round(mean_lp, 4),
               round(time.time() - t0, 1)]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"step {step+1:4d} | success {train_succ:.3f} | "
              f"eval {ev_s:.3f} | loss {loss_val:+.4f} | "
              f"{time.time()-t0:.1f}s")

    save_ckpt(model, optim, cfg.steps, cfg)
    return cfg.out_dir
