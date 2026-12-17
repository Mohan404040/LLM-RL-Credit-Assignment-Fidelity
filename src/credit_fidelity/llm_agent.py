"""
llm_agent.py — Small-LLM agent for the credit environments (Kaggle T4-friendly).

Design decisions that matter for correctness:
  * Episode = ONE growing token sequence per row. The instruction header is
    rendered once with the chat template; turns continue as plain
    "Observation: ...\\nAction:" lines. We NEVER re-tokenize the transcript:
    generated token ids are appended verbatim and their index spans recorded,
    so the training loss can target exactly the tokens the policy emitted.
  * Generation runs a fixed max_new_tokens (cheap: actions are short), then we
    cut at the first newline by INCREMENTAL DECODE, keeping the pre-newline
    tokens as the action span and discarding the rest from context. This
    avoids depending on version-specific per-row stop-string behaviour.
  * fp16 on T4 (Turing has no bf16). 0.5B fits a single T4 with lots of room.

Tested design, untested weights-path: the environment/metric layer is unit-
tested on CPU; this file touches transformers and should be smoke-tested with
notebook 01 before any long run.
"""

from __future__ import annotations
import torch
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from credit_env import CreditEnv, TrajectoryLite

def free_stale_gpu() -> float:
    """Best-effort release of GPU memory pinned by IPython bookkeeping.
    A failed cell keeps its locals — including whole models — alive through
    sys.last_traceback / sys.last_exc and the Out history. Clearing those and
    collecting usually frees the memory WITHOUT a kernel restart.
    Returns free GiB afterwards (inf on CPU)."""
    if not torch.cuda.is_available():
        return float("inf")
    import gc, sys
    for attr in ("last_traceback", "last_value", "last_type", "last_exc"):
        try:
            setattr(sys, attr, None)
        except Exception:
            pass
    try:
        ip = get_ipython()  # noqa: F821 — defined inside notebooks
        for k in ("_", "__", "___"):
            ip.user_ns.pop(k, None)
        for hist in ("Out", "_oh"):
            d = ip.user_ns.get(hist)
            if isinstance(d, dict):
                d.clear()
    except Exception:
        pass
    gc.collect()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    return free / 2 ** 30


HEADER_TEMPLATE = (
    "You are an agent playing a short text game. Rules: {rules} "
    "At every turn you will see an Observation. Reply with ONE action on a "
    "single line and nothing else."
)

RULES = {
    "keydoor": ("You are in a study for {H} turns. To win you must TAKE THE KEY "
                "at the exact turn a courier places it, and OPEN THE DOOR on "
                "the final turn. Valid actions: take key | open door | "
                "inspect painting | wait."),
    "pivotal": ("You will face {H} forks. Valid actions: left | right."),
}


def load_model_and_tokenizer(model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
                             device: Optional[str] = None,
                             dtype: Optional[str] = None):
    """dtype: None/"float16" -> fp16 weights (the default, ALSO for training:
    peft keeps LoRA adapters in fp32 automatically, and the loss upcasts
    per-token logprobs — the standard stable recipe on T4). "float32" remains
    available as a debugging fallback via TrainConfig.base_dtype."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        free_stale_gpu()                      # drop stale models before loading
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # required for batched generation
    if dtype == "float32":
        td = torch.float32
    elif dtype == "float16":
        td = torch.float16
    else:
        td = torch.float16 if device == "cuda" else torch.float32
    kw = {"attn_implementation": "sdpa"}  # memory-efficient attention on T4
    for dtype_key in ("dtype", "torch_dtype"):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, **{dtype_key: td}, **kw)
            break
        except TypeError:
            if kw:                      # retry without sdpa hint, then old kwarg
                kw = {}
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        model_name, **{dtype_key: td})
                    break
                except TypeError:
                    continue
            continue
    try:
        model.to(device)
    except torch.cuda.OutOfMemoryError as e:
        free, total = torch.cuda.mem_get_info()
        raise RuntimeError(
            f"CUDA OOM while placing the model ({free/2**30:.2f} GiB free of "
            f"{total/2**30:.2f}). A previous failed cell almost certainly left "
            "a stale model on the GPU (IPython keeps tracebacks alive). "
            "Restart the kernel (Run -> Restart) and run the notebook top to "
            "bottom.") from e
    return model, tok, device


def render_header(tok, env_kind: str, H: int) -> str:
    msg = HEADER_TEMPLATE.format(rules=RULES[env_kind].format(H=H))
    return tok.apply_chat_template(
        [{"role": "user", "content": msg}],
        tokenize=False, add_generation_prompt=True,
    ) + "I understand. Send the first observation.\n"


def _cut_at_newline(tok, ids: List[int]) -> Tuple[List[int], str]:
    """Incrementally decode ids; keep tokens up to (excluding) the first
    newline. Returns (kept_ids, action_text)."""
    text = ""
    for k in range(1, len(ids) + 1):
        text = tok.decode(ids[:k], skip_special_tokens=True)
        if "\n" in text:
            kept = ids[:k]
            return kept, text.split("\n")[0].strip()
    return list(ids), text.strip()


@dataclass
class EpisodeRecord:
    seed: int
    ids: List[int]                                   # full episode token ids
    action_spans: List[Tuple[int, int]] = field(default_factory=list)  # [s,e)
    observations: List[str] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    parsed: List[str] = field(default_factory=list)
    R: float = 0.0

    def to_lite(self) -> TrajectoryLite:
        return TrajectoryLite(seed=self.seed, actions=self.actions,
                              parsed=self.parsed,
                              observations=self.observations, R=self.R)


@torch.no_grad()
def batched_rollout(model, tok, device, env_factory, seeds: List[int],
                    env_kind: str, H: int, max_new_tokens: int = 10,
                    temperature: float = 1.0, top_p: float = 1.0,
                    ) -> List[EpisodeRecord]:
    """Roll out one episode per seed, batched. Returns EpisodeRecords with
    exact action-token spans for the training loss."""
    model.eval()
    envs = [env_factory(s, None) for s in seeds]
    header_ids = tok(render_header(tok, env_kind, H),
                     add_special_tokens=False)["input_ids"]
    recs = [EpisodeRecord(seed=s, ids=list(header_ids)) for s in seeds]
    obs = [e.reset() for e in envs]
    done = [False] * len(envs)

    for t in range(H):
        # 1) append the observation chunk (non-action tokens)
        for i, r in enumerate(recs):
            if done[i]:
                continue
            chunk = f"Observation: {obs[i]}\nAction:"
            r.observations.append(obs[i])
            r.ids += tok(chunk, add_special_tokens=False)["input_ids"]

        # 2) left-pad live rows and generate
        live = [i for i in range(len(recs)) if not done[i]]
        maxlen = max(len(recs[i].ids) for i in live)
        pad = tok.pad_token_id
        input_ids = torch.tensor(
            [[pad] * (maxlen - len(recs[i].ids)) + recs[i].ids for i in live],
            dtype=torch.long, device=device)
        # build the mask from known lengths (NOT from `!= pad`, since the pad
        # id can legitimately appear inside the prompt, e.g. pad == eos)
        attn = torch.zeros_like(input_ids)
        for row, i in enumerate(live):
            attn[row, maxlen - len(recs[i].ids):] = 1

        out = model.generate(
            input_ids=input_ids, attention_mask=attn,
            max_new_tokens=max_new_tokens, do_sample=True,
            temperature=temperature, top_p=top_p,
            pad_token_id=pad,
        )
        new_tokens = out[:, input_ids.shape[1]:]

        # 3) cut each row at first newline; record exact spans; step envs
        for row, i in enumerate(live):
            gen = [int(x) for x in new_tokens[row]
                   if int(x) != pad and int(x) != tok.eos_token_id]
            kept, action_text = _cut_at_newline(tok, gen)
            if action_text == "":
                action_text = "wait"  # unparsable/empty -> harmless action
            # span is [start, end) over recs.ids after appending the kept ids
            start = len(recs[i].ids)
            recs[i].ids += kept
            recs[i].action_spans.append((start, len(recs[i].ids)))
            # glue newline so the next observation starts on a fresh line
            recs[i].ids += tok("\n", add_special_tokens=False)["input_ids"]
            recs[i].actions.append(action_text)

            res = envs[i].step(action_text)
            recs[i].parsed.append(res.info["parsed_action"])
            recs[i].R = res.reward
            done[i] = res.done
            obs[i] = res.obs
    return recs


class LLMSampler:
    """Adapter so fidelity.attribute_mc_branch can query the LLM for a single
    counterfactual action given the replayed (obs, action) history."""

    def __init__(self, model, tok, device, env_kind: str, H: int,
                 max_new_tokens: int = 10, temperature: float = 1.0):
        self.model, self.tok, self.device = model, tok, device
        self.header = render_header(tok, env_kind, H)
        self.max_new_tokens, self.temperature = max_new_tokens, temperature

    @torch.no_grad()
    def __call__(self, env, obs, seed, t, salt, hist) -> str:
        torch.manual_seed(abs(hash(f"{seed}-{t}-{salt}")) % (2 ** 31))
        text = self.header + "".join(
            f"Observation: {o}\nAction: {a}\n" for o, a in hist
        ) + f"Observation: {obs}\nAction:"
        ids = self.tok(text, add_special_tokens=False,
                       return_tensors="pt").to(self.device)
        out = self.model.generate(
            **ids, max_new_tokens=self.max_new_tokens, do_sample=True,
            temperature=self.temperature, pad_token_id=self.tok.pad_token_id)
        gen = [int(x) for x in out[0, ids["input_ids"].shape[1]:]
               if int(x) != self.tok.eos_token_id]
        _, action_text = _cut_at_newline(self.tok, gen)
        return action_text if action_text else "wait"
