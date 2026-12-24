"""One training run: grpo or sft, one adapter size, one learning rate, one seed.

python train.py --method grpo --adapter tiny-u13-tied --lr 1e-3 --seed 0
"""
import argparse
import json
import os
import random
import signal
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor

from data import load_split
from evaluate import evaluate
from prompt import build_prompt, target_text
from score import format_ok, reward
from tinylora import add_tinylora, TARGETS

ADAPTERS = {
    "tiny-u13-tied": dict(kind="tiny", u=13, tie=True),   # 13 params in total
    "tiny-u13": dict(kind="tiny", u=13, tie=False),       # 13 per layer
    "lora-r1": dict(kind="lora", r=1),
    "lora-r64": dict(kind="lora", r=64),
}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--method", choices=["grpo", "sft", "none"], default="grpo")
    p.add_argument("--adapter", choices=list(ADAPTERS), default="tiny-u13-tied")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--reward", choices=["full", "format"], default="full",
                   help="format = reward only clean json, the control run")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=32, help="prompts per step")
    p.add_argument("--group", type=int, default=4, help="samples per prompt for grpo")
    p.add_argument("--micro", type=int, default=8, help="sequences per forward pass")
    p.add_argument("--gen-chunk", type=int, default=8, help="prompts per generate call")
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--max-steps", type=int, default=0, help="stop early, for benchmarks and tests")
    p.add_argument("--train-docs", type=int, default=0, help="use only the first n training docs")
    p.add_argument("--eval-docs", type=int, default=0, help="use only the first n docs of each eval split")
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--dtype", choices=list(DTYPES), default="fp16")
    p.add_argument("--no-ckpt", action="store_true", help="turn off gradient checkpointing")
    p.add_argument("--eval-splits", default="val,test_seen,test_unseen")
    p.add_argument("--out", default="results")
    p.add_argument("--name", default="")
    return p.parse_args()


def load_model(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=DTYPES[args.dtype]).to(device)
    model.config.use_cache = True
    cfg = ADAPTERS[args.adapter]
    if args.method == "none":
        for p in model.parameters():
            p.requires_grad_(False)
    elif cfg["kind"] == "tiny":
        os.makedirs("cache", exist_ok=True)
        cache = os.path.join("cache", args.model.replace("/", "_") + "_svd_r2.pt")
        add_tinylora(model, u=cfg["u"], tie=cfg["tie"], cache=cache)
    else:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=cfg["r"], lora_alpha=32, lora_dropout=0.0,
                                                 target_modules=TARGETS))
    # trainable weights stay in fp32 even when the frozen model is fp16
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if args.method != "none" and not args.no_ckpt:
        # recompute activations in the backward pass, a 3b model will not fit on a t4 otherwise
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tok, model, n, device


def stop_ids(model, tok):
    ids = model.generation_config.eos_token_id
    ids = ids if isinstance(ids, list) else [ids]
    return set(ids) | {tok.eos_token_id, tok.pad_token_id}


def cut(ids, stops):
    # keep tokens up to and including the first stop token
    out = []
    for t in ids:
        out.append(t)
        if t in stops:
            break
    return out


class FailOnNan(LogitsProcessor):
    # raise before sampling, a nan reaching torch.multinomial on cuda kills the whole process
    def __call__(self, input_ids, scores):
        if torch.isnan(scores).any() or torch.isposinf(scores).any():
            raise FloatingPointError("logits went to inf/nan")
        return scores


@torch.no_grad()
def sample(model, tok, prompts, group, max_new, chunk):
    # a few prompts at a time, all 128 samples at once do not fit on a 16gb card
    model.eval()
    out = []
    for i in range(0, len(prompts), chunk):
        enc = tok(prompts[i:i + chunk], return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                             repetition_penalty=1.0, max_new_tokens=max_new, use_cache=True,
                             num_return_sequences=group, pad_token_id=tok.pad_token_id,
                             logits_processor=[FailOnNan()])
        out += gen[:, enc.input_ids.shape[1]:].tolist()
    return out


def logprob_loss(model, prompt_ids, completions, weights, n_tokens, autocast, scaler, micro):
    """Sum of weight * log p(token) over completion tokens, divided by n_tokens, backpropagated."""
    model.train()
    for i in range(0, len(completions), micro):
        rows = list(zip(prompt_ids[i:i + micro], completions[i:i + micro], weights[i:i + micro]))
        longest = max(len(p) + len(c) for p, c, _ in rows)
        keep = max(len(c) for _, c, _ in rows) + 1
        ids, mask, wts = [], [], []
        for p, c, w in rows:
            # pad on the left so every completion ends at the right edge,
            # then only the last `keep` positions need logits over the vocab
            fill = longest - len(p) - len(c)
            ids.append([0] * fill + p + c)
            mask.append([0] * fill + [1] * (len(p) + len(c)))
            wts.append([0.0] * (fill + len(p)) + [w] * len(c))
        ids = torch.tensor(ids, device=model.device)
        mask = torch.tensor(mask, device=model.device)
        wts = torch.tensor(wts, device=model.device)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)  # same positions generate() used
        with autocast:
            logits = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                           logits_to_keep=keep).logits[:, :-1].float()
        targets = ids[:, -keep + 1:]
        logp = torch.log_softmax(logits, -1).gather(-1, targets[..., None]).squeeze(-1)
        loss = -(logp * wts[:, -keep + 1:]).sum() / n_tokens
        scaler.scale(loss).backward()


def main():
    args = get_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tag = "-formatreward" if args.reward == "format" else ""
    name = args.name or f"{args.method}{tag}_{args.adapter}_lr{args.lr:g}_s{args.seed}"
    folder = os.path.join(args.out, name)
    os.makedirs(folder, exist_ok=True)

    tok, model, n_params, device = load_model(args)
    print(f"{name}: {n_params:,} trainable parameters on {device}", flush=True)
    use_fp16 = device == "cuda" and args.dtype == "fp16"
    autocast = torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    stops = stop_ids(model, tok)

    docs = load_split("train")
    if args.train_docs:
        docs = docs[:args.train_docs]
    order = []
    for _ in range(int(-(-args.epochs // 1))):
        order += random.sample(docs, len(docs))
    order = order[:int(len(docs) * args.epochs)]
    steps = len(order) // args.batch
    if args.max_steps:
        steps = min(steps, args.max_steps)

    start = time.time()
    diverged = None
    done_before = 0.0  # training seconds from earlier sessions
    if args.method != "none":
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        ckpt = os.path.join(folder, "ckpt.pt")
        first = 0
        if os.path.exists(ckpt):
            # pick up a run that an earlier kaggle session had to stop
            state = torch.load(ckpt, weights_only=False)
            for p, saved in zip(params, state["params"]):
                p.data.copy_(saved)
            opt.load_state_dict(state["opt"])
            scaler.load_state_dict(state["scaler"])
            torch.set_rng_state(state["rng"])
            if state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(state["cuda_rng"])
            first, done_before = state["step"] + 1, state["seconds"]
            print(f"resuming at step {first}", flush=True)

        def save(step):
            state = {"params": [p.detach().cpu() for p in params], "opt": opt.state_dict(),
                     "scaler": scaler.state_dict(), "rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                     "step": step, "seconds": done_before + time.time() - start}
            torch.save(state, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)

        # the scheduler sends SIGTERM when the session is out of time: finish the step, save, exit
        stop = []
        signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
        log = open(os.path.join(folder, "log.jsonl"), "a" if first else "w")
        for step in range(first, steps):
            batch = order[step * args.batch:(step + 1) * args.batch]
            prompts = [build_prompt(tok, d) for d in batch]
            prompt_ids = [tok(p).input_ids for p in prompts]
            info = {"step": step}

            if args.method == "grpo":
                try:
                    with autocast:
                        raw = sample(model, tok, prompts, args.group, args.max_new, args.gen_chunk)
                except FloatingPointError as e:
                    # this lr broke the model, score it as it is
                    print(f"step {step}: diverged ({e})", flush=True)
                    diverged = step
                    break
                comps = [cut(c, stops) for c in raw]
                texts = tok.batch_decode(comps, skip_special_tokens=True)
                if args.reward == "format":
                    rewards = torch.tensor([float(format_ok(t)) for t in texts])
                else:
                    rewards = torch.tensor([reward(t, batch[i // args.group]["truth"]) for i, t in enumerate(texts)])
                r = rewards.view(-1, args.group)
                adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1).tolist()
                rep_prompts = [p for p in prompt_ids for _ in range(args.group)]
                n_tokens = sum(len(c) for c in comps)
                logprob_loss(model, rep_prompts, comps, adv, n_tokens, autocast, scaler, args.micro)
                info.update(reward=rewards.mean().item(), solved=(rewards == 1).float().mean().item(),
                            length=n_tokens / len(comps))
            else:
                comps = [tok(target_text(d)).input_ids + [tok.eos_token_id] for d in batch]
                n_tokens = sum(len(c) for c in comps)
                logprob_loss(model, prompt_ids, comps, [1.0] * len(comps), n_tokens, autocast, scaler, args.micro)

            scaler.unscale_(opt)
            info["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            info["seconds"] = round(time.time() - start, 1)
            log.write(json.dumps(info) + "\n")
            log.flush()
            if step % 10 == 0 or step == steps - 1:
                print(json.dumps(info), flush=True)
            if step % 10 == 9 or step == steps - 1 or stop:
                save(step)
            if stop:
                print(f"stopped at step {step}, saved, will resume next session", flush=True)
                sys.exit(0)
    train_seconds = done_before + time.time() - start

    result = {"name": name, "args": vars(args), "trainable_params": n_params, "steps": steps, "diverged_at": diverged,
              "train_seconds": round(train_seconds), "eval": {}}
    for split in args.eval_splits.split(","):
        eval_docs = load_split(split)
        if args.eval_docs:
            eval_docs = eval_docs[:args.eval_docs]
        summary, per_doc = evaluate(model, tok, eval_docs, args.eval_batch, args.max_new, autocast)
        result["eval"][split] = summary
        with open(os.path.join(folder, f"{split}.jsonl"), "w") as f:
            f.writelines(json.dumps(row) + "\n" for row in per_doc)
        print(split, json.dumps(summary), flush=True)

    trained = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    trained = {k: v.half() if v.numel() > 1000 else v for k, v in trained.items()}
    if trained and not args.train_docs:
        torch.save(trained, os.path.join(folder, "adapter.pt"))
    result["total_seconds"] = round(done_before + time.time() - start)
    with open(os.path.join(folder, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    if os.path.exists(os.path.join(folder, "ckpt.pt")):
        os.remove(os.path.join(folder, "ckpt.pt"))


if __name__ == "__main__":
    main()
