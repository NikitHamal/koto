"""Single-GPU (or CPU) training for the ~20M planner. Resumable; bf16/fp16 autocast; optional memory cap.

  python -m koto.planner.train --config configs/planner_20m.json --out runs/planner_20m
  python -m koto.planner.train --smoke      # 100-step verification run on any machine
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from .decode import constrained_decode
from .model import Planner, PlannerConfig
from .tokenizer import Tokenizer


def load_rows(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def tokenize(rows: list[dict], tok: Tokenizer, max_len: int):
    out = []
    for r in rows:
        p, q = tok.encode_prompt(r["prompt"]), tok.encode_program(r["program"])
        ids = [tok.BOS] + p + [tok.SEP] + q
        if len(ids) <= max_len:
            out.append((ids, len(p) + 2))
    return out


def batches(data, micro: int, rng: random.Random):
    idx = list(range(len(data)))
    while True:
        rng.shuffle(idx)
        for c in range(0, len(idx) - micro * 50, micro * 50):  # length-bucketed chunks reduce padding
            chunk = sorted(idx[c : c + micro * 50], key=lambda i: len(data[i][0]))
            bs = [chunk[i : i + micro] for i in range(0, len(chunk), micro)]
            rng.shuffle(bs)
            yield from bs


def collate(data, b, dev):
    L = max(len(data[i][0]) for i in b)
    x = torch.zeros(len(b), L, dtype=torch.long)
    y = torch.full((len(b), L), -100, dtype=torch.long)
    for r, i in enumerate(b):
        ids, start = data[i]
        x[r, : len(ids)] = torch.tensor(ids)
        y[r, start : len(ids)] = torch.tensor(ids[start:])  # loss on the program only; prompt is context
    return x.to(dev), y.to(dev)


def lr_at(step: int, t: dict) -> float:
    if step < t["warmup_steps"]:
        return t["lr"] * (step + 1) / t["warmup_steps"]
    u = (step - t["warmup_steps"]) / max(1, t["steps"] - t["warmup_steps"])
    return t["lr"] * (t["min_lr_frac"] + (1 - t["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * min(u, 1.0))))


@torch.no_grad()
def evaluate(model, data, tok, rows, dev, amp, n_decode: int):
    model.eval()
    tot, n, correct = 0.0, 0, 0
    for i in range(0, min(len(data), 512), 32):
        x, y = collate(data, list(range(i, min(i + 32, len(data)))), dev)
        with amp:
            lg, _ = model(x[:, :-1])
        m = y[:, 1:] != -100
        tot += F.cross_entropy(lg.float().transpose(1, 2), y[:, 1:], ignore_index=-100, reduction="sum").item()
        correct += ((lg.argmax(-1) == y[:, 1:]) & m).sum().item()
        n += m.sum().item()
    exact = valid = 0
    from ..scene import Scene
    for r in rows[:n_decode]:
        prog, scene = constrained_decode(model, tok, r["prompt"])
        exact += prog == r["program"]
        try:
            if "unsupported" not in scene:
                Scene.model_validate(scene)
            valid += 1
        except Exception:
            pass
    model.train()
    return {"val_loss": tot / max(n, 1), "token_acc": correct / max(n, 1), "exact_match": exact / max(n_decode, 1), "decode_valid": valid / max(n_decode, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/planner_20m.json")
    ap.add_argument("--out", default="runs/planner_20m")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int)
    ns = ap.parse_args()
    cfg = json.load(open(ns.config))
    t, d = cfg["train"], cfg["data"]
    if ns.smoke:
        t.update(steps=100, micro_batch=8, batch_tokens=8 * 160, warmup_steps=10, eval_every=50, ckpt_every=100)
    if ns.steps:
        t["steps"] = ns.steps
    os.makedirs(ns.out, exist_ok=True)
    torch.manual_seed(t["seed"])
    torch.set_num_threads(t["cpu_threads"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(t["gpu_mem_fraction"])
        torch.backends.cuda.matmul.allow_tf32 = True
    rows, vrows = load_rows(d["train"]), load_rows(d["val"])
    tok = Tokenizer.load(d["tokenizer"]) if os.path.exists(d["tokenizer"]) else Tokenizer.build([r["prompt"] for r in rows])
    tok.save(os.path.join(ns.out, "tokenizer.json"))
    tok.save(d["tokenizer"])
    mc = PlannerConfig.from_json(ns.config, len(tok))
    model = Planner(mc).to(dev)
    model.checkpointing = t["grad_checkpointing"]
    print(f"params={model.n_params()/1e6:.2f}M vocab={len(tok)} device={dev}", flush=True)
    data, vdata = tokenize(rows, tok, mc.max_len), tokenize(vrows, tok, mc.max_len)
    mean_len = sum(len(x[0]) for x in data[:5000]) / min(len(data), 5000)
    accum = max(1, round(t["batch_tokens"] / (t["micro_batch"] * mean_len)))
    prec = t["precision"] if t["precision"] != "auto" else ("bf16" if dev == "cuda" and torch.cuda.is_bf16_supported() else "fp16" if dev == "cuda" else "fp32")
    dt = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(prec)
    amp = torch.autocast(device_type=dev, dtype=dt) if dt else torch.autocast(device_type="cpu", enabled=False)
    scaler = torch.amp.GradScaler(enabled=prec == "fp16")
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": t["weight_decay"]}, {"params": nodecay, "weight_decay": 0.0}], lr=t["lr"], betas=tuple(t["betas"]))
    step, ck = 0, os.path.join(ns.out, "ckpt.pt")
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); step = s["step"]
        print(f"resumed at step {step}", flush=True)
    rng, it, t0 = random.Random(t["seed"] + step), None, time.time()
    it = batches(data, t["micro_batch"], rng)
    log = open(os.path.join(ns.out, "log.jsonl"), "a")
    model.train()
    while step < t["steps"]:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, t)
        loss_acc = 0.0
        for _ in range(accum):
            x, y = collate(data, next(it), dev)
            with amp:
                lg, _ = model(x[:, :-1])
            loss = F.cross_entropy(lg.float().transpose(1, 2), y[:, 1:], ignore_index=-100) / accum
            scaler.scale(loss).backward()
            loss_acc += loss.item()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0 or step == 1:
            rec = {"step": step, "loss": round(loss_acc, 4), "gnorm": round(float(gn), 3), "lr": opt.param_groups[0]["lr"], "sec": round(time.time() - t0, 1)}
            if dev == "cuda":
                rec["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % t["eval_every"] == 0 or step == t["steps"]:
            ev = evaluate(model, vdata, tok, vrows, dev, amp, 30 if ns.smoke else 150)
            ev["step"] = step
            print("EVAL", json.dumps(ev), flush=True); log.write(json.dumps({"eval": ev}) + "\n"); log.flush()
        if step % t["ckpt_every"] == 0 or step == t["steps"]:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "config": mc.to_dict()}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            torch.save({"model": model.state_dict(), "config": mc.to_dict()}, os.path.join(ns.out, "model.pt"))


if __name__ == "__main__":
    main()
