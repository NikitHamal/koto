"""Semantic evaluation of the planner on held-out prompts (python -m koto.planner.evaluate DIR VAL.jsonl N OUT.json).

Exact token match under-reports quality because adjectives ("heavy") map to a *range* of bins; so we also report
structure match (identical program after masking quantised values), per-token enum accuracy, bin error, refusal
precision/recall, and schema-validity / compile-success of every decode."""
from __future__ import annotations

import json
import sys

import torch

from ..compiler import compile_scene
from ..scene import Scene
from .decode import constrained_decode
from .model import Planner, PlannerConfig
from .tokenizer import Tokenizer


def main(d: str, val: str, n: int, out: str) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(f"{d}/model.pt", map_location=dev)
    model = Planner(PlannerConfig(**ck["config"])).to(dev)
    model.load_state_dict(ck["model"])
    tok = Tokenizer.load(f"{d}/tokenizer.json")
    rows = [json.loads(l) for l in open(val)][:n]
    s = dict(n=0, exact=0, structure=0, sounds=0, enum_ok=0, enum_n=0, valid=0, compiled=0, refuse_tp=0, refuse_fn=0, refuse_fp=0, q_abs=0.0, q_n=0, q_within8=0)
    for r in rows:
        pred, scene = constrained_decode(model, tok, r["prompt"])
        gold = r["program"]
        s["n"] += 1
        s["exact"] += pred == gold
        mask = lambda p: ["Q" if t.startswith("Q") and t[1:].isdigit() else t for t in p]
        s["structure"] += mask(pred) == mask(gold)
        sounds = lambda p: [t for t in p if t.startswith("S:") or t == "<unsup>"]
        s["sounds"] += sounds(pred) == sounds(gold)
        ge, pe = [t for t in gold if t.startswith("E:")], [t for t in pred if t.startswith("E:")]
        s["enum_n"] += len(ge)
        s["enum_ok"] += sum(a == b for a, b in zip(ge, pe)) if len(ge) == len(pe) else 0
        gu, pu = "<unsup>" in gold, "<unsup>" in pred
        s["refuse_tp"] += gu and pu; s["refuse_fn"] += gu and not pu; s["refuse_fp"] += pu and not gu
        if mask(pred) == mask(gold):
            for a, b in zip(pred, gold):
                if a.startswith("Q") and a[1:].isdigit():
                    s["q_abs"] += abs(int(a[1:]) - int(b[1:])); s["q_n"] += 1; s["q_within8"] += abs(int(a[1:]) - int(b[1:])) <= 8
        try:
            if "unsupported" not in scene:
                Scene.model_validate(scene); compile_scene(scene); s["compiled"] += 1
            else:
                s["compiled"] += 1
            s["valid"] += 1
        except Exception:
            pass
    k = max(s["n"], 1)
    res = {"n": s["n"], "exact_token_match": s["exact"] / k, "structure_match": s["structure"] / k, "sound_sequence_match": s["sounds"] / k,
           "enum_token_accuracy": s["enum_ok"] / max(s["enum_n"], 1), "schema_valid_rate": s["valid"] / k, "compile_success_rate": s["compiled"] / k,
           "refusal_recall": s["refuse_tp"] / max(s["refuse_tp"] + s["refuse_fn"], 1), "refusal_precision": s["refuse_tp"] / max(s["refuse_tp"] + s["refuse_fp"], 1),
           "mean_abs_bin_error_when_structure_matches": s["q_abs"] / max(s["q_n"], 1), "bins_within_8_of_gold": s["q_within8"] / max(s["q_n"], 1)}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
