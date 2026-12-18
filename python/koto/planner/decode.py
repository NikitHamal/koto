"""Grammar-constrained decoding: logits outside the FSM's legal set are -inf, so every decode is valid."""
from __future__ import annotations

import torch

from .codec import decode_tokens
from .lang import Grammar
from .tokenizer import Tokenizer


@torch.no_grad()
def constrained_decode(model, tok: Tokenizer, prompt: str, temperature: float = 0.0, max_new: int = 240, seed: int | None = None):
    """Returns (program_tokens, scene_dict). With temperature 0 this is greedy; any temperature stays grammatical."""
    dev = next(model.parameters()).device
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)
    ids = [tok.BOS] + tok.encode_prompt(prompt)[: model.c.max_len - max_new - 4] + [tok.SEP]
    g, out = Grammar(), []
    model.eval()
    logits, past = model(torch.tensor([ids], device=dev))
    for _ in range(max_new):
        allowed = g.allowed()
        if not allowed:
            break
        mask = torch.full((model.c.vocab_size,), float("-inf"), device=dev)
        mask[[tok.stoi[t] for t in allowed]] = 0.0
        lg = logits[0, -1].float() + mask
        if temperature <= 0:
            nxt = int(lg.argmax())
        else:
            nxt = int(torch.multinomial(torch.softmax(lg / temperature, -1).cpu(), 1, generator=gen))
        t = tok.itos[nxt]
        g.step(t)
        out.append(t)
        if t == "<eos>":
            break
        logits, past = model(torch.tensor([[nxt]], device=dev), past)
    if g.state != "DONE":  # token budget exhausted: close the program legally rather than emit a truncated one
        out = close_program(g, out)
    return out, decode_tokens(out)


def close_program(g: Grammar, out: list[str]) -> list[str]:
    """Finish a partially generated program with the shortest legal suffix."""
    for _ in range(64):
        if g.state == "DONE":
            break
        allowed = sorted(g.allowed(), key=lambda t: (t not in ("<end_notes>", "<end>", "<eos>"), t))
        t = allowed[0]
        g.step(t)
        out.append(t)
    return out
