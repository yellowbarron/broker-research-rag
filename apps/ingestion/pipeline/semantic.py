"""Stage-2 semantic split: divide an oversized TEXT chunk at topic-shift boundaries.

Embeds sentences with a small local model (all-MiniLM-L6-v2 via `transformers` — no new
dependency, torch is already present for Docling) and cuts where consecutive-sentence similarity
dips into its low tail, or when the running piece would exceed the token target. Only oversized
text reaches here; tables/figures are never split. See doc/decisions.md.

`split_text` takes an injected `count_tokens` so it stays decoupled from the chunker's tokenizer.
"""
from __future__ import annotations

import re
from functools import lru_cache

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Sentence boundary: end punctuation followed by whitespace and a capital/opening token.
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@lru_cache(maxsize=1)
def _model_and_tokenizer():
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    model.eval()
    return model, tok


def _split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT.split(text) if s.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _embed(sentences: list[str]):
    import torch

    model, tok = _model_and_tokenizer()
    enc = tok(sentences, padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        hidden = model(**enc).last_hidden_state  # (n, seq, dim)
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)  # mean pooling
    return torch.nn.functional.normalize(pooled, dim=1)


def split_text(text: str, count_tokens, target_tokens: int = 512,
               percentile: int = 90) -> list[str]:
    """Split `text` into topic-coherent pieces, each roughly ≤ target_tokens.

    Returns `[text]` unchanged if it's already within budget or can't be sentence-split. A break
    is placed where sentence-to-sentence similarity falls into its low `(100-percentile)%` tail,
    or when the running piece reaches target_tokens.
    """
    if count_tokens(text) <= target_tokens:
        return [text]
    sents = _split_sentences(text)
    if len(sents) <= 1:
        return [text]

    import torch

    emb = _embed(sents)
    sims = torch.nn.functional.cosine_similarity(emb[:-1], emb[1:]).tolist()  # len n-1
    srt = sorted(sims)
    cutoff = int(len(srt) * (100 - percentile) / 100)
    thresh = srt[min(cutoff, len(srt) - 1)] if srt else 0.0

    sent_tokens = [count_tokens(s) for s in sents]
    pieces: list[str] = []
    cur: list[str] = []
    running = 0
    for i, s in enumerate(sents):
        cur.append(s)
        running += sent_tokens[i]
        last = i == len(sents) - 1
        at_break = i < len(sims) and sims[i] < thresh
        over_budget = running >= target_tokens
        if not last and (at_break or over_budget):
            pieces.append(" ".join(cur))
            cur, running = [], 0
    if cur:
        pieces.append(" ".join(cur))
    return pieces or [text]
