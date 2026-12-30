"""Skip-gram with negative sampling over item pairs, in torch: the training behind item2vec.

The only module that imports torch, so evaluating, exporting and testing the other methods
does not pay for it. `models.ItemEmbedding.fit` calls `fit`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn.functional import logsigmoid

if TYPE_CHECKING:
    from recommend.models import Recipe

NOISE_POWER = 0.75  # negatives are drawn from basket counts to this power, as in word2vec


@dataclass(frozen=True)
class Fitted:
    vectors: np.ndarray  # the input table, float32, one row per item
    last_loss: float
    n_pairs: int  # pairs trained on, after subsampling
    device: str


def fit(pairs: np.ndarray, counts: np.ndarray, recipe: Recipe, seed: int) -> Fitted:
    """Train on `[centre, context]` index pairs; `counts` is the basket count per item."""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(seed)
    pair_rows = torch.as_tensor(pairs).to(device)
    if recipe.subsample:
        pair_rows = subsample(pair_rows, counts, recipe.subsample, generator)
    noise = torch.as_tensor(counts**NOISE_POWER / (counts**NOISE_POWER).sum(), dtype=torch.float32)
    emb_in, last_loss = train(pair_rows, noise.to(device), len(counts), recipe, generator)
    vectors = emb_in.weight.detach().cpu().numpy().astype(np.float32)
    return Fitted(vectors, last_loss, len(pair_rows), device)


def subsample(
    pairs: torch.Tensor, counts: np.ndarray, threshold: float, generator: torch.Generator
) -> torch.Tensor:
    """Keep a pair with p = sqrt(t / f) + t / f of its centre item's frequency f (word2vec)."""
    device = pairs.device
    freq = torch.as_tensor(counts / counts.sum(), dtype=torch.float32).to(device)
    keep_p = torch.clamp((threshold / freq).sqrt() + threshold / freq, max=1.0)
    draw = torch.rand(len(pairs), generator=generator, device=device)
    return pairs[draw < keep_p[pairs[:, 0]]]


def train(
    pairs: torch.Tensor,
    noise: torch.Tensor,
    n_items: int,
    recipe: Recipe,
    generator: torch.Generator,
) -> tuple[torch.nn.Embedding, float]:
    """Run Adam over shuffled batches; return the input table and the last batch's loss."""
    device, dim = pairs.device, recipe.dim
    emb_in = torch.nn.Embedding(n_items, dim).to(device)
    emb_out = torch.nn.Embedding(n_items, dim).to(device)
    torch.nn.init.uniform_(emb_in.weight, -0.5 / dim, 0.5 / dim)
    torch.nn.init.zeros_(emb_out.weight)
    opt = torch.optim.Adam([*emb_in.parameters(), *emb_out.parameters()], lr=recipe.learning_rate)
    steps = recipe.epochs * ((len(pairs) + recipe.batch_size - 1) // recipe.batch_size)
    step = 0
    loss = torch.tensor(float("nan"))
    for _ in range(recipe.epochs):
        order = torch.randperm(len(pairs), generator=generator, device=device)
        for start in range(0, len(order), recipe.batch_size):
            if recipe.lr_decay:
                for group in opt.param_groups:
                    group["lr"] = recipe.learning_rate * (1 - step / steps)
            batch = pairs[order[start : start + recipe.batch_size]]
            neg = torch.multinomial(
                noise, len(batch) * recipe.negatives, replacement=True, generator=generator
            ).view(len(batch), recipe.negatives)
            centre = emb_in(batch[:, 0])
            pos = (centre * emb_out(batch[:, 1])).sum(-1)
            negs = torch.bmm(emb_out(neg), centre.unsqueeze(-1)).squeeze(-1)
            loss = -(logsigmoid(pos) + logsigmoid(-negs).sum(-1)).mean()
            opt.zero_grad()
            torch.autograd.backward(loss)
            opt.step()
            step += 1
    return emb_in, loss.item()
