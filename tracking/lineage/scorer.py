"""The event scorer: a small transformer over the candidate events of one mother.

Token 0 of a group is "no division here"; every other token is a candidate pair. The pair
encoder sums its two option encodings, so a pair scores the same whichever child comes first.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def _mlp(d_in: int, w: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, w), nn.GELU(), nn.Linear(w, w))


def _positions(pair_group: torch.Tensor, n_groups: int):
    """Position of each pair inside its group."""
    if pair_group.numel() and not bool((pair_group[1:] >= pair_group[:-1]).all()):
        order = torch.argsort(pair_group, stable=True)
    else:
        order = None
    counts = torch.bincount(pair_group, minlength=n_groups)
    offsets = torch.cumsum(counts, 0) - counts
    if order is None:
        pos = (
            torch.arange(pair_group.numel(), device=pair_group.device)
            - offsets[pair_group]
        )
    else:
        pos = torch.empty_like(pair_group)
        sorted_g = pair_group[order]
        pos[order] = (
            torch.arange(pair_group.numel(), device=pair_group.device)
            - offsets[sorted_g]
        )
    return pos, counts


class EventScorer(nn.Module):
    def __init__(
        self,
        d_mother: int,
        d_opt: int,
        d_pair: int,
        width: int = 128,
        layers: int = 2,
        heads: int = 4,
        arch: str = "transformer",
        dropout: float = 0.1,
        max_tokens: int = 29,
    ):
        super().__init__()
        if arch not in ("transformer", "mlp"):
            raise ValueError(arch)
        self.arch, self.max_tokens = arch, max_tokens
        self.mother = _mlp(d_mother, width)
        self.opt = _mlp(d_opt, width)
        self.pair = _mlp(d_pair, width)
        self.tok = _mlp(width, width)
        self.null = nn.Parameter(torch.zeros(width))
        if arch == "transformer":
            layer = nn.TransformerEncoderLayer(
                width,
                heads,
                dim_feedforward=2 * width,
                dropout=dropout,
                batch_first=True,
            )
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(width, 1)

    def forward(self, mother_x, opt_x, pair_idx, pair_group, pair_x):
        G = mother_x.shape[0]
        hm = self.mother(mother_x)
        ho = self.opt(opt_x)
        hp = self.tok(
            ho[pair_idx[:, 0]] + ho[pair_idx[:, 1]] + self.pair(pair_x) + hm[pair_group]
        )
        hn = self.tok(self.null.expand(G, -1) + hm)
        pos, counts = _positions(pair_group, G)
        width = int(counts.max()) + 1 if counts.numel() else 1
        if width > self.max_tokens:
            raise ValueError(
                f"group with {width} tokens > max_tokens={self.max_tokens}"
            )
        if self.arch == "mlp":
            return self.head(hn).squeeze(-1), self.head(hp).squeeze(-1)
        tokens = hp.new_zeros(G, width, hp.shape[1])
        tokens[:, 0] = hn
        tokens[pair_group, 1 + pos] = hp
        pad = torch.arange(width, device=hp.device)[None, :] > counts[:, None]
        out = self.head(self.enc(tokens, src_key_padding_mask=pad)).squeeze(-1)
        return out[:, 0], out[pair_group, 1 + pos]


def cand_params_key(cfg: dict) -> str:
    """Key of the candidate parameters recorded in a scorer checkpoint's config."""
    return hashlib.sha1(json.dumps(cfg["cand"], sort_keys=True).encode()).hexdigest()[
        :12
    ]


def _model(cfg: dict, c: dict) -> EventScorer:
    m = cfg["model"]
    return EventScorer(
        c["mother_x"].shape[1],
        c["opt_x"].shape[1],
        c["pair_x"].shape[1],
        width=m["width"],
        layers=m["layers"],
        heads=m["heads"],
        arch=m["arch"],
        dropout=m["dropout"],
        max_tokens=cfg["cand"].get("max_pairs", 28) + 1,
    )


def _tensors(c: dict, norm: dict):
    def n(k):
        mu, sd = norm[k]
        return torch.from_numpy(
            ((c[k] - np.float32(mu)) / np.float32(sd)).astype(np.float32)
        )

    return (
        n("mother_x"),
        n("opt_x"),
        torch.from_numpy(c["pair_idx"]),
        torch.from_numpy(c["pair_group"]),
        n("pair_x"),
    )


def load_checkpoint(ckpt: Path) -> dict:
    """Scorer checkpoint: `{state_dict, config, norm, ...}`."""
    return torch.load(ckpt, map_location="cpu", weights_only=False)


@torch.no_grad()
def predict(ckpt: dict, c: dict) -> dict:
    """Logits for every group (`null_logit`) and candidate pair (`pair_logit`) of `c`."""
    model = _model(ckpt["config"], c)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    if len(c["group_meta"]) == 0:
        return {
            "null_logit": np.zeros(0, np.float32),
            "pair_logit": np.zeros(0, np.float32),
        }
    nl, pl = model(*_tensors(c, ckpt["norm"]))
    return {
        "null_logit": nl.numpy().astype(np.float32),
        "pair_logit": pl.numpy().astype(np.float32),
    }
