"""Tests for the domain-generalisation components (CPU, no data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oculoguard.data import Split  # noqa: E402
from oculoguard.dg import GradReverse, MixStyle, domain_batches  # noqa: E402


def test_mixstyle_identity_when_inactive():
    ms = MixStyle(p=1.0)
    x = torch.randn(4, 8, 5, 5)
    assert torch.equal(ms(x), x)  # no domain labels set -> identity (evaluation mode)
    ms.domains = torch.tensor([0, 0, 1, 1])
    ms.eval()
    assert torch.equal(ms(x), x)  # eval -> identity


def test_mixstyle_mixes_only_across_domains():
    torch.manual_seed(0)
    ms = MixStyle(p=1.0, alpha=0.1)
    ms.g = torch.Generator().manual_seed(0)
    # domain 0 has mean ~0, domain 1 has mean ~10; with lambda ~ Beta(0.1,0.1) outputs move
    # toward the *other* domain's statistics, never stay exactly at their own.
    x = torch.cat([torch.randn(3, 4, 6, 6), torch.randn(3, 4, 6, 6) + 10])
    ms.domains = torch.tensor([0, 0, 0, 1, 1, 1])
    y = ms(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    shift = (y.mean((1, 2, 3)) - x.mean((1, 2, 3))).abs()
    assert (shift > 1e-3).any()


def test_grad_reverse_flips_and_scales():
    x = torch.ones(3, requires_grad=True)
    GradReverse.apply(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))


def test_groupdro_upweights_worse_domain():
    q = torch.ones(2) / 2
    for _ in range(50):
        dl = torch.tensor([0.2, 1.5])
        q = q * torch.exp(0.01 * dl)
        q = q / q.sum()
    assert q[1] > q[0] and abs(float(q.sum()) - 1) < 1e-6


def test_domain_batches_are_balanced():
    def fake(n, label):
        return Split("x", np.zeros((n, 8, 8, 3), np.uint8), np.full(n, label, np.int64), pd.DataFrame({"id": range(n)}))
    it = domain_batches([fake(10, 0), fake(300, 1)], 4, torch.device("cpu"), torch.Generator().manual_seed(0))
    x, y, d = next(it)
    assert x.shape[0] == 8 and (d == 0).sum() == 4 and (d == 1).sum() == 4
    assert torch.equal(y[d == 0], torch.zeros(4, dtype=torch.long))
