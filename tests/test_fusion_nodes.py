from __future__ import annotations

from pathlib import Path

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

LEAVES = Path(__file__).parents[1] / "src/teia/conf/node/net/fusion"


def fusion(name: str, n: int):
    return instantiate(OmegaConf.load(LEAVES / f"{name}.yaml"), in_shape=[(4,)] * n)


@pytest.mark.parametrize("n", [2, 3])
def test_sum_adds_every_input(n):
    feats = [torch.randn(5, 4) for _ in range(n)]
    assert torch.allclose(fusion("sum", n)(*feats), torch.stack(feats).sum(0))


@pytest.mark.parametrize("n", [2, 3])
def test_gated_is_the_mean_at_zero_gate_and_picks_one_input_at_a_large_bias(n):
    feats, node = [torch.randn(5, 4) for _ in range(n)], fusion("gated", n)
    torch.nn.init.zeros_(node.gate.weight), torch.nn.init.zeros_(node.gate.bias)
    assert torch.allclose(node(*feats), torch.stack(feats).mean(0), atol=1e-6)
    node.gate.bias.data[1] = 100
    assert torch.allclose(node(*feats), feats[1], atol=1e-6)


def test_gated_trains_its_gate():
    node = fusion("gated", 2)
    node(torch.randn(5, 4), torch.randn(5, 4)).square().mean().backward()
    assert node.gate.weight.grad.abs().sum() > 0
