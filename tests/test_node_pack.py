from __future__ import annotations

import torch

from teia.node.net.many_to_one.agnostic.node_pack import NodePack
from teia.node.net.many_to_one.agnostic.node_unpack import NodeUnpack


def test_pack_unpack_round_trip():
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    rows = torch.arange(5.0).unsqueeze(-1).repeat(1, 4)
    pack = NodePack(in_shape=[(4,), (3, 4), (3,)], attr_dim=2)
    out = pack(rows, torch.zeros(2, 3, 4), mask)
    assert out.shape == (2, 3, 6) and out[0, 2].abs().sum() == 0
    assert torch.equal(out[..., 0][mask], rows[:, 0])
    assert torch.equal(NodeUnpack(in_shape=[(3, 4), (3,)])(out, mask), out[mask])
