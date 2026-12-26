"""
Block Checkpointing.

Source:
  - title: "Training Deep Nets with Sublinear Memory Cost"
    url: "https://arxiv.org/abs/1604.06174"
    year: 2016

Description:
  Activation checkpointing of every k-th block of an encoder, shared by the encoders through ``BlockCheckpointing``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class BlockCheckpointing:
    """Mixin for encoders whose backbone is a list of blocks.

    ``checkpoint_blocks(blocks, every)`` makes blocks 0, k, 2k, ... keep only their input and run again in the
    backward pass of a training step with gradient: 1 checkpoints every block, 0 none, and a k between trades less
    memory for less recomputation. Each block's forward is replaced on the instance, so module and parameter names,
    and with them the weights, stay those of the backbone.
    """

    def checkpoint_blocks(self, blocks: Sequence[nn.Module], every: int) -> None:
        if every < 0:
            raise ValueError(f"{type(self).__name__}.grad_checkpointing must be 0 or more; got {every}.")
        for block in list(blocks)[::every] if every else []:
            block.forward = partial(_recompute, block, block.forward)


def _recompute(block: nn.Module, forward: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    if block.training and torch.is_grad_enabled():
        return checkpoint(forward, *args, use_reentrant=False, **kwargs)
    return forward(*args, **kwargs)
