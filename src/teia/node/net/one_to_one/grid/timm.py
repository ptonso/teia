"""
Timm Backbone Encoder.

Source:
  - title: "PyTorch Image Models"
    url: "https://github.com/huggingface/pytorch-image-models"
    year: 2019

Description:
  Wraps timm feature backbones as Teia encoders. The module delegates architecture details to timm and exposes selected feature maps to downstream necks or heads.

Adaptations:
  - Uses Teia shape contracts and datamodule-driven configuration around the upstream model.

Taxonomy note: the fan depends on the mode. The node is filed at its dominant ``one_to_one`` use; the spatial and grid modes are ``one_to_many`` uses of it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from teia.core.deps import require_dependency
from teia.base.net import TeiaNode
from teia.node.net._checkpoint import BlockCheckpointing


class TimmEncoder(BlockCheckpointing, TeiaNode):
    """timm backbone over ``(C, H, W)``, in one of four modes. The defaults give the model exactly as timm ships it.

        pooled  (default):        x -> (D,)
        spatial (out_indices):    x -> one (C_s, H_s, W_s) map per selected stage
        tokens  (tokens=True):    x -> (N, D) patch tokens, prefix tokens dropped
        grid    (grid=True):      x -> ((D,), (N, D)) the pooled vector and the patch tokens it pools

    ``patch_size``, ``depth``, ``frozen_blocks`` and ``grid`` need a ViT (a timm model of uniform ``blocks`` that
    declares ``num_prefix_tokens``). They act after the weights load. Every parameter of a ViT carries
    ``_layer_id`` for layer-wise rate decay in an optimizer: 0 before the blocks, i + 1 for block i, depth + 1 after them.

    Args:
        model_name: Any timm model identifier.
        pretrained: Load pretrained weights.
        freeze: Freeze every parameter and keep the model in eval mode.
        global_pool: Pool of the pooled and grid modes (``avg``, ``max``, ``token``...). Unset keeps the model's own pool, the one its weights were trained with.
        out_indices: Stages to return; selects the spatial mode.
        tokens: Return patch tokens; selects the tokens mode.
        grid: Return the pooled vector and the patch tokens; selects the grid mode.
        img_size: Input side of a ViT in pixels, position embeddings resampled; the pretrained one when unset. A model that reads any size ignores it.
        patch_size: Patch side of a ViT in pixels, patch embedding resampled; the pretrained one when unset.
        depth: Keep this many leading ViT blocks; all of them when unset.
        frozen_blocks: Freeze everything before the ViT blocks and this many leading blocks.
        grad_checkpointing: Recompute every k-th block in backward: 0 none, 1 every block, k blocks 0, k, 2k, ...; same output, less memory. A model without ``blocks`` takes only 0 or 1 (timm ``set_grad_checkpointing``).
        chunk_size: Encode this many images at a time, so memory follows the chunk and not the batch; every mode but spatial.
        chunk_checkpoint: Recompute each chunk in the backward pass in training; off, the chunks only bound the size of each forward call.
        model_args: Any other argument of ``timm.create_model`` (``drop_path_rate``, ``aa_layer``, ``dynamic_img_size``...).
    """

    def build_module(
        self,
        model_name: str = "resnet18",
        pretrained: bool = True,
        freeze: bool = False,
        global_pool: Optional[str] = None,
        out_indices: Optional[Sequence[int]] = None,
        tokens: bool = False,
        grid: bool = False,
        img_size: Optional[int] = None,
        patch_size: Optional[int] = None,
        depth: Optional[int] = None,
        frozen_blocks: int = 0,
        grad_checkpointing: int = 0,
        chunk_size: Optional[int] = None,
        chunk_checkpoint: bool = True,
        model_args: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        require_dependency("timm", "TimmEncoder")
        import timm

        self.model_name = model_name
        self.freeze = freeze
        self.chunk_size = chunk_size
        self.chunk_checkpoint = chunk_checkpoint
        self._spatial, self._tokens, self._grid = out_indices is not None, tokens, grid
        if self._spatial + tokens + grid > 1:
            raise ValueError("TimmEncoder: out_indices, tokens and grid select different modes; set one.")
        if chunk_size is not None and (chunk_size < 1 or self._spatial):
            raise ValueError(f"TimmEncoder.chunk_size must be a positive int and excludes the spatial mode; got {chunk_size} with out_indices={out_indices}.")

        mode = {"features_only": True, "out_indices": tuple(out_indices)} if self._spatial else {"num_classes": 0}
        in_chans = int(self.in_shape[0]) if self.in_shape is not None else 3
        self._model = timm.create_model(model_name, pretrained=pretrained, in_chans=in_chans, **mode, **(model_args or {}))

        # after the weights load, so a pool they were not trained with is refused instead of added at random
        if global_pool is not None and not self._spatial:
            self._model.reset_classifier(0, global_pool)

        self._reshape_vit(img_size, patch_size, depth, frozen_blocks)

        if self._spatial:
            self._channels = list(self._model.feature_info.channels())
            self._strides = list(self._model.feature_info.reduction())
        else:
            self._out_features = self._model.num_features
        blocks = None if self._spatial else getattr(self._model, "blocks", None)
        if blocks is not None:
            self.checkpoint_blocks(blocks, grad_checkpointing)
        elif grad_checkpointing == 1:
            self._model.set_grad_checkpointing(True)
        elif grad_checkpointing:
            raise ValueError(f"TimmEncoder.grad_checkpointing other than 0 or 1 needs a model with blocks; got {grad_checkpointing} for {self.model_name}.")
        if freeze:
            self._model.requires_grad_(False).eval()

    def _reshape_vit(self, img_size: Optional[int], patch_size: Optional[int], depth: Optional[int], frozen_blocks: int) -> None:
        model = self._model
        if self._spatial or not (hasattr(model, "num_prefix_tokens") and hasattr(model, "blocks")):
            if patch_size is not None or depth is not None or frozen_blocks or self._grid:
                raise ValueError(f"TimmEncoder: patch_size, depth, frozen_blocks and grid need a ViT outside the spatial mode; got {self.model_name}.")
            return

        if img_size is not None or patch_size is not None:
            if not hasattr(model, "set_input_size"):
                raise ValueError(f"TimmEncoder: {self.model_name} cannot be resized after its weights load; pass model_args.img_size instead of img_size and patch_size.")
            model.set_input_size(img_size=img_size and (img_size, img_size), patch_size=patch_size and (patch_size, patch_size))

        n = len(model.blocks)
        if depth is not None and not 0 < depth <= n:
            raise ValueError(f"TimmEncoder.depth must be in 1..{n}; got {depth}.")
        model.blocks = model.blocks[:depth]
        n = len(model.blocks)
        if not 0 <= frozen_blocks <= n:
            raise ValueError(f"TimmEncoder.frozen_blocks must be in 0..{n}; got {frozen_blocks}.")

        for name, p in model.named_parameters():
            root, *path = name.split(".")
            p._layer_id = int(path[0]) + 1 if root == "blocks" else n + 1 if root in ("norm", "fc_norm", "attn_pool", "head") else 0
            if frozen_blocks and p._layer_id <= frozen_blocks:
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self._model.eval()
        return self

    def forward(self, img: Tensor) -> "Tensor | tuple[Tensor, ...]":
        if self.chunk_size is None:
            return self._encode(img)
        chunks = img.split(self.chunk_size)
        if self.chunk_checkpoint and self.training and not self.freeze:
            parts = [checkpoint(self._encode, chunk, use_reentrant=False) for chunk in chunks]
        else:
            parts = [self._encode(chunk) for chunk in chunks]
        return tuple(torch.cat(p) for p in zip(*parts)) if self._grid else torch.cat(parts)

    def _encode(self, img: Tensor) -> "Tensor | tuple[Tensor, ...]":
        if self._grid:
            tokens = self._model.forward_features(img)
            return self._model.forward_head(tokens), tokens[:, self._model.num_prefix_tokens :]
        if self._tokens:
            return self._model.forward_features(img)[:, getattr(self._model, "num_prefix_tokens", 0) :]
        if self._spatial:
            tensors = tuple(self._model(img))
            return tensors[0] if len(tensors) == 1 else tensors
        return self._model(img)
