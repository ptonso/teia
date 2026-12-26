"""
Hugging Face Encoder.

Source:
  - title: "Transformers: State-of-the-Art Natural Language Processing"
    url: "https://github.com/huggingface/transformers"
    year: 2020

Description:
  Wraps the encoders of the transformers library as Teia encoders, for images (DINOv2, SigLIP), video (VideoMAE), waveforms (wav2vec 2.0, HuBERT), spectrograms (Whisper, AST) or any other model that reads one tensor. The model delegates architecture details to transformers and returns a pooled vector or the token sequence.

Adaptations:
  - The input tensor goes to the model's ``main_input_name``. Resizing and normalization belong to the datamodule, with the statistics the checkpoint was trained with.
  - Weights the checkpoint lacks raise an error, where transformers would start them at random with a warning.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from torch import Tensor, nn

from teia.base.net import TeiaNode
from teia.node.net._checkpoint import BlockCheckpointing
from teia.core.deps import require_dependency

POOLS = ("mean", "cls", "pooler")
MASK_WEIGHTS = ("masked_spec_embed", "mask_token")  # replace masked input in pretraining and SpecAugment; many checkpoints omit them


class HFEncoder(BlockCheckpointing, TeiaNode):
    """transformers model over one input tensor, in one of two modes.

        pooled  (default):        x -> (D,)
        tokens  (tokens=True):    x -> (N, D)

    A model with several parts needs ``model_class`` or ``submodule`` to name the one that encodes. Every parameter
    carries ``_layer_id`` for layer-wise rate decay in an optimizer, as in ``TimmEncoder``: 0 before the blocks,
    i + 1 for block i, depth + 1 after them. ``model_args.num_hidden_layers`` keeps the first blocks.

    Args:
        model_name: Hub identifier or local folder of the checkpoint.
        pretrained: Load the weights; off, the architecture of ``model_name`` starts at random.
        freeze: Freeze every parameter and keep the model in eval mode.
        model_class: Name of the transformers class that builds the model; one tower of a two-tower checkpoint has its own (``SiglipVisionModel``).
        submodule: Dotted path of the part of the model to run (``encoder`` of Whisper, ``vision_model`` of CLIP); the whole model when unset.
        pool: ``mean`` of the tokens, ``cls`` for the first token, ``pooler`` for the model's own pooler.
        tokens: Return the token sequence; selects the tokens mode.
        prefix_tokens: Leading tokens (class, registers) left out of the mean and of the token sequence.
        layer: Read this entry of ``hidden_states`` (0 is the embedding output); the final output when unset.
        frozen_blocks: Freeze everything before the blocks and this many leading blocks.
        grad_checkpointing: Recompute every k-th block in backward: 0 none, 1 every block, k blocks 0, k, 2k, ...; same output, less memory. A model without uniform blocks takes only 0 or 1 (transformers ``gradient_checkpointing_enable``).
        model_args: Extra arguments of ``from_pretrained``: a ``revision``, or any field of the model's config.
        forward_args: Extra arguments of each forward call (``interpolate_pos_encoding``).
    """

    def build_module(
        self,
        model_name: str = "facebook/dinov2-small",
        pretrained: bool = True,
        freeze: bool = False,
        model_class: str = "AutoModel",
        submodule: Optional[str] = None,
        pool: str = "mean",
        tokens: bool = False,
        prefix_tokens: int = 0,
        layer: Optional[int] = None,
        frozen_blocks: int = 0,
        grad_checkpointing: int = 0,
        model_args: Optional[Mapping[str, Any]] = None,
        forward_args: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        require_dependency("transformers", "HFEncoder")
        import transformers

        if pool not in POOLS:
            raise ValueError(f"HFEncoder.pool must be one of {POOLS}; got {pool!r}.")
        self._pooler = pool == "pooler" and not tokens
        if self._pooler and layer is not None:
            raise ValueError("HFEncoder.layer needs pool 'mean' or 'cls', or the tokens mode: the pooler reads the final output.")
        self.model_name, self.freeze, self.pool, self.tokens, self.prefix_tokens, self.layer = model_name, freeze, pool, tokens, prefix_tokens, layer
        self.forward_args = {**(forward_args or {}), **({} if layer is None else {"output_hidden_states": True})}

        factory, args = getattr(transformers, model_class), dict(model_args or {})
        if pretrained:
            model, info = factory.from_pretrained(model_name, output_loading_info=True, **args)
            unused = MASK_WEIGHTS if self._pooler else (*MASK_WEIGHTS, "pooler.")
            missing = sorted(k for k in info["missing_keys"] if k.startswith(submodule or "") and not any(u in k for u in unused))
            if missing:
                raise ValueError(f"HFEncoder: the checkpoint {model_name} has no weights for {missing}.")
            # transformers leaves a missing weight as uninitialised memory, often NaN
            for name in info["missing_keys"]:
                if any(u in name for u in MASK_WEIGHTS):
                    nn.init.zeros_(model.get_parameter(name))
        else:
            config = transformers.AutoConfig.from_pretrained(model_name, **args)
            model = factory.from_config(config) if hasattr(factory, "from_config") else factory(config)

        config = model.config
        if submodule is not None:
            model = model.get_submodule(submodule)
        elif {"text_config", "vision_config"} <= set(getattr(config, "sub_configs", ())) or (config.is_encoder_decoder and model.main_input_name != "pixel_values"):
            raise ValueError(f"HFEncoder: {model_name} has several parts; name the one that encodes in submodule, from {[n for n, _ in model.named_children()]}.")

        self._model = model.float()  # checkpoints stored in half precision load as such
        self._input = model.main_input_name
        blocks = self._blocks()
        if blocks is not None:
            self.checkpoint_blocks(blocks, grad_checkpointing)
        elif grad_checkpointing == 1:
            model.gradient_checkpointing_enable()
        elif grad_checkpointing:
            raise ValueError(f"HFEncoder.grad_checkpointing other than 0 or 1 needs a model of num_hidden_layers uniform blocks; got {grad_checkpointing} for {model_name}.")
        self._tag_layers(frozen_blocks)
        if freeze:
            model.requires_grad_(False)
        self.train()

    def _blocks_name(self) -> Optional[str]:
        depth = getattr(self._model.config, "num_hidden_layers", None)
        lists = {n: sum(p.numel() for p in m.parameters()) for n, m in self._model.named_modules() if isinstance(m, nn.ModuleList) and len(m) == depth}
        return max(lists, key=lists.get, default=None)  # a stem can hold as many layers; the blocks hold the most weights

    def _blocks(self) -> Optional[nn.ModuleList]:
        name = self._blocks_name()
        return None if name is None else self._model.get_submodule(name)

    def _tag_layers(self, frozen_blocks: int) -> None:
        depth = getattr(self._model.config, "num_hidden_layers", None)
        blocks = self._blocks_name()
        if blocks is None:
            if frozen_blocks:
                raise ValueError(f"HFEncoder.frozen_blocks needs a model of num_hidden_layers uniform blocks; got {self.model_name}.")
            return
        if not 0 <= frozen_blocks <= depth:
            raise ValueError(f"HFEncoder.frozen_blocks must be in 0..{depth}; got {frozen_blocks}.")

        after = 0
        for name, p in self._model.named_parameters():
            if name.startswith(f"{blocks}."):
                p._layer_id, after = int(name[len(blocks) + 1 :].split(".")[0]) + 1, depth + 1
            else:
                p._layer_id = after
            if frozen_blocks and p._layer_id <= frozen_blocks:
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self._model.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:
        # teia waveforms are mono [B, 1, T]; transformers reads them as [B, T]
        if self._input == "input_values" and x.ndim == 3 and x.shape[1] == 1:
            x = x.squeeze(1)
        out = self._model(**{self._input: x}, **self.forward_args)
        if self._pooler:
            if getattr(out, "pooler_output", None) is None:
                raise ValueError(f"HFEncoder: {self.model_name} has no pooler; use pool 'mean' or 'cls'.")
            return out.pooler_output.flatten(1)

        # token sequence [B, N, D]; a convolutional model returns a map
        h = out.last_hidden_state if self.layer is None else out.hidden_states[self.layer]
        if h.ndim == 4:
            h = h.flatten(2).transpose(1, 2)

        if self.pool == "cls" and not self.tokens:
            return h[:, 0]
        h = h[:, self.prefix_tokens :]
        return h if self.tokens else h.mean(1)
