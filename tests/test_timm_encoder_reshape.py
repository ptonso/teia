from __future__ import annotations

import pytest
import timm
import torch

from teia.node.net.one_to_one.grid.timm import TimmEncoder

VIT = dict(model_name="vit_tiny_patch16_224", pretrained=False, freeze=False)


def test_vit_reads_another_input_size_and_patch_size():
    enc = TimmEncoder(in_shape=(3, 112, 112), img_size=112, patch_size=8, **VIT)
    assert enc._model.patch_embed.grid_size == (14, 14)
    assert enc(torch.randn(2, 3, 112, 112)).shape == (2, enc._out_features)


def test_depth_keeps_the_first_blocks_and_layer_ids_follow():
    full, short = TimmEncoder(in_shape=(3, 224, 224), **VIT), TimmEncoder(in_shape=(3, 224, 224), depth=3, **VIT)
    assert len(short._model.blocks) == 3
    for (name, a), b in zip(short._model.blocks.named_parameters(), list(full._model.blocks[:3].parameters())):
        assert a.shape == b.shape
    ids = {n: p._layer_id for n, p in short._model.named_parameters()}
    assert ids["patch_embed.proj.weight"] == 0 and ids["blocks.0.attn.qkv.weight"] == 1 and ids["blocks.2.mlp.fc2.bias"] == 3 and ids["norm.weight"] == 4
    with pytest.raises(ValueError, match="depth"):
        TimmEncoder(in_shape=(3, 224, 224), depth=13, **VIT)


def test_frozen_blocks_freeze_the_embeddings_and_leading_blocks():
    enc = TimmEncoder(in_shape=(3, 224, 224), frozen_blocks=2, **VIT)
    model = enc._model
    assert not any(p.requires_grad for p in model.patch_embed.parameters()) and not model.pos_embed.requires_grad
    assert not any(p.requires_grad for b in model.blocks[:2] for p in b.parameters())
    assert all(p.requires_grad for p in model.blocks[2].parameters())


def test_grid_returns_the_pooled_vector_and_the_patch_tokens_in_chunks():
    enc = TimmEncoder(in_shape=(3, 224, 224), grid=True, chunk_size=1, **VIT)
    enc.eval()
    x = torch.randn(3, 224, 224).expand(2, -1, -1, -1).contiguous()
    pooled, tokens = enc(x)
    assert pooled.shape == (2, enc._out_features) and tokens.shape == (2, 196, enc._out_features)
    assert torch.allclose(pooled[0], pooled[1], atol=1e-5)


def test_global_pool_null_keeps_the_model_pool():
    enc = TimmEncoder(in_shape=(3, 224, 224), global_pool=None, model_name="vit_base_patch16_siglip_224", pretrained=False)
    assert enc._model.attn_pool is not None and enc._model.global_pool == "map"


def test_chunks_without_checkpoint_keep_outputs_and_gradients():
    plain, chunked = TimmEncoder(in_shape=(3, 224, 224), **VIT), TimmEncoder(in_shape=(3, 224, 224), chunk_size=1, chunk_checkpoint=False, **VIT)
    chunked._model.load_state_dict(plain._model.state_dict())
    x = torch.randn(2, 3, 224, 224)
    outs = []
    for enc in (plain, chunked):
        enc.eval()
        out = enc(x)
        out.square().mean().backward()
        outs.append((out.detach(), enc._model.blocks[0].attn.qkv.weight.grad.clone()))
    assert torch.allclose(outs[0][0], outs[1][0], atol=1e-5) and torch.allclose(outs[0][1], outs[1][1], atol=1e-5, rtol=1e-4)


def test_vit_options_refuse_a_convolutional_model():
    with pytest.raises(ValueError, match="need a ViT"):
        TimmEncoder(in_shape=(3, 224, 224), model_name="resnet18", pretrained=False, depth=2)
    assert TimmEncoder(in_shape=(3, 112, 112), model_name="resnet18", pretrained=False, img_size=112)(torch.randn(1, 3, 112, 112)).shape == (1, 512)


@pytest.mark.parametrize("name", ["resnet18", "vit_tiny_patch16_224", "vit_small_patch16_dinov3", "eva02_tiny_patch14_224", "vit_base_patch16_siglip_224", "xcit_nano_12_p8_224", "crossvit_9_240", "hiera_tiny_224"])
def test_defaults_are_the_model_timm_ships(name):
    own = timm.create_model(name, pretrained=False, num_classes=0)
    size = own.pretrained_cfg["input_size"]
    enc = TimmEncoder(in_shape=size, model_name=name, pretrained=False)
    enc._model.load_state_dict(own.state_dict())
    x = torch.randn(1, *size)
    assert torch.equal(enc.eval()(x), own.eval()(x))


def test_a_chosen_pool_adds_no_weights_and_a_pool_without_weights_is_refused():
    enc = TimmEncoder(in_shape=(3, 224, 224), global_pool="avg", **VIT)
    assert enc._model.global_pool == "avg" and set(enc._model.state_dict()) == set(timm.create_model("vit_tiny_patch16_224", num_classes=0).state_dict())
    with pytest.raises(AssertionError, match="attention pooling"):
        TimmEncoder(in_shape=(3, 224, 224), global_pool="map", **VIT)


def test_frozen_blocks_freeze_the_class_and_register_tokens():
    model = TimmEncoder(in_shape=(3, 224, 224), model_name="vit_small_patch16_dinov3", pretrained=False, frozen_blocks=1)._model
    assert not model.cls_token.requires_grad and not model.reg_token.requires_grad and model.blocks[1].mlp.fc1.weight.requires_grad


def test_model_args_reach_timm():
    enc = TimmEncoder(in_shape=(3, 224, 224), model_args={"drop_path_rate": 0.5}, **VIT)
    assert enc._model.blocks[-1].drop_path1.drop_prob == pytest.approx(0.5)


def test_a_model_that_cannot_be_resized_names_the_way_out(monkeypatch):
    monkeypatch.delattr(timm.models.beit.Beit, "set_input_size", raising=False)  # newer timm versions resize BEiT
    with pytest.raises(ValueError, match="model_args.img_size"):
        TimmEncoder(in_shape=(3, 112, 112), model_name="beit_base_patch16_224", pretrained=False, img_size=112)
