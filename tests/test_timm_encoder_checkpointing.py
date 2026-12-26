from __future__ import annotations

import copy

import pytest
import torch

from teia.node.net.one_to_one.grid.timm import TimmEncoder

MODEL = dict(model_name="vit_tiny_patch16_224", pretrained=False, freeze=False)


def encoder(**kw) -> TimmEncoder:
    return TimmEncoder(in_shape=(3, 224, 224), **MODEL, **kw)


def test_checkpointing_is_off_by_default():
    assert not any("forward" in vars(block) for block in encoder()._model.blocks)


def runs_per_block(model, x):
    counts = [0] * len(model._model.blocks)
    for i, block in enumerate(model._model.blocks):
        block.norm1.register_forward_pre_hook(lambda m, a, i=i: counts.__setitem__(i, counts[i] + 1))
    model.train()(x).square().mean().backward()
    return counts


@pytest.mark.parametrize("every", [1, 2, 5])
def test_checkpointing_recomputes_every_kth_block_in_backward(every):
    counts = runs_per_block(encoder(grad_checkpointing=every), torch.randn(1, 3, 224, 224))
    assert counts == [2 if i % every == 0 else 1 for i in range(len(counts))]


def test_checkpointing_keeps_names_and_survives_a_deepcopy():
    plain, checkpointed = encoder(), encoder(grad_checkpointing=2)
    assert list(plain.state_dict()) == list(checkpointed.state_dict())
    clone = copy.deepcopy(checkpointed)
    assert runs_per_block(clone, torch.randn(1, 3, 224, 224))[0] == 2


@pytest.mark.parametrize("every", [1, 3])
def test_checkpointing_changes_neither_outputs_nor_gradients(every):
    plain, checkpointed = encoder(), encoder(grad_checkpointing=every)
    checkpointed._model.load_state_dict(plain._model.state_dict())
    x = torch.randn(2, 3, 224, 224)
    grads = []
    for model in (plain, checkpointed):
        model.train()
        model._model.zero_grad()
        for module in model._model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        out = model(x)
        out.square().mean().backward()
        grads.append((out.detach(), [p.grad.clone() for p in model._model.parameters() if p.grad is not None]))
    assert torch.allclose(grads[0][0], grads[1][0], atol=1e-5)
    assert len(grads[0][1]) == len(grads[1][1])
    for a, b in zip(grads[0][1], grads[1][1]):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


def test_checkpointing_rejects_invalid_use():
    with pytest.raises(ValueError, match="0 or more"):
        encoder(grad_checkpointing=-1)
    with pytest.raises(ValueError, match="needs a model with blocks"):
        TimmEncoder(in_shape=(3, 64, 64), model_name="resnet18", pretrained=False, out_indices=(1,), grad_checkpointing=2)


def test_chunked_encoding_changes_neither_outputs_nor_gradients():
    plain, chunked = encoder(), encoder(chunk_size=3)
    chunked._model.load_state_dict(plain._model.state_dict())
    x = torch.randn(7, 3, 224, 224)
    results = []
    for model in (plain, chunked):
        model.train()
        model._model.zero_grad()
        for module in model._model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        out = model(x)
        out.square().mean().backward()
        results.append((out.detach(), [p.grad.clone() for p in model._model.parameters() if p.grad is not None]))
    assert results[1][0].shape == (7, 192)
    assert torch.allclose(results[0][0], results[1][0], atol=1e-5)
    assert len(results[0][1]) == len(results[1][1])
    for a, b in zip(results[0][1], results[1][1]):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


def test_chunked_encoding_in_eval_is_the_plain_forward():
    plain, chunked = encoder(), encoder(chunk_size=2)
    chunked._model.load_state_dict(plain._model.state_dict())
    x = torch.randn(5, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(plain.eval()(x), chunked.eval()(x), atol=1e-5)


@pytest.mark.parametrize("mode", ["eval", "frozen"])
def test_chunking_bounds_the_batch_the_model_sees_outside_training(mode):
    model = TimmEncoder(in_shape=(3, 224, 224), **{**MODEL, "freeze": mode == "frozen"}, chunk_size=2)
    sizes = []
    plain_encode = model._encode
    model._encode = lambda chunk: sizes.append(len(chunk)) or plain_encode(chunk)
    with torch.no_grad():
        out = model.eval()(torch.randn(5, 3, 224, 224))
    assert sizes == [2, 2, 1] and out.shape == (5, 192)


@pytest.mark.parametrize("kw", [dict(chunk_size=0), dict(chunk_size=4, out_indices=(1,))])
def test_chunk_size_rejects_invalid_use(kw):
    with pytest.raises(ValueError):
        encoder(**kw)
