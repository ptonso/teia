from __future__ import annotations

import pytest
import torch

from teia.core.deps import MissingDependencyError
from teia.node.net.one_to_one.agnostic import hf
from teia.node.net.one_to_one.agnostic.hf import HFEncoder

SMALL = dict(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32)


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    tr = pytest.importorskip("transformers")
    root = tmp_path_factory.mktemp("hf")
    vit = tr.ViTConfig(image_size=32, patch_size=8, **SMALL)
    wave = tr.Wav2Vec2Config(conv_dim=(8, 8), conv_stride=(5, 4), conv_kernel=(10, 8), num_feat_extract_layers=2, num_conv_pos_embedding_groups=2, num_conv_pos_embeddings=4, mask_time_prob=0.0, **SMALL)
    conv = tr.ResNetConfig(embedding_size=8, hidden_sizes=[8, 16], depths=[1, 1], layer_type="basic")
    clip = tr.CLIPConfig(text_config=dict(vocab_size=50, **SMALL), vision_config=dict(image_size=32, patch_size=8, **SMALL))
    whisper = tr.WhisperConfig(d_model=16, encoder_layers=2, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32, max_source_positions=50, vocab_size=60, pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1)
    models = {"clip": tr.CLIPModel(clip), "whisper": tr.WhisperModel(whisper), "vit": tr.ViTModel(vit), "vit_no_pooler": tr.ViTModel(vit, add_pooling_layer=False), "wave": tr.Wav2Vec2Model(wave), "conv": tr.ResNetModel(conv)}
    for name, model in models.items():
        model.eval().save_pretrained(root / name)
    return {name: (str(root / name), model) for name, model in models.items()}


def encoder(checkpoints, name, **kw):
    return HFEncoder(in_shape=None, model_name=checkpoints[name][0], **kw).eval()


def test_pooled_and_token_modes_read_the_model_output(checkpoints):
    x, model = torch.randn(2, 3, 32, 32), checkpoints["vit"][1]
    out = model(x, output_hidden_states=True)
    h = out.last_hidden_state
    for kw, want in [
        (dict(), h.mean(1)),
        (dict(prefix_tokens=1), h[:, 1:].mean(1)),
        (dict(pool="cls"), h[:, 0]),
        (dict(pool="pooler"), out.pooler_output),
        (dict(tokens=True, prefix_tokens=1), h[:, 1:]),
        (dict(tokens=True, layer=1), out.hidden_states[1]),
    ]:
        assert torch.allclose(encoder(checkpoints, "vit", **kw)(x), want, atol=1e-5), kw


def test_waveforms_and_convolutional_maps(checkpoints):
    wave = torch.randn(2, 800)
    assert torch.allclose(encoder(checkpoints, "wave")(wave), checkpoints["wave"][1](wave).last_hidden_state.mean(1), atol=1e-5)
    assert torch.equal(encoder(checkpoints, "wave")(wave[:, None]), encoder(checkpoints, "wave")(wave))
    img = torch.randn(2, 3, 32, 32)
    assert torch.allclose(encoder(checkpoints, "conv")(img), checkpoints["conv"][1](img).last_hidden_state.mean((2, 3)), atol=1e-5)


def test_a_pooler_the_checkpoint_lacks_is_refused_only_when_used(checkpoints):
    encoder(checkpoints, "vit_no_pooler")
    with pytest.raises(ValueError, match="no weights for.*pooler"):
        encoder(checkpoints, "vit_no_pooler", pool="pooler")


def test_freeze_keeps_eval_mode_and_model_args_reach_the_config(checkpoints):
    enc = encoder(checkpoints, "vit", freeze=True, model_args={"hidden_dropout_prob": 0.3}).train()
    assert not enc._model.training and not any(p.requires_grad for p in enc.parameters())
    assert enc._model.config.hidden_dropout_prob == 0.3


def test_random_start_keeps_the_architecture_and_trains(checkpoints):
    enc = encoder(checkpoints, "vit", pretrained=False, grad_checkpointing=2).train()
    enc(torch.randn(2, 3, 32, 32)).square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.parameters())


@pytest.mark.parametrize("kw,match", [(dict(pool="max"), "pool"), (dict(pool="pooler", layer=1), "layer")])
def test_invalid_options_fail_at_build(checkpoints, kw, match):
    with pytest.raises(ValueError, match=match):
        encoder(checkpoints, "vit", **kw)


def test_a_missing_transformers_prints_its_install_command(monkeypatch):
    monkeypatch.setattr("teia.core.deps.has_module", lambda root: False)
    with pytest.raises(MissingDependencyError, match="pip install transformers"):
        hf.HFEncoder(in_shape=(3, 32, 32))


@pytest.mark.parametrize("name,submodule,shape", [("clip", "vision_model", (3, 32, 32)), ("whisper", "encoder", (80, 100))])
def test_a_model_of_several_parts_runs_the_named_one(checkpoints, name, submodule, shape):
    with pytest.raises(ValueError, match=f"submodule.*{submodule}"):
        encoder(checkpoints, name)
    x, part = torch.randn(2, *shape), checkpoints[name][1].get_submodule(submodule)
    enc = encoder(checkpoints, name, submodule=submodule)
    assert torch.allclose(enc(x), part(x).last_hidden_state.mean(1), atol=1e-5)
    assert sum(p.numel() for p in enc.parameters()) == sum(p.numel() for p in part.parameters())


def test_layer_ids_and_frozen_blocks(checkpoints):
    params = dict(encoder(checkpoints, "vit", frozen_blocks=1)._model.named_parameters())
    ids = {n: p._layer_id for n, p in params.items()}
    assert ids["embeddings.cls_token"] == 0 and ids["layernorm.weight"] == 3 and set(ids.values()) == {0, 1, 2, 3}
    assert all(p.requires_grad == (ids[n] > 1) for n, p in params.items())
    with pytest.raises(ValueError, match="frozen_blocks"):
        encoder(checkpoints, "conv", frozen_blocks=1)


def test_fewer_layers_keep_the_first_ones(checkpoints):
    x = torch.randn(2, 3, 32, 32)
    full, short = encoder(checkpoints, "vit", tokens=True, layer=1), encoder(checkpoints, "vit", tokens=True, layer=1, model_args={"num_hidden_layers": 1})
    assert max(p._layer_id for p in short.parameters()) == 2 and torch.allclose(short(x), full(x), atol=1e-5)


def test_a_model_without_pooler_says_so(checkpoints):
    with pytest.raises(ValueError, match="has no pooler"):
        encoder(checkpoints, "wave", pool="pooler")(torch.randn(2, 800))


def test_a_mask_weight_the_checkpoint_lacks_starts_at_zero(checkpoints):
    enc = encoder(checkpoints, "wave", model_args={"mask_time_prob": 0.5, "mask_time_length": 2}).train()
    assert enc._model.masked_spec_embed.abs().sum() == 0
    assert torch.isfinite(enc(torch.randn(2, 800))).all()


@pytest.mark.parametrize("name,shape,submodule", [("vit", (3, 32, 32), None), ("wave", (800,), None), ("whisper", (80, 100), "encoder")])
@pytest.mark.parametrize("every", [1, 2])
def test_checkpointing_recomputes_every_kth_block_and_changes_no_gradient(checkpoints, name, shape, submodule, every):
    x, results = torch.randn(2, *shape), []
    for k in (0, every):
        off = {"dropout": 0.0, "layerdrop": 0.0, "encoder_layerdrop": 0.0, "hidden_dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0, "hidden_dropout_prob": 0.0}
        enc = encoder(checkpoints, name, submodule=submodule, grad_checkpointing=k, model_args={a: v for a, v in off.items() if hasattr(checkpoints[name][1].config, a)}).train()
        runs = [0] * len(enc._blocks())
        for i, block in enumerate(enc._blocks()):
            norm = next(m for m in block.modules() if isinstance(m, torch.nn.LayerNorm))
            norm.register_forward_pre_hook(lambda m, a, i=i: runs.__setitem__(i, runs[i] + 1))
        out = enc(x)
        out.square().mean().backward()
        results.append((runs, out.detach(), {n: p.grad for n, p in enc.named_parameters() if p.grad is not None}))
    (plain, out, grads), (runs, out_k, grads_k) = results
    assert plain == [1, 1] and runs == [2 if i % every == 0 else 1 for i in range(2)]
    assert torch.allclose(out, out_k, atol=1e-5) and grads.keys() == grads_k.keys()
    assert all(torch.allclose(grads[n], grads_k[n], atol=1e-5) for n in grads)


def test_checkpointing_rejects_invalid_use(checkpoints):
    with pytest.raises(ValueError, match="0 or more"):
        encoder(checkpoints, "vit", grad_checkpointing=-1)
    with pytest.raises(ValueError, match="uniform blocks"):
        encoder(checkpoints, "conv", grad_checkpointing=2)


def test_blocks_are_found_beside_a_stem_of_as_many_layers(checkpoints):
    enc = encoder(checkpoints, "wave", frozen_blocks=1)
    assert len(enc._model.feature_extractor.conv_layers) == len(enc._blocks()) and enc._blocks() is enc._model.encoder.layers
    assert not any(p.requires_grad for p in enc._model.feature_extractor.parameters()) and all(p.requires_grad for p in enc._blocks()[1].parameters())
