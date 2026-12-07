import torch

from servellm.model.llama import LlamaModel


def build_tiny(tiny_config, tiny_hf) -> LlamaModel:
    model = LlamaModel(tiny_config).eval()
    state = {k: v for k, v in tiny_hf.state_dict().items() if k != "lm_head.weight"}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert missing == ["lm_head.weight"] and not unexpected
    return model


def test_logits_shape_and_finite(tiny_config, tiny_hf):
    model = build_tiny(tiny_config, tiny_hf)
    ids = torch.randint(
        0, tiny_config.vocab_size, (10,), generator=torch.Generator().manual_seed(1)
    )

    with torch.no_grad():
        logits = model(ids, torch.arange(10))

    assert logits.shape == (1, tiny_config.vocab_size)
    assert torch.isfinite(logits).all()


def test_embeddings_are_tied(tiny_config):
    model = LlamaModel(tiny_config)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()


def test_qwen_biases(tiny_config):
    attn = LlamaModel(tiny_config).model.layers[0].self_attn
    assert attn.q_proj.bias is not None
    assert attn.k_proj.bias is not None
    assert attn.v_proj.bias is not None
    assert attn.o_proj.bias is None


def test_logits_match_hugging_face_qwen2(tiny_config, tiny_hf):
    model = build_tiny(tiny_config, tiny_hf)
    ids = torch.randint(
        0, tiny_config.vocab_size, (37,), generator=torch.Generator().manual_seed(2)
    )

    with torch.no_grad():
        ours = model(ids, torch.arange(37))[0]
        reference = tiny_hf(ids[None]).logits[0, -1]

    assert (ours - reference).abs().max().item() <= 1e-4


def test_last_position_ignores_nothing_before_it(tiny_config, tiny_hf):
    # Causal mask: the logits for a prefix equal the reference run on that prefix alone.
    model = build_tiny(tiny_config, tiny_hf)
    ids = torch.randint(
        0, tiny_config.vocab_size, (20,), generator=torch.Generator().manual_seed(3)
    )

    with torch.no_grad():
        prefix = model(ids[:12], torch.arange(12))[0]
        full = tiny_hf(ids[None]).logits[0, 11]

    assert (prefix - full).abs().max().item() <= 1e-4
