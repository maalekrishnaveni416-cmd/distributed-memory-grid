import pytest
import torch

transformers = pytest.importorskip('transformers')
from transformers import Qwen2Config, Qwen2ForCausalLM

from model_loading.qwen_forward import LocalQwenForward


@pytest.fixture
def tiny_qwen(tmp_path):
    torch.manual_seed(41)
    config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=24,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=32,
                         tie_word_embeddings=True, attention_dropout=0.0,
                         rope_parameters={'rope_type': 'default', 'rope_theta': 1000000.0})
    model = Qwen2ForCausalLM(config).eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    return tmp_path, config.to_dict(), model


@pytest.mark.parametrize('count', [1, 2])
def test_local_workers_match_reference_logits(tiny_qwen, count):
    source, config, model = tiny_qwen
    token_ids = [1, 4, 9, 2]
    with torch.inference_mode():
        expected = model(torch.tensor([token_ids]), use_cache=False).logits[0]
    with LocalQwenForward(source, config, workers=count, timeout=60) as forward:
        actual = forward.logits(token_ids)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
        assert actual[-1].argmax().item() == expected[-1].argmax().item()
        if count == 2:
            next_ids = token_ids + [actual[-1].argmax().item()]
            with torch.inference_mode():
                expected_next = model(torch.tensor([next_ids]), use_cache=False).logits[0]
            actual_next = forward.logits(next_ids)
            torch.testing.assert_close(actual_next, expected_next, rtol=2e-4, atol=2e-5)
            assert actual_next[-1].argmax().item() == expected_next[-1].argmax().item()
        with pytest.raises(ValueError, match='token IDs'):
            forward.logits([config['vocab_size']])


def test_unsupported_attention_is_rejected(tiny_qwen):
    source, config, _ = tiny_qwen
    config['use_sliding_window'] = True
    with pytest.raises(ValueError, match='sliding-window'):
        LocalQwenForward(source, config)
