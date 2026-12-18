from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from vir.adapters import ADAPTERS
from vir.adapters.datasus import DatasusAdapter
from vir.terminologies.encoding import encode_descriptions, load_tokenizer

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def _save_tokenizer(directory: Path, vocabulary: list[str], strip_accents: bool) -> Path:
    vocabulary_file = directory / "vocab.txt"
    vocabulary_file.write_text("\n".join(SPECIAL_TOKENS + vocabulary) + "\n")
    tokenizer = BertTokenizerFast(
        vocab=str(vocabulary_file), do_lower_case=True, strip_accents=strip_accents
    )
    tokenizer.save_pretrained(directory)
    return directory


def test_accented_words_are_not_mapped_to_unknown_when_vocabulary_lacks_accents(tmp_path):
    model_path = _save_tokenizer(tmp_path, ["febre", "combustao", "acao"], strip_accents=False)

    tokenizer = load_tokenizer(model_path, accent_probe_words=("combustão",))

    assert tokenizer.tokenize("febre combustão ação") == ["febre", "combustao", "acao"]


def test_tokenizer_is_loaded_as_published_without_probe_words(tmp_path):
    model_path = _save_tokenizer(tmp_path, ["febre", "combustao", "acao"], strip_accents=False)

    tokenizer = load_tokenizer(model_path, accent_probe_words=())

    assert tokenizer.tokenize("febre combustão") == ["febre", "[UNK]"]


def test_datasus_probe_words_keep_portuguese_accented_words(tmp_path):
    model_path = _save_tokenizer(tmp_path, ["febre", "saude", "cronica"], strip_accents=False)

    tokenizer = load_tokenizer(model_path, accent_probe_words=DatasusAdapter.accent_probe_words)

    assert tokenizer.tokenize("saúde crônica") == ["saude", "cronica"]


@pytest.mark.parametrize("adapter", ADAPTERS.values(), ids=ADAPTERS.keys())
def test_every_adapter_declares_how_its_descriptions_are_encoded(adapter):
    declared = (adapter.description_pooling in ("cls", "mean"), adapter.description_max_tokens > 0)

    assert declared == (True, True)


def test_accents_are_kept_when_vocabulary_has_them(tmp_path):
    model_path = _save_tokenizer(
        tmp_path, ["febre", "combustão", "ação", "combustao", "acao"], strip_accents=False
    )

    tokenizer = load_tokenizer(model_path, accent_probe_words=("combustão", "ação"))

    assert tokenizer.tokenize("febre combustão ação") == ["febre", "combustão", "ação"]


@pytest.fixture
def tiny_encoder(tmp_path):
    model_path = _save_tokenizer(
        tmp_path, ["febre", "tosse", "dor", "de", "cabeca"], strip_accents=True
    )
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=10,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
    )
    return load_tokenizer(model_path, accent_probe_words=()), BertModel(config).eval()


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_embeddings_are_unit_length(tiny_encoder, pooling):
    tokenizer, model = tiny_encoder

    vectors = encode_descriptions(
        ["febre", "dor de cabeça"],
        tokenizer=tokenizer,
        model=model,
        pooling=pooling,
        max_tokens=25,
        device="cpu",
    )

    assert vectors.shape == (2, 8)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_mean_pooling_ignores_padding(tiny_encoder):
    tokenizer, model = tiny_encoder
    tokens = tokenizer(["tosse"], return_tensors="pt")
    with torch.inference_mode():
        hidden = model(**tokens).last_hidden_state[0].numpy()
    expected = hidden.mean(axis=0) / np.linalg.norm(hidden.mean(axis=0))

    vectors = encode_descriptions(
        ["tosse"], tokenizer=tokenizer, model=model, pooling="mean", max_tokens=25, device="cpu"
    )

    assert np.allclose(vectors[0], expected, atol=1e-5)


def test_cls_pooling_uses_first_token(tiny_encoder):
    tokenizer, model = tiny_encoder
    tokens = tokenizer(["tosse"], padding="max_length", max_length=25, return_tensors="pt")
    with torch.inference_mode():
        first = model(**tokens).last_hidden_state[0, 0].numpy()

    vectors = encode_descriptions(
        ["tosse"], tokenizer=tokenizer, model=model, pooling="cls", max_tokens=25, device="cpu"
    )

    assert np.allclose(vectors[0], first / np.linalg.norm(first), atol=1e-5)


def test_descriptions_are_truncated_at_max_tokens(tiny_encoder):
    tokenizer, model = tiny_encoder
    # Three tokens hold [CLS], the first word and [SEP].
    vectors = encode_descriptions(
        ["febre tosse", "febre dor"],
        tokenizer=tokenizer,
        model=model,
        pooling="mean",
        max_tokens=3,
        device="cpu",
    )

    assert np.allclose(vectors[0], vectors[1], atol=1e-6)
