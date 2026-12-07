"""Encode terminology descriptions into unit-length vectors.

The language and the model belong to the adapter, which declares the pooling, the
token limit and a few accented words of its language (``accent_probe_words``).

A vocabulary without accented characters, such as an uncased English one, maps every
accented word to the unknown token unless the tokenizer strips accents
("combustão" -> ``[UNK]``). Whether accents are stripped depends on how the tokenizer
is loaded (hub id or local snapshot, library version), so ``load_tokenizer`` checks the
behaviour on the adapter's probe words and forces stripping when the vocabulary cannot
represent them.
"""

import unicodedata
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from vir.adapters.base import Pooling

BATCH_SIZE = 128


def _strip_accents(word: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFD", word) if unicodedata.category(char) != "Mn"
    )


def _maps_accents_to_unknown(
    tokenizer: PreTrainedTokenizerBase, accent_probe_words: tuple[str, ...]
) -> bool:
    """True when an accented word becomes unknown although its unaccented form does not."""
    return any(
        tokenizer.unk_token in tokenizer.tokenize(word)
        and tokenizer.unk_token not in tokenizer.tokenize(_strip_accents(word))
        for word in accent_probe_words
    )


def load_tokenizer(
    model_path: str | Path, *, accent_probe_words: tuple[str, ...]
) -> PreTrainedTokenizerBase:
    """Load a tokenizer that does not turn ``accent_probe_words`` into the unknown token.

    Without probe words the tokenizer is returned as published.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if not _maps_accents_to_unknown(tokenizer, accent_probe_words):
        return tokenizer
    stripping_tokenizer = AutoTokenizer.from_pretrained(model_path, strip_accents=True)
    if _maps_accents_to_unknown(stripping_tokenizer, accent_probe_words):
        raise ValueError(
            f"Tokenizer for {model_path} maps accented words to unknown even with accent stripping."
        )
    return stripping_tokenizer


@torch.inference_mode()
def encode_descriptions(
    descriptions: list[str],
    *,
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    pooling: Pooling,
    max_tokens: int,
    device: str,
) -> np.ndarray:
    """Return one L2-normalised vector per description, truncated at ``max_tokens``.

    ``cls`` takes the first token (SapBERT was trained this way); ``mean`` averages
    the non-padding tokens (the usual choice for masked-language models).
    """
    batches = []
    for start in range(0, len(descriptions), BATCH_SIZE):
        tokens = tokenizer(
            descriptions[start : start + BATCH_SIZE],
            padding="max_length",
            max_length=max_tokens,
            truncation=True,
            return_tensors="pt",
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}
        hidden = model(**tokens).last_hidden_state
        if pooling == "cls":
            pooled = hidden[:, 0, :]
        else:
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        batches.append(pooled.float().cpu().numpy())
    vectors = (
        np.concatenate(batches)
        if batches
        else np.empty((0, model.config.hidden_size), dtype=np.float32)
    )
    return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)
