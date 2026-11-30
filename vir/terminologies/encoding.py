"""Encode terminology descriptions into unit-length vectors.

Descriptions are Portuguese. An uncased English vocabulary such as SapBERT's has
no accented characters, so a tokenizer that does not strip accents maps every
accented word to ``[UNK]`` ("combustão" -> ``[UNK]``). Whether accents are
stripped depends on how the tokenizer is loaded (hub id or local snapshot, library
version), so ``load_tokenizer`` checks the behaviour and forces stripping when the
vocabulary cannot represent accented words.
"""

import unicodedata
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

Pooling = Literal["cls", "mean"]

MAX_TOKENS = 25
BATCH_SIZE = 128
ACCENT_PROBE = ("ação", "combustão", "índice", "saúde", "pé", "crônica", "febre")


def _strip_accents(word: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFD", word) if unicodedata.category(char) != "Mn"
    )


def _maps_accents_to_unknown(tokenizer: PreTrainedTokenizerBase) -> bool:
    """True when an accented word becomes unknown although its unaccented form does not."""
    return any(
        tokenizer.unk_token in tokenizer.tokenize(word)
        and tokenizer.unk_token not in tokenizer.tokenize(_strip_accents(word))
        for word in ACCENT_PROBE
    )


def load_tokenizer(model_path: str | Path) -> PreTrainedTokenizerBase:
    """Load a tokenizer that never turns accented Portuguese words into ``[UNK]``."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if not _maps_accents_to_unknown(tokenizer):
        return tokenizer
    stripping_tokenizer = AutoTokenizer.from_pretrained(model_path, strip_accents=True)
    if _maps_accents_to_unknown(stripping_tokenizer):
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
    device: str,
) -> np.ndarray:
    """Return one L2-normalised vector per description.

    ``cls`` takes the first token (SapBERT was trained this way); ``mean`` averages
    the non-padding tokens (the usual choice for masked-language models).
    """
    batches = []
    for start in range(0, len(descriptions), BATCH_SIZE):
        tokens = tokenizer(
            descriptions[start : start + BATCH_SIZE],
            padding="max_length",
            max_length=MAX_TOKENS,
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
