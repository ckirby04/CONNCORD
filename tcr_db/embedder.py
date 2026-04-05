"""
CDR3 sequence embedding using ESM-2 protein language model.

Uses the lightweight ESM-2 8M parameter variant to produce fixed-size
vector representations of CDR3 amino acid sequences. These embeddings
capture structural and physicochemical similarity — structurally similar
CDR3 sequences often share antigen specificity.
"""

import threading
from typing import List

import torch

MODEL_NAME = "facebook/esm2_t6_8M_UR50D"

_lock = threading.Lock()
_model = None
_tokenizer = None


def _load_model():
    """Load ESM-2 model and tokenizer on first use (thread-safe)."""
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer
    with _lock:
        # Double-check after acquiring lock
        if _model is not None:
            return _model, _tokenizer
        from transformers import AutoModel, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModel.from_pretrained(MODEL_NAME)
        _model.eval()
    return _model, _tokenizer


class CDR3Embedder:
    """Embed CDR3 amino acid sequences into fixed-size vectors using ESM-2."""

    def __init__(self):
        self.model, self.tokenizer = _load_model()

    def embed(self, cdr3_sequence: str) -> List[float]:
        """
        Embed a single CDR3 amino acid sequence.

        Parameters
        ----------
        cdr3_sequence : str
            CDR3 amino acid sequence, e.g. "CASSLAPGATNEKLFF"

        Returns
        -------
        List of floats — embedding vector (dimension 320 for ESM-2 8M).

        Raises
        ------
        ValueError
            If cdr3_sequence is empty or contains only whitespace.
        """
        if not cdr3_sequence or not cdr3_sequence.strip():
            raise ValueError("cdr3_sequence must be a non-empty amino acid string")

        inputs = self.tokenizer(
            cdr3_sequence,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=50,
        )
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Mean pool over sequence positions for fixed-size representation
        embedding = outputs.last_hidden_state.mean(dim=1).squeeze(0).tolist()
        return embedding

    def embed_batch(self, sequences: List[str], batch_size: int = 64) -> List[List[float]]:
        """
        Batch embed multiple CDR3 sequences for efficiency during bulk ingestion.

        Parameters
        ----------
        sequences : list of str
            Each must be a non-empty amino acid string.
        batch_size : int

        Returns
        -------
        List of embedding vectors.

        Raises
        ------
        ValueError
            If any sequence is empty.
        """
        if not sequences:
            return []

        for i, seq in enumerate(sequences):
            if not seq or not seq.strip():
                raise ValueError(f"Empty sequence at index {i}")

        all_embeddings = []
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i : i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=50,
            )
            with torch.no_grad():
                outputs = self.model(**inputs)
            # Mean pool per sequence (dim=1 is sequence length, dim=0 is batch)
            embeddings = outputs.last_hidden_state.mean(dim=1)
            all_embeddings.extend(embeddings.tolist())
        return all_embeddings
