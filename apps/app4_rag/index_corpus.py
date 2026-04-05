"""
Embedding and FAISS indexing for the RAG literature corpus.
Supports PubMedBERT embeddings with TF-IDF fallback.
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from tests.fixtures.mock_literature import LiteratureChunk


class CorpusIndex:
    """
    Vector index over literature chunks.
    Supports FAISS (with sentence-transformers) or TF-IDF fallback.
    """

    def __init__(self):
        self.chunks: List[LiteratureChunk] = []
        self._index = None
        self._embedder = None
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None
        self._use_tfidf = False

    def build(
        self,
        chunks: List[LiteratureChunk],
        model_name: str = "pritamdeka/PubMedBERT-mnli-snli-scinli-scitail-mednli-stsb",
        use_tfidf_fallback: bool = True,
    ) -> None:
        """
        Build the index from a list of literature chunks.

        Tries FAISS + sentence-transformers first. Falls back to TF-IDF
        if dependencies are unavailable.
        """
        self.chunks = chunks
        texts = [c.text for c in chunks]

        try:
            self._build_faiss(texts, model_name)
        except (ImportError, Exception) as e:
            if use_tfidf_fallback:
                print(f"FAISS/sentence-transformers unavailable ({e}), using TF-IDF fallback.")
                self._build_tfidf(texts)
            else:
                raise

    def _build_faiss(self, texts: List[str], model_name: str) -> None:
        """Build FAISS index with sentence-transformer embeddings."""
        import faiss
        from sentence_transformers import SentenceTransformer

        self._embedder = SentenceTransformer(model_name)
        embeddings = self._embedder.encode(texts, batch_size=64, show_progress_bar=False)
        embeddings = embeddings.astype(np.float32)
        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dimension)
        self._index.add(embeddings)
        self._use_tfidf = False

    def _build_tfidf(self, texts: List[str]) -> None:
        """Build TF-IDF index as fallback."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._tfidf_vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
        self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(texts)
        self._use_tfidf = True

    def search(self, query: str, top_k: int = 8) -> List[Tuple[LiteratureChunk, float]]:
        """
        Search the index for the most relevant chunks.

        Returns list of (chunk, score) tuples, sorted by relevance.
        """
        if self._use_tfidf:
            return self._search_tfidf(query, top_k)
        else:
            return self._search_faiss(query, top_k)

    def _search_faiss(self, query: str, top_k: int) -> List[Tuple[LiteratureChunk, float]]:
        import faiss

        query_vec = self._embedder.encode([query]).astype(np.float32)
        faiss.normalize_L2(query_vec)

        top_k = min(top_k, len(self.chunks))
        distances, indices = self._index.search(query_vec, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(dist)))
        return results

    def _search_tfidf(self, query: str, top_k: int) -> List[Tuple[LiteratureChunk, float]]:
        from sklearn.metrics.pairwise import cosine_similarity

        query_vec = self._tfidf_vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self._tfidf_matrix).flatten()

        top_k = min(top_k, len(self.chunks))
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append((self.chunks[idx], float(similarities[idx])))
        return results

    def save(self, index_dir: Path) -> None:
        """Save index and metadata to disk."""
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        # Save chunk metadata
        meta_path = index_dir / "corpus_metadata.json"
        meta_path.write_text(
            json.dumps([asdict(c) for c in self.chunks], indent=2),
            encoding="utf-8",
        )

        if not self._use_tfidf and self._index is not None:
            import faiss
            faiss.write_index(self._index, str(index_dir / "index.faiss"))

        # Save index type flag
        (index_dir / "index_type.txt").write_text(
            "tfidf" if self._use_tfidf else "faiss",
            encoding="utf-8",
        )

    def load(self, index_dir: Path, model_name: str = "pritamdeka/PubMedBERT-mnli-snli-scinli-scitail-mednli-stsb") -> None:
        """Load index and metadata from disk."""
        index_dir = Path(index_dir)

        # Load chunks
        meta_path = index_dir / "corpus_metadata.json"
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        self.chunks = [LiteratureChunk(**d) for d in data]

        # Check index type
        index_type = (index_dir / "index_type.txt").read_text(encoding="utf-8").strip()

        if index_type == "faiss":
            import faiss
            from sentence_transformers import SentenceTransformer

            self._index = faiss.read_index(str(index_dir / "index.faiss"))
            self._embedder = SentenceTransformer(model_name)
            self._use_tfidf = False
        else:
            # Rebuild TF-IDF from chunks
            texts = [c.text for c in self.chunks]
            self._build_tfidf(texts)
