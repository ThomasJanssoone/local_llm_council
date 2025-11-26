"""
Local embeddings using sentence-transformers.

Provides embedding generation for documents without requiring external APIs.
"""

import numpy as np
from typing import Sequence


class LocalEmbeddings:
    """
    Generate embeddings using sentence-transformers models locally.
    
    Uses the 'all-MiniLM-L6-v2' model by default, which provides a good
    balance between quality and speed for general-purpose embeddings.
    
    Example:
        embeddings = LocalEmbeddings()
        vectors = embeddings.embed_documents(["Hello world", "Goodbye world"])
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        normalize: bool = True,
    ):
        """
        Initialize the embeddings model.
        
        Args:
            model_name: Name of the sentence-transformers model to use.
                Common options:
                - "all-MiniLM-L6-v2" (fast, good quality, 384 dimensions)
                - "all-mpnet-base-v2" (better quality, 768 dimensions)
                - "paraphrase-multilingual-MiniLM-L12-v2" (multilingual)
            device: Device to use ('cpu', 'cuda', 'mps'). Auto-detected if None.
            normalize: Whether to normalize embeddings to unit length.
        """
        self.model_name = model_name
        self.normalize = normalize
        self._model = None
        self._device = device

    @property
    def model(self):
        """Lazy load the model on first use."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for local embeddings. "
                    "Install it with: pip install sentence-transformers"
                )
            
            self._model = SentenceTransformer(
                self.model_name,
                device=self._device,
            )
        return self._model

    @property
    def dimension(self) -> int:
        """Get the dimension of the embeddings."""
        return self.model.get_sentence_embedding_dimension()

    def embed_documents(
        self, 
        texts: Sequence[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Generate embeddings for a list of documents.
        
        Args:
            texts: List of text strings to embed.
            batch_size: Batch size for embedding generation.
            show_progress: Whether to show a progress bar.
            
        Returns:
            NumPy array of shape (len(texts), embedding_dimension).
        """
        if not texts:
            return np.array([])
        
        embeddings = self.model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        
        return embeddings

    def embed_query(self, text: str) -> np.ndarray:
        """
        Generate an embedding for a single query.
        
        Args:
            text: The query text to embed.
            
        Returns:
            NumPy array of shape (embedding_dimension,).
        """
        embedding = self.model.encode(
            text,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        return embedding

    def similarity(self, query: str, documents: Sequence[str]) -> np.ndarray:
        """
        Compute similarity scores between a query and documents.
        
        Args:
            query: The query text.
            documents: List of document texts.
            
        Returns:
            NumPy array of similarity scores.
        """
        query_embedding = self.embed_query(query)
        doc_embeddings = self.embed_documents(documents)
        
        # Cosine similarity (embeddings are normalized)
        similarities = np.dot(doc_embeddings, query_embedding)
        
        return similarities

    def __repr__(self) -> str:
        return f"LocalEmbeddings(model={self.model_name}, dim={self.dimension})"

