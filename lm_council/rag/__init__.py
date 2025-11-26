"""
RAG (Retrieval-Augmented Generation) module for the Language Model Council.

This module provides document loading, embedding, storage, and retrieval
capabilities for enhancing council responses with relevant context.
"""

from .document_loader import DocumentLoader
from .embeddings import LocalEmbeddings
from .vector_store import VectorStore
from .retriever import DocumentRetriever, DocumentStore

__all__ = [
    "DocumentLoader",
    "LocalEmbeddings",
    "VectorStore",
    "DocumentRetriever",
    "DocumentStore",
]

