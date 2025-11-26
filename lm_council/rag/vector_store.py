"""
Vector store using ChromaDB for document storage and retrieval.
"""

import os
import uuid
from typing import Any
from pathlib import Path

from lm_council.rag.document_loader import Document
from lm_council.rag.embeddings import LocalEmbeddings


class VectorStore:
    """
    Vector store using ChromaDB for persistent document storage.
    
    Stores document chunks along with their embeddings and metadata,
    enabling efficient similarity search for RAG applications.
    
    Example:
        store = VectorStore(persist_directory="./chroma_db")
        store.add_documents(documents)
        results = store.search("How do I fill out form X?", k=5)
    """

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        collection_name: str = "lm_council_docs",
        embeddings: LocalEmbeddings | None = None,
    ):
        """
        Initialize the vector store.
        
        Args:
            persist_directory: Directory for persistent storage.
                If None, uses in-memory storage.
            collection_name: Name of the ChromaDB collection.
            embeddings: Embeddings model to use. Uses LocalEmbeddings by default.
        """
        self.persist_directory = Path(persist_directory) if persist_directory else None
        self.collection_name = collection_name
        self.embeddings = embeddings or LocalEmbeddings()
        
        self._client = None
        self._collection = None

    @property
    def client(self):
        """Lazy load ChromaDB client."""
        if self._client is None:
            try:
                import chromadb
                from chromadb.config import Settings
            except ImportError:
                raise ImportError(
                    "chromadb is required for vector storage. "
                    "Install it with: pip install chromadb"
                )
            
            if self.persist_directory:
                self.persist_directory.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(self.persist_directory),
                    settings=Settings(anonymized_telemetry=False),
                )
            else:
                self._client = chromadb.Client(
                    settings=Settings(anonymized_telemetry=False),
                )
        
        return self._client

    @property
    def collection(self):
        """Get or create the ChromaDB collection."""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def add_documents(
        self,
        documents: list[Document],
        show_progress: bool = True,
    ) -> list[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects to add.
            show_progress: Whether to show progress during embedding.
            
        Returns:
            List of document IDs.
        """
        if not documents:
            return []
        
        # Extract texts and generate embeddings
        texts = [doc.content for doc in documents]
        embeddings = self.embeddings.embed_documents(
            texts, show_progress=show_progress
        )
        
        # Generate IDs and prepare metadata
        ids = [str(uuid.uuid4()) for _ in documents]
        metadatas = []
        
        for doc in documents:
            meta = {
                "source": doc.source,
                **{k: str(v) for k, v in doc.metadata.items()},
            }
            metadatas.append(meta)
        
        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
        )
        
        print(f"Added {len(documents)} documents to vector store.")
        return ids

    def search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[dict]:
        """
        Search for similar documents.
        
        Args:
            query: The search query.
            k: Number of results to return.
            filter_metadata: Optional metadata filter.
            
        Returns:
            List of dictionaries with 'content', 'metadata', 'score', and 'id'.
        """
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)
        
        # Search in collection
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k,
            where=filter_metadata,
            include=["documents", "metadatas", "distances"],
        )
        
        # Format results
        formatted = []
        
        if results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                formatted.append({
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": 1 - results["distances"][0][i] if results["distances"] else 0,
                    "id": results["ids"][0][i] if results["ids"] else None,
                })
        
        return formatted

    def delete(self, ids: list[str] | None = None, filter_metadata: dict | None = None):
        """
        Delete documents from the vector store.
        
        Args:
            ids: List of document IDs to delete.
            filter_metadata: Delete documents matching this metadata filter.
        """
        if ids:
            self.collection.delete(ids=ids)
            print(f"Deleted {len(ids)} documents.")
        elif filter_metadata:
            self.collection.delete(where=filter_metadata)
            print(f"Deleted documents matching filter: {filter_metadata}")

    def clear(self):
        """Clear all documents from the collection."""
        # Delete and recreate collection
        self.client.delete_collection(self.collection_name)
        self._collection = None
        print("Cleared all documents from vector store.")

    def count(self) -> int:
        """Get the number of documents in the store."""
        return self.collection.count()

    def list_sources(self) -> list[str]:
        """List all unique document sources."""
        # Get all metadata
        results = self.collection.get(include=["metadatas"])
        
        sources = set()
        if results["metadatas"]:
            for meta in results["metadatas"]:
                if "source" in meta:
                    sources.add(meta["source"])
        
        return sorted(sources)

    def get_by_source(self, source: str) -> list[dict]:
        """Get all documents from a specific source."""
        results = self.collection.get(
            where={"source": source},
            include=["documents", "metadatas"],
        )
        
        formatted = []
        if results["documents"]:
            for i in range(len(results["documents"])):
                formatted.append({
                    "content": results["documents"][i],
                    "metadata": results["metadatas"][i] if results["metadatas"] else {},
                    "id": results["ids"][i] if results["ids"] else None,
                })
        
        return formatted

    def __repr__(self) -> str:
        count = self.count() if self._collection else "?"
        return f"VectorStore(collection={self.collection_name}, documents={count})"

