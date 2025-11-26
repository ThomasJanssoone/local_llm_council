"""
Document retriever that combines loading, chunking, embedding, and search.

Provides a high-level interface for RAG (Retrieval-Augmented Generation).
"""

import os
from pathlib import Path
from typing import TYPE_CHECKING

from lm_council.rag.document_loader import DocumentLoader, TextChunker, Document
from lm_council.rag.embeddings import LocalEmbeddings
from lm_council.rag.vector_store import VectorStore

if TYPE_CHECKING:
    from lm_council.local_council import LocalLanguageModelCouncil


class DocumentRetriever:
    """
    High-level retriever that searches a vector store and formats context.
    
    Example:
        retriever = DocumentRetriever(vector_store)
        context = retriever.get_context("How do I fill out form 1040?", k=5)
    """

    def __init__(
        self,
        vector_store: VectorStore,
        max_context_length: int = 4000,
        include_metadata: bool = True,
    ):
        """
        Initialize the retriever.
        
        Args:
            vector_store: The vector store to search.
            max_context_length: Maximum length of context to return.
            include_metadata: Whether to include source info in context.
        """
        self.vector_store = vector_store
        self.max_context_length = max_context_length
        self.include_metadata = include_metadata

    def search(self, query: str, k: int = 5) -> list[dict]:
        """
        Search for relevant documents.
        
        Args:
            query: The search query.
            k: Number of results to return.
            
        Returns:
            List of search results with content, metadata, and score.
        """
        return self.vector_store.search(query, k=k)

    def get_context(self, query: str, k: int = 5) -> str:
        """
        Get formatted context for a query.
        
        Args:
            query: The search query.
            k: Number of results to include.
            
        Returns:
            Formatted context string to inject into prompts.
        """
        results = self.search(query, k=k)
        
        if not results:
            return ""
        
        context_parts = []
        current_length = 0
        
        for i, result in enumerate(results):
            content = result["content"]
            
            # Check if we'd exceed the max length
            if current_length + len(content) > self.max_context_length:
                # Truncate if needed
                remaining = self.max_context_length - current_length
                if remaining > 100:  # Only add if meaningful amount left
                    content = content[:remaining] + "..."
                else:
                    break
            
            if self.include_metadata:
                source = result.get("metadata", {}).get("source", "Unknown")
                source_name = Path(source).name if source != "Unknown" else source
                context_parts.append(f"[Source: {source_name}]\n{content}")
            else:
                context_parts.append(content)
            
            current_length += len(content)
        
        return "\n\n---\n\n".join(context_parts)

    def get_context_with_scores(self, query: str, k: int = 5) -> tuple[str, list[dict]]:
        """
        Get context along with the search results (including scores).
        
        Returns:
            Tuple of (context_string, search_results).
        """
        results = self.search(query, k=k)
        context = self.get_context(query, k=k)
        return context, results


class DocumentStore:
    """
    Complete document store for RAG with loading, chunking, and retrieval.
    
    This is the main class to use for RAG functionality. It handles:
    - Loading documents from files/directories
    - Chunking documents for embedding
    - Storing chunks in a vector store
    - Retrieving relevant context for queries
    
    Example:
        # Create document store
        store = DocumentStore(persist_directory="./rag_data")
        
        # Add documents
        store.add_documents("./admin_forms/")
        store.add_file("./reference.pdf")
        
        # Search
        context = store.get_context("How to file taxes?")
        
        # Use with council
        council = LocalLanguageModelCouncil(...)
        store.bind_to_council(council)
        response = await council.chat("How to file taxes?")
    """

    def __init__(
        self,
        persist_directory: str | Path | None = "./lm_council_rag_data",
        collection_name: str = "documents",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        """
        Initialize the document store.
        
        Args:
            persist_directory: Directory for persistent storage.
            collection_name: Name of the document collection.
            embedding_model: Sentence-transformers model for embeddings.
            chunk_size: Maximum chunk size in characters.
            chunk_overlap: Overlap between chunks.
        """
        self.persist_directory = Path(persist_directory) if persist_directory else None
        
        # Initialize components
        self.loader = DocumentLoader()
        self.chunker = TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.embeddings = LocalEmbeddings(model_name=embedding_model)
        self.vector_store = VectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embeddings=self.embeddings,
        )
        self.retriever = DocumentRetriever(self.vector_store)
        
        # Track bound councils
        self._bound_councils: list["LocalLanguageModelCouncil"] = []

    def add_file(self, file_path: str | Path, chunk: bool = True) -> int:
        """
        Add a single file to the document store.
        
        Args:
            file_path: Path to the file.
            chunk: Whether to split the document into chunks.
            
        Returns:
            Number of chunks/documents added.
        """
        doc = self.loader.load_file(file_path)
        
        if chunk:
            chunks = self.chunker.split_document(doc)
        else:
            chunks = [doc]
        
        self.vector_store.add_documents(chunks)
        return len(chunks)

    def add_documents(
        self,
        path: str | Path,
        recursive: bool = True,
        chunk: bool = True,
    ) -> int:
        """
        Add documents from a file or directory.
        
        Args:
            path: Path to a file or directory.
            recursive: If directory, search recursively.
            chunk: Whether to split documents into chunks.
            
        Returns:
            Number of chunks/documents added.
        """
        path = Path(path)
        
        if path.is_file():
            return self.add_file(path, chunk=chunk)
        elif path.is_dir():
            docs = self.loader.load_directory(path, recursive=recursive)
            
            if chunk:
                all_chunks = self.chunker.split_documents(docs)
            else:
                all_chunks = docs
            
            self.vector_store.add_documents(all_chunks)
            return len(all_chunks)
        else:
            raise FileNotFoundError(f"Path not found: {path}")

    def add_text(
        self,
        text: str,
        source: str = "manual_input",
        metadata: dict | None = None,
        chunk: bool = True,
    ) -> int:
        """
        Add raw text to the document store.
        
        Args:
            text: The text content to add.
            source: Source identifier for the text.
            metadata: Optional metadata dictionary.
            chunk: Whether to split into chunks.
            
        Returns:
            Number of chunks/documents added.
        """
        doc = Document(
            content=text,
            metadata=metadata or {},
            source=source,
        )
        
        if chunk:
            chunks = self.chunker.split_document(doc)
        else:
            chunks = [doc]
        
        self.vector_store.add_documents(chunks)
        return len(chunks)

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Search for relevant document chunks."""
        return self.retriever.search(query, k=k)

    def get_context(self, query: str, k: int = 5) -> str:
        """Get formatted context for a query."""
        return self.retriever.get_context(query, k=k)

    def bind_to_council(self, council: "LocalLanguageModelCouncil"):
        """
        Bind this document store to a council for automatic RAG.
        
        When bound, the council will automatically retrieve and inject
        relevant context when processing queries.
        """
        self._bound_councils.append(council)
        print(f"Document store bound to council. {self.count()} documents available.")

    def inject_context(
        self,
        council: "LocalLanguageModelCouncil",
        query: str,
        k: int = 5,
    ):
        """
        Inject relevant context into a council for a specific query.
        
        Args:
            council: The council to inject context into.
            query: The query to find relevant context for.
            k: Number of context chunks to include.
        """
        context = self.get_context(query, k=k)
        council.set_rag_context(context)

    def clear_council_context(self, council: "LocalLanguageModelCouncil"):
        """Clear the RAG context from a council."""
        council.set_rag_context(None)

    def delete_source(self, source: str):
        """Delete all documents from a specific source."""
        self.vector_store.delete(filter_metadata={"source": source})

    def clear(self):
        """Clear all documents from the store."""
        self.vector_store.clear()

    def count(self) -> int:
        """Get the number of document chunks in the store."""
        return self.vector_store.count()

    def list_sources(self) -> list[str]:
        """List all document sources."""
        return self.vector_store.list_sources()

    def get_stats(self) -> dict:
        """Get statistics about the document store."""
        sources = self.list_sources()
        return {
            "total_chunks": self.count(),
            "num_sources": len(sources),
            "sources": sources,
            "embedding_model": self.embeddings.model_name,
            "embedding_dimension": self.embeddings.dimension,
            "persist_directory": str(self.persist_directory) if self.persist_directory else None,
        }

    def __repr__(self) -> str:
        return f"DocumentStore(chunks={self.count()}, sources={len(self.list_sources())})"

