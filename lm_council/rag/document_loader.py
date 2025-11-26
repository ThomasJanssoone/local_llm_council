"""
Document loading utilities for various file formats.
Supports PDF, DOCX, TXT, and markdown files.
"""

import os
from pathlib import Path
from typing import Iterator
from dataclasses import dataclass


@dataclass
class Document:
    """A document with content and metadata."""
    content: str
    metadata: dict
    source: str

    def __repr__(self) -> str:
        return f"Document(source={self.source}, len={len(self.content)})"


class DocumentLoader:
    """
    Load documents from various file formats.
    
    Supported formats:
    - PDF (.pdf)
    - Word documents (.docx)
    - Text files (.txt)
    - Markdown files (.md)
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

    def __init__(self):
        self._pdf_available = False
        self._docx_available = False

        # Check for optional dependencies
        try:
            import pypdf
            self._pdf_available = True
        except ImportError:
            pass

        try:
            import docx
            self._docx_available = True
        except ImportError:
            pass

    def load_file(self, file_path: str | Path) -> Document:
        """
        Load a single file and return a Document object.
        
        Args:
            file_path: Path to the file to load.
            
        Returns:
            Document object with content and metadata.
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        ext = path.suffix.lower()
        
        if ext == ".pdf":
            return self._load_pdf(path)
        elif ext == ".docx":
            return self._load_docx(path)
        elif ext in {".txt", ".md"}:
            return self._load_text(path)
        else:
            raise ValueError(
                f"Unsupported file format: {ext}. "
                f"Supported formats: {self.SUPPORTED_EXTENSIONS}"
            )

    def load_directory(
        self, 
        directory: str | Path, 
        recursive: bool = True
    ) -> list[Document]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory: Path to the directory.
            recursive: Whether to search subdirectories.
            
        Returns:
            List of Document objects.
        """
        path = Path(directory)
        
        if not path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        if not path.is_dir():
            raise ValueError(f"Not a directory: {directory}")
        
        documents = []
        
        pattern = "**/*" if recursive else "*"
        
        for file_path in path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    doc = self.load_file(file_path)
                    documents.append(doc)
                except Exception as e:
                    print(f"Warning: Failed to load {file_path}: {e}")
        
        return documents

    def _load_pdf(self, path: Path) -> Document:
        """Load a PDF file."""
        if not self._pdf_available:
            raise ImportError(
                "pypdf is required for PDF support. "
                "Install it with: pip install pypdf"
            )
        
        import pypdf
        
        text_parts = []
        
        with open(path, "rb") as f:
            reader = pypdf.PdfReader(f)
            
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    text_parts.append(text)
        
        content = "\n\n".join(text_parts)
        
        return Document(
            content=content,
            metadata={
                "format": "pdf",
                "pages": len(reader.pages) if reader.pages else 0,
                "filename": path.name,
            },
            source=str(path),
        )

    def _load_docx(self, path: Path) -> Document:
        """Load a Word document."""
        if not self._docx_available:
            raise ImportError(
                "python-docx is required for DOCX support. "
                "Install it with: pip install python-docx"
            )
        
        import docx
        
        doc = docx.Document(path)
        
        text_parts = []
        
        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)
        
        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = [cell.text for cell in row.cells if cell.text.strip()]
                if row_text:
                    text_parts.append(" | ".join(row_text))
        
        content = "\n\n".join(text_parts)
        
        return Document(
            content=content,
            metadata={
                "format": "docx",
                "paragraphs": len(doc.paragraphs),
                "tables": len(doc.tables),
                "filename": path.name,
            },
            source=str(path),
        )

    def _load_text(self, path: Path) -> Document:
        """Load a text or markdown file."""
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        
        return Document(
            content=content,
            metadata={
                "format": path.suffix.lstrip("."),
                "filename": path.name,
                "size_bytes": path.stat().st_size,
            },
            source=str(path),
        )


class TextChunker:
    """
    Split documents into chunks for embedding.
    
    Uses a simple recursive character splitter with configurable
    chunk size and overlap.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: list[str] | None = None,
    ):
        """
        Initialize the chunker.
        
        Args:
            chunk_size: Maximum size of each chunk in characters.
            chunk_overlap: Number of characters to overlap between chunks.
            separators: List of separators to split on, in order of priority.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def split_document(self, document: Document) -> list[Document]:
        """
        Split a document into chunks.
        
        Args:
            document: The document to split.
            
        Returns:
            List of Document objects, each representing a chunk.
        """
        chunks = self._split_text(document.content)
        
        chunk_docs = []
        for i, chunk in enumerate(chunks):
            chunk_doc = Document(
                content=chunk,
                metadata={
                    **document.metadata,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                },
                source=document.source,
            )
            chunk_docs.append(chunk_doc)
        
        return chunk_docs

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """Split multiple documents into chunks."""
        all_chunks = []
        for doc in documents:
            chunks = self.split_document(doc)
            all_chunks.extend(chunks)
        return all_chunks

    def _split_text(self, text: str) -> list[str]:
        """Recursively split text using separators."""
        return self._split_text_recursive(text, self.separators)

    def _split_text_recursive(
        self, text: str, separators: list[str]
    ) -> list[str]:
        """Recursively split text using the given separators."""
        if not text:
            return []
        
        # If text is small enough, return as is
        if len(text) <= self.chunk_size:
            return [text]
        
        # If no separators left, force split
        if not separators:
            return self._force_split(text)
        
        separator = separators[0]
        remaining_separators = separators[1:]
        
        # Try splitting with current separator
        if separator:
            splits = text.split(separator)
        else:
            # Empty separator means split by character
            splits = list(text)
        
        # Merge splits into chunks
        chunks = []
        current_chunk = ""
        
        for split in splits:
            # Add separator back except for empty separator
            piece = split + separator if separator else split
            
            if len(current_chunk) + len(piece) <= self.chunk_size:
                current_chunk += piece
            else:
                if current_chunk:
                    # Try to split current chunk with finer separators if too large
                    if len(current_chunk) > self.chunk_size and remaining_separators:
                        sub_chunks = self._split_text_recursive(
                            current_chunk.rstrip(separator), remaining_separators
                        )
                        chunks.extend(sub_chunks)
                    else:
                        chunks.append(current_chunk.rstrip(separator))
                
                current_chunk = piece
        
        # Handle remaining text
        if current_chunk:
            if len(current_chunk) > self.chunk_size and remaining_separators:
                sub_chunks = self._split_text_recursive(
                    current_chunk.rstrip(separator), remaining_separators
                )
                chunks.extend(sub_chunks)
            else:
                chunks.append(current_chunk.rstrip(separator))
        
        # Add overlap between chunks
        if self.chunk_overlap > 0 and len(chunks) > 1:
            chunks = self._add_overlap(chunks)
        
        return chunks

    def _force_split(self, text: str) -> list[str]:
        """Force split text into chunk_size pieces."""
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk = text[i:i + self.chunk_size]
            if chunk:
                chunks.append(chunk)
        return chunks

    def _add_overlap(self, chunks: list[str]) -> list[str]:
        """Add overlap from previous chunk to each chunk."""
        if len(chunks) <= 1:
            return chunks
        
        overlapped = [chunks[0]]
        
        for i in range(1, len(chunks)):
            prev_chunk = chunks[i - 1]
            current_chunk = chunks[i]
            
            # Get overlap from end of previous chunk
            overlap_text = prev_chunk[-self.chunk_overlap:] if len(prev_chunk) > self.chunk_overlap else prev_chunk
            
            # Prepend overlap to current chunk
            overlapped.append(overlap_text + current_chunk)
        
        return overlapped

