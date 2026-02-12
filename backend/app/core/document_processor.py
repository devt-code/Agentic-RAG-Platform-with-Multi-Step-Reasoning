"""Document processing pipeline for ingesting and chunking various document types."""

import io
import re
from typing import Any, Dict, List, Optional
from uuid import UUID

import tiktoken
from loguru import logger

from app.config import get_settings

settings = get_settings()


class DocumentProcessor:
    """Process documents into chunks with smart splitting strategies."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def extract_text(self, content: bytes, filename: str) -> str:
        """Extract text from various file formats."""
        extension = filename.rsplit(".", 1)[-1].lower()

        if extension == "pdf":
            return self._extract_pdf(content)
        elif extension == "docx":
            return self._extract_docx(content)
        elif extension in ("txt", "md", "csv"):
            return content.decode("utf-8", errors="ignore")
        elif extension in ("html", "htm"):
            return self._extract_html(content)
        else:
            return content.decode("utf-8", errors="ignore")

    def _extract_pdf(self, content: bytes) -> str:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        text_parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        return "\n\n".join(text_parts)

    def _extract_docx(self, content: bytes) -> str:
        from docx import Document

        doc = Document(io.BytesIO(content))
        return "\n\n".join(para.text for para in doc.paragraphs if para.text.strip())

    def _extract_html(self, content: bytes) -> str:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(content, "html.parser")
        for script in soup(["script", "style"]):
            script.decompose()
        return soup.get_text(separator="\n", strip=True)

    def chunk_text(
        self,
        text: str,
        document_id: UUID,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Split text into chunks using semantic-aware splitting."""
        chunks = self._semantic_chunk(text)

        result = []
        for i, chunk_text in enumerate(chunks):
            chunk_data = {
                "document_id": document_id,
                "content": chunk_text,
                "chunk_index": i,
                "metadata": {
                    **(metadata or {}),
                    "token_count": len(self.tokenizer.encode(chunk_text)),
                    "char_count": len(chunk_text),
                },
            }
            result.append(chunk_data)

        logger.info(f"Created {len(result)} chunks for document {document_id}")
        return result

    def _semantic_chunk(self, text: str) -> List[str]:
        """
        Semantically-aware chunking that respects paragraph and section boundaries.
        Falls back to token-based splitting when sections are too large.
        """
        # Split by double newlines (paragraphs) or headers
        sections = re.split(r'\n\s*\n|\n(?=#{1,6}\s)', text)
        sections = [s.strip() for s in sections if s.strip()]

        chunks = []
        current_chunk = ""
        current_tokens = 0

        for section in sections:
            section_tokens = len(self.tokenizer.encode(section))

            # If a single section exceeds chunk_size, split it further
            if section_tokens > self.chunk_size:
                # Save current chunk if any
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""
                    current_tokens = 0

                # Split oversized section by sentences
                sub_chunks = self._split_by_sentences(section)
                chunks.extend(sub_chunks)
                continue

            # Check if adding this section exceeds chunk_size
            if current_tokens + section_tokens > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk)
                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk)
                current_chunk = overlap_text + section if overlap_text else section
                current_tokens = len(self.tokenizer.encode(current_chunk))
            else:
                if current_chunk:
                    current_chunk += "\n\n" + section
                else:
                    current_chunk = section
                current_tokens += section_tokens

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _split_by_sentences(self, text: str) -> List[str]:
        """Split text by sentences when paragraphs are too large."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""
        current_tokens = 0

        for sentence in sentences:
            sentence_tokens = len(self.tokenizer.encode(sentence))

            if current_tokens + sentence_tokens > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = sentence
                current_tokens = sentence_tokens
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
                current_tokens += sentence_tokens

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _get_overlap_text(self, text: str) -> str:
        """Get the last N tokens of text for overlap."""
        if not text or self.chunk_overlap == 0:
            return ""

        tokens = self.tokenizer.encode(text)
        if len(tokens) <= self.chunk_overlap:
            return text

        overlap_tokens = tokens[-self.chunk_overlap:]
        return self.tokenizer.decode(overlap_tokens) + "\n\n"
