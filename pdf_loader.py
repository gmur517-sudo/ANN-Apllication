"""
==============================================================
 pdf_loader.py — Advanced Document Loader (Optional Extension)
 Use this to ingest PDFs from real banks (HBL, UBL, Meezan)
==============================================================
"""

import os
import re
from pathlib import Path


def load_txt(filepath: str) -> str:
    """Load plain text file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def load_pdf(filepath: str) -> str:
    """
    Load text from PDF using PyMuPDF (fitz).
    Install: pip install pymupdf

    Usage:
        text = load_pdf("meezan_products.pdf")
    """
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(filepath)
        text = ""
        for page_num, page in enumerate(doc):
            text += f"\n[Page {page_num + 1}]\n"
            text += page.get_text()
        doc.close()
        return text
    except ImportError:
        raise ImportError("Install PyMuPDF: pip install pymupdf")


def load_docx(filepath: str) -> str:
    """
    Load text from .docx Word files.
    Install: pip install python-docx
    """
    try:
        from docx import Document
        doc = Document(filepath)
        text = ""
        for para in doc.paragraphs:
            if para.text.strip():
                text += para.text + "\n"
        return text
    except ImportError:
        raise ImportError("Install python-docx: pip install python-docx")


def load_directory(directory: str, extensions: list = None) -> dict:
    """
    Load all documents from a directory.

    Args:
        directory: Path to folder with documents
        extensions: List of extensions to process, e.g. ['.txt', '.pdf']

    Returns:
        Dict of {filename: text_content}
    """
    if extensions is None:
        extensions = ['.txt', '.pdf', '.docx']

    documents = {}
    path = Path(directory)

    for file in path.iterdir():
        if file.suffix.lower() in extensions:
            print(f"Loading: {file.name}")
            try:
                if file.suffix.lower() == '.txt':
                    documents[file.name] = load_txt(str(file))
                elif file.suffix.lower() == '.pdf':
                    documents[file.name] = load_pdf(str(file))
                elif file.suffix.lower() == '.docx':
                    documents[file.name] = load_docx(str(file))
            except Exception as e:
                print(f"  ⚠️  Error loading {file.name}: {e}")

    print(f"✅ Loaded {len(documents)} documents from '{directory}'")
    return documents


def clean_text(text: str) -> str:
    """
    Clean and normalize extracted text.

    Removes:
    - Excessive whitespace
    - Page numbers
    - Headers/footers (common patterns)
    - Special characters
    """
    # Normalize whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)

    # Remove page number patterns like "Page 1 of 10"
    text = re.sub(r'Page \d+ of \d+', '', text)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)

    # Remove repeated dashes/lines
    text = re.sub(r'-{3,}', '', text)
    text = re.sub(r'_{3,}', '', text)

    return text.strip()


def chunk_with_metadata(
    documents: dict,
    chunk_size: int = 300,
    overlap: int = 50
) -> list[dict]:
    """
    Chunk all documents and attach source metadata.

    Returns list of:
    {
        "text": "chunk text...",
        "source": "filename.pdf",
        "chunk_id": 0
    }

    This allows showing which document a retrieved chunk came from.
    """
    all_chunks = []

    for source_name, text in documents.items():
        cleaned = clean_text(text)
        paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]

        chunk_id = 0
        for para in paragraphs:
            if len(para) <= chunk_size:
                all_chunks.append({
                    "text": para,
                    "source": source_name,
                    "chunk_id": chunk_id
                })
                chunk_id += 1
            else:
                start = 0
                while start < len(para):
                    end = start + chunk_size
                    chunk = para[start:end].strip()
                    if chunk:
                        all_chunks.append({
                            "text": chunk,
                            "source": source_name,
                            "chunk_id": chunk_id
                        })
                        chunk_id += 1
                    start += chunk_size - overlap

    print(f"✅ Created {len(all_chunks)} chunks from {len(documents)} documents")
    return all_chunks


# ─────────────────────────────────────────────
# HOW TO USE THIS IN app.py:
# ─────────────────────────────────────────────
#
# from pdf_loader import load_directory, chunk_with_metadata
#
# # Load all files from a folder
# docs = load_directory("./bank_documents/")
#
# # Create chunks with metadata
# chunk_dicts = chunk_with_metadata(docs)
#
# # Extract just the text for embedding
# chunks = [c["text"] for c in chunk_dicts]
# sources = [c["source"] for c in chunk_dicts]
#
# # Then generate embeddings and build FAISS index as normal
