"""
Document Parser — Extract text from PDF, DOCX, and TXT files.
Handles encoding detection and text normalization.
"""

import logging
import re
from pathlib import Path
from typing import Optional

import chardet
import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


def detect_encoding(file_path: Path) -> str:
    """Detect file encoding using chardet."""
    with open(file_path, "rb") as f:
        raw = f.read(10000)
    result = chardet.detect(raw)
    return result.get("encoding", "utf-8") or "utf-8"


def normalize_text(text: str) -> str:
    """
    Clean and normalize extracted text.
    - Collapse multiple whitespace/newlines
    - Fix common encoding artifacts
    - Strip leading/trailing whitespace
    """
    # Replace common unicode artifacts
    replacements = {
        "\u2018": "'", "\u2019": "'",   # smart quotes
        "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-",   # dashes
        "\u2026": "...",                 # ellipsis
        "\u00a0": " ",                  # non-breaking space
        "\ufeff": "",                   # BOM
        "\r\n": "\n",                   # Windows line endings
        "\r": "\n",                     # Old Mac line endings
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # Collapse 3+ consecutive newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse multiple spaces (but preserve newlines)
    text = re.sub(r"[^\S\n]+", " ", text)

    # Strip each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    return text.strip()


def extract_from_pdf(file_path: Path) -> str:
    """Extract text from a PDF using PyMuPDF."""
    try:
        doc = fitz.open(str(file_path))
        pages = []
        for page_num, page in enumerate(doc, 1):
            text = page.get_text("text")
            if text.strip():
                pages.append(f"[Page {page_num}]\n{text}")
        doc.close()
        return "\n\n".join(pages)
    except Exception as e:
        logger.error(f"PDF extraction error for {file_path}: {e}")
        raise


def extract_from_docx(file_path: Path) -> str:
    """Extract text from a DOCX file."""
    try:
        import docx
        doc = docx.Document(str(file_path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)
    except Exception as e:
        logger.error(f"DOCX extraction error for {file_path}: {e}")
        raise


def extract_from_txt(file_path: Path) -> str:
    """Extract text from a plain text file with encoding detection."""
    encoding = detect_encoding(file_path)
    try:
        with open(file_path, "r", encoding=encoding, errors="replace") as f:
            return f.read()
    except Exception as e:
        logger.error(f"TXT extraction error for {file_path}: {e}")
        raise


def extract_text(file_path: str, mime_type: Optional[str] = None) -> str:
    """
    Extract and normalize text from a document.

    Args:
        file_path: Path to the document file.
        mime_type: MIME type of the file. If None, inferred from extension.

    Returns:
        Cleaned, normalized text content.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Determine extraction method
    ext = path.suffix.lower()
    mime_to_ext = {
        "application/pdf": ".pdf",
        "application/vnd.google-apps.document": ".txt",
        "text/plain": ".txt",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    }

    if mime_type:
        effective_ext = mime_to_ext.get(mime_type, ext)
    else:
        effective_ext = ext

    # Route to the right extractor
    if effective_ext == ".pdf":
        raw_text = extract_from_pdf(path)
    elif effective_ext == ".docx":
        raw_text = extract_from_docx(path)
    elif effective_ext in (".txt", ".md", ".csv"):
        raw_text = extract_from_txt(path)
    else:
        logger.warning(f"Unsupported extension {effective_ext}, attempting as text")
        raw_text = extract_from_txt(path)

    # Normalize
    cleaned = normalize_text(raw_text)
    logger.info(
        f"Extracted {len(cleaned)} chars from {path.name} (type={effective_ext})"
    )
    return cleaned
