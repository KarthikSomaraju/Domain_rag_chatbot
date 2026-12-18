import re
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

MAX_MB = 10  # Module 1: file size limit


def validate_pdf(path, max_mb=MAX_MB):
    """Module 1: validate file type and size."""
    p = Path(path)
    if p.suffix.lower() != ".pdf":
        raise ValueError(f"{p.name}: only PDF files are allowed")
    if p.stat().st_size > max_mb * 1024 * 1024:
        raise ValueError(f"{p.name}: file is larger than {max_mb} MB")


def clean_text(text):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path, display_name=None):
    """Module 2: read every page with pypdf, keep document name + page number, skip empty pages."""
    validate_pdf(path)
    name = display_name or Path(path).name
    reader = PdfReader(str(path))
    docs = []
    for page_no, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = clean_text(text)
        if not text:
            continue  # skip empty / scanned pages safely
        docs.append(Document(page_content=text, metadata={"source": name, "page": page_no}))
    return docs


def load_many(paths):
    all_docs = []
    for p in paths:
        all_docs.extend(load_pdf(p))
    return all_docs


def chunk_documents(docs, chunk_size=800, chunk_overlap=120):
    """Module 3: chunk size 700-1000, overlap 100-150 (beginner setting from the guidance)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    return chunks
