import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Fast, lightweight local embedding model (384 dimensions)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
_model = None


def get_embedding_model() -> SentenceTransformer:
    """Lazy-load and cache the local SentenceTransformer model."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def chunk_text(text: str, chunk_words: int = 380, overlap_words: int = 60) -> list[str]:
    """
    Split text into overlapping chunks.
    ~380 words is approximately 500 tokens, with ~60 words (~80 tokens) of overlap
    so sentences and clauses are not cut off mid-thought.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    step = max(1, chunk_words - overlap_words)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_words]).strip()
        if chunk:
            chunks.append(chunk)
        if i + chunk_words >= len(words):
            break
    return chunks


def ingest_pdf(pdf_file, filename: str) -> tuple[faiss.IndexFlatIP, list[dict]]:
    """
    Parse a PDF page-by-page, chunk each page, embed locally,
    and build a FAISS cosine-similarity index.
    """
    reader = PdfReader(pdf_file)
    chunks_metadata = []

    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_chunks = chunk_text(page_text)
        for chunk in page_chunks:
            chunks_metadata.append(
                {
                    "source": filename,
                    "page": page_idx,
                    "text": chunk,
                }
            )

    if not chunks_metadata:
        raise ValueError("No readable text could be extracted from this PDF.")

    model = get_embedding_model()
    texts = [item["text"] for item in chunks_metadata]

    # Normalize embeddings so Inner Product (IP) equals Cosine Similarity
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.array(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    return index, chunks_metadata
