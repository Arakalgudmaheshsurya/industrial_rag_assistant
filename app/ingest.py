import os
import json
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from app.config import DOCS_PATH, CHUNKS_PATH, FAISS_INDEX_PATH, EMBEDDING_MODEL
from app.utils import chunk_text


def read_file(filepath: str) -> str:
    if filepath.endswith(".txt"):
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()

    if filepath.endswith(".pdf"):
        reader = PdfReader(filepath)
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages)

    return ""


def build_index():
    model = SentenceTransformer(EMBEDDING_MODEL)

    all_chunks = []
    chunk_id = 0

    for filename in os.listdir(DOCS_PATH):
        filepath = os.path.join(DOCS_PATH, filename)
        if not os.path.isfile(filepath):
            continue

        text = read_file(filepath)
        if not text.strip():
            continue

        chunks = chunk_text(text)

        for chunk in chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "source": filename,
                "text": chunk
            })
            chunk_id += 1

    if not all_chunks:
        raise ValueError("No valid documents found in data/docs")

    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))

    os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, FAISS_INDEX_PATH)

    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"Indexed {len(all_chunks)} chunks from documents.")
    print(f"Saved index to {FAISS_INDEX_PATH}")
    print(f"Saved metadata to {CHUNKS_PATH}")


if __name__ == "__main__":
    build_index()