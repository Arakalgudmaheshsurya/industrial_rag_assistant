import json
import time
import faiss
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from app.config import (
    CHUNKS_PATH,
    FAISS_INDEX_PATH,
    EMBEDDING_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    TOP_K,
)


class RAGPipeline:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.index = faiss.read_index(FAISS_INDEX_PATH)

        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        self.client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

    def retrieve(self, question: str, top_k: int = TOP_K):
        q_emb = self.model.encode([question], convert_to_numpy=True, normalize_embeddings=True)
        scores, indices = self.index.search(q_emb.astype("float32"), top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            results.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "score": float(score),
            })
        return results

    def generate_answer(self, question: str, retrieved_chunks):
        context = "\n\n".join(
            [f"[Source: {c['source']} | Chunk: {c['chunk_id']}]\n{c['text']}" for c in retrieved_chunks]
        )

        if not self.client:
            return (
                "LLM API key not configured. Retrieved relevant context successfully.\n\n"
                f"Top context:\n{context[:1200]}"
            )

        prompt = f"""
You are a grounded question-answering assistant.
Answer the question using only the provided context.
If the answer is not in the context, say you do not have enough information.

Question:
{question}

Context:
{context}
"""

        response = self.client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You answer only from retrieved context."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )

        return response.choices[0].message.content.strip()

    def ask(self, question: str, top_k: int = TOP_K):
        start = time.perf_counter()
        retrieved = self.retrieve(question, top_k)
        answer = self.generate_answer(question, retrieved)
        latency_ms = (time.perf_counter() - start) * 1000

        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": retrieved,
            "latency_ms": round(latency_ms, 2),
        }