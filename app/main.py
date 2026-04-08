from fastapi import FastAPI
from app.schemas import AskRequest
from app.rag import RAGPipeline

app = FastAPI(title="Industrial Document RAG Assistant")

rag_pipeline = RAGPipeline()


@app.get("/")
def root():
    return {"message": "RAG API is running"}


@app.post("/ask")
def ask_question(payload: AskRequest):
    return rag_pipeline.ask(payload.question, payload.top_k)