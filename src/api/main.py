import mlflow
import os
import dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from rag.config import settings
from rag.logging import get_logger
from rag.embeddings.embedder import Embedder
from rag.index.faiss_store import FaissStore
from rag.llm.generator import LLMGenerator
from rag.graph.rag_graph import build_rag_graph
from rag.eval.metrics import Timer

dotenv.load_dotenv()

logger = get_logger("api")

app = FastAPI(title="RAG Platform")

class QueryReq(BaseModel):
    question: str

@app.on_event("startup")
def startup():
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)

    app.state.embedder = Embedder(settings.EMBED_MODEL)
    app.state.store = FaissStore(settings.INDEX_DIR)
    app.state.store.load()
    BASE_LLM: str = os.getenv("BASE_LLM", "microsoft/Phi-3-mini-4k-instruct")
    LORA_ADAPTER_DIR: str = os.getenv("LORA_ADAPTER_DIR", "data/adapters/lora_adapter")
    app.state.graph = build_rag_graph(app.state.embedder, app.state.store, app.state.llm, settings.TOP_K)

    logger.info("API started and index loaded.")

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/query")
def query(req: QueryReq):
    with mlflow.start_run(run_name="query", nested=True):
        with Timer() as t:
            result = app.state.graph.invoke({"question": req.question})
        mlflow.log_metric("latency_ms", t.ms)
        mlflow.log_param("top_k", settings.TOP_K)
        mlflow.log_param("llm_model", settings.LLM_MODEL)

        return {
            "question": req.question,
            "answer": result["answer"],
            "contexts": result["contexts"],
            "latency_ms": t.ms
        }