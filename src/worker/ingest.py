import mlflow
from rag.config import settings
from rag.logging import get_logger
from rag.data.loader import load_documents
from rag.data.chunking import chunk_documents
from rag.embeddings.embedder import Embedder
from rag.index.faiss_store import FaissStore

logger = get_logger("worker.ingest")

def main():
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)

    with mlflow.start_run(run_name="ingestion"):
        docs = load_documents(settings.DATA_DIR)
        chunks = chunk_documents(docs)

        mlflow.log_param("num_docs", len(docs))
        mlflow.log_param("num_chunks", len(chunks))
        logger.info(f"Loaded docs={len(docs)} chunks={len(chunks)}")

        embedder = Embedder(settings.EMBED_MODEL)
        vectors = embedder.embed([c["text"] for c in chunks])

        store = FaissStore(settings.INDEX_DIR)
        store.build(vectors, chunks)
        store.save()

        mlflow.log_param("embed_model", settings.EMBED_MODEL)
        mlflow.log_artifact(str(store.index_path))
        mlflow.log_artifact(str(store.meta_path))

        logger.info("Index built & saved.")

if __name__ == "__main__":
    main()