from pydantic import BaseModel
import os

class Settings(BaseModel):
    DATA_DIR: str = os.getenv("DATA_DIR", "data/raw")
    INDEX_DIR: str = os.getenv("INDEX_DIR", "data/index")
    MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    EMBED_MODEL: str = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    TOP_K: int = int(os.getenv("TOP_K", "5"))

    LLM_MODEL: str = os.getenv("LLM_MODEL", "microsoft/Phi-3-mini-4k-instruct")

settings = Settings()