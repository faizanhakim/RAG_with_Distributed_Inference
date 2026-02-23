from pydantic import BaseModel

class ChunkRecord(BaseModel):
    id: str
    source: str
    text: str