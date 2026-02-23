from pathlib import Path
import json
import faiss
import numpy as np

class FaissStore:
    def __init__(self, index_dir: str):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "index.faiss"
        self.meta_path = self.index_dir / "meta.jsonl"
        self.index = None
        self.meta = []

    def build(self, vectors: np.ndarray, records: list[dict]):
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # cosine if normalized
        self.index.add(vectors)
        self.meta = records

    def save(self):
        faiss.write_index(self.index, str(self.index_path))
        with self.meta_path.open("w", encoding="utf-8") as f:
            for r in self.meta:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def load(self):
        self.index = faiss.read_index(str(self.index_path))
        self.meta = []
        with self.meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                self.meta.append(json.loads(line))

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> list[dict]:
        scores, idxs = self.index.search(query_vec, top_k)
        out = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            r = dict(self.meta[idx])
            r["score"] = float(score)
            out.append(r)
        return out