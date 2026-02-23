import time

def precision_at_k(contexts: list[dict], keyword: str) -> float:
    if not contexts:
        return 0.0
    hits = sum(1 for c in contexts if keyword.lower() in c["text"].lower())
    return hits / len(contexts)

class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self
    def __exit__(self, exc_type, exc, tb):
        self.ms = (time.perf_counter() - self.t0) * 1000